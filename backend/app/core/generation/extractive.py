"""Offline deterministic extractive heuristic baseline for scientific-paper QA.

Explicitly labeled as an extractive heuristic baseline (NOT an LLM-generated answer).
Operates 100% offline with zero external API keys, internet access, or GPU requirements.

Method:
1. Splits supplied retrieved passages into sentences via `split_into_sentences`.
2. Removes English stopwords and computes corpus-IDF-weighted lexical relevance
   between question content terms and each candidate sentence, combined with a gentle
   retrieval rank prior.
3. Selects up to `max_sentences` top-scoring concise sentences if they satisfy the
   minimum evidence relevance threshold.
4. Returns source attributions (E_i -> chunk_id) validated against BuiltContext, or
   explicitly abstains when retrieved evidence does not sufficiently match the question.
"""

import math
import re
import time
from typing import Any, Dict, List, Set, Tuple

from app.core.chunking.base import split_into_sentences
from app.core.generation.base import (
    BaseAnswerGenerator,
    BuiltContext,
    GeneratorResult,
    validate_evidence_citations,
)

EXTRACTIVE_STOPWORDS: Set[str] = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "must", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "into", "through",
    "during", "before", "after", "above", "below", "between", "under",
    "and", "or", "but", "if", "while", "what", "which", "who", "whom",
    "whose", "where", "when", "why", "how", "that", "this", "these", "those",
    "it", "its", "they", "them", "their", "we", "our", "you", "your",
    "paper", "authors", "work", "study", "method", "approach", "use", "used", "using",
}


def _extract_content_terms(text: str) -> List[str]:
    """Extracts lowercased alphanumeric content tokens excluding common stopwords."""
    tokens = re.findall(r"\b\w+\b", (text or "").lower())
    return [t for t in tokens if len(t) > 1 and t not in EXTRACTIVE_STOPWORDS]


class ExtractiveBaselineGenerator(BaseAnswerGenerator):
    """Deterministic offline sentence-extraction baseline grounded in retrieved context."""

    def __init__(
        self,
        max_sentences: int = 2,
        min_score_threshold: float = 0.15,
        min_matched_terms: int = 1,
    ):
        self.max_sentences = max_sentences
        self.min_score_threshold = min_score_threshold
        self.min_matched_terms = min_matched_terms

    @property
    def mode_name(self) -> str:
        return "extractive_baseline"

    @property
    def model_name(self) -> str:
        return "lexical_sentence_extractive_v1"

    @property
    def provider_name(self) -> str:
        return "offline_heuristic"

    def generate(self, question_text: str, built_context: BuiltContext) -> GeneratorResult:
        t_start = time.monotonic()
        config_snapshot: Dict[str, Any] = {
            "max_sentences": self.max_sentences,
            "min_score_threshold": self.min_score_threshold,
            "min_matched_terms": self.min_matched_terms,
            "baseline_type": "extractive_heuristic_offline",
        }

        if built_context.is_empty or not built_context.items:
            return GeneratorResult(
                generated_answer="Cannot answer: no relevant evidence passages were retrieved.",
                evidence_citations=[],
                cited_chunk_ids=[],
                is_abstention=True,
                generation_mode=self.mode_name,
                generator_model=self.model_name,
                generator_provider=self.provider_name,
                prompt_version="extractive_heuristic_v1",
                generation_config=config_snapshot,
                generation_latency_seconds=round(time.monotonic() - t_start, 4),
                execution_status="empty_context",
            )

        q_terms = _extract_content_terms(question_text)
        # Fallback to raw alphanumeric tokens if all question words were filtered
        if not q_terms:
            q_terms = re.findall(r"\b\w+\b", (question_text or "").lower())
        q_term_set = set(q_terms)

        # Collect candidate sentences from all supplied context items
        candidate_sentences: List[Dict[str, Any]] = []
        for item in built_context.items:
            sentences = split_into_sentences(item.content)
            if not sentences and item.content.strip():
                sentences = [item.content.strip()]
            for s_idx, sent in enumerate(sentences):
                sent_clean = sent.strip()
                if not sent_clean:
                    continue
                s_terms = set(_extract_content_terms(sent_clean))
                if not s_terms:
                    s_terms = set(re.findall(r"\b\w+\b", sent_clean.lower()))
                candidate_sentences.append({
                    "evidence_id": item.evidence_id,
                    "chunk_id": item.chunk_id,
                    "rank": item.rank,
                    "sentence_index": s_idx,
                    "text": sent_clean,
                    "terms": s_terms,
                })

        if not candidate_sentences or not q_term_set:
            return GeneratorResult(
                generated_answer="Cannot answer: insufficient textual evidence in retrieved passages.",
                evidence_citations=[],
                cited_chunk_ids=[],
                is_abstention=True,
                generation_mode=self.mode_name,
                generator_model=self.model_name,
                generator_provider=self.provider_name,
                prompt_version="extractive_heuristic_v1",
                generation_config=config_snapshot,
                generation_latency_seconds=round(time.monotonic() - t_start, 4),
                execution_status="abstained",
            )

        # Compute smoothed IDF weights across the candidate sentences
        n_sents = len(candidate_sentences)
        df: Dict[str, int] = {}
        for cs in candidate_sentences:
            for t in cs["terms"]:
                df[t] = df.get(t, 0) + 1

        idf_weights: Dict[str, float] = {
            t: math.log((n_sents + 1.0) / (df.get(t, 0) + 1.0)) + 1.0
            for t in q_term_set
        }
        max_possible_q_weight = sum(idf_weights.values()) or 1.0

        # Score each sentence
        scored: List[Tuple[float, int, Dict[str, Any]]] = []
        for cs in candidate_sentences:
            matched = q_term_set & cs["terms"]
            matched_weight = sum(idf_weights[t] for t in matched)
            recall_score = matched_weight / max_possible_q_weight
            # Mild rank prior prefers higher-ranked chunks on close lexical scores
            rank_prior = 1.0 / (1.0 + 0.10 * max(0, cs["rank"] - 1))
            # Mild length normalization penalty for noisy 1-word fragments vs overly long run-ons
            word_len = len(cs["text"].split())
            len_bonus = 1.0 if word_len >= 4 else 0.6
            final_score = recall_score * rank_prior * len_bonus
            scored.append((final_score, len(matched), cs))

        # Sort descending by score, then matched count, then higher retrieval rank, then sentence order
        scored.sort(
            key=lambda x: (-x[0], -x[1], x[2]["rank"], x[2]["sentence_index"])
        )

        best_score, best_matches, _best_cs = scored[0]
        if best_matches < self.min_matched_terms or best_score < self.min_score_threshold:
            return GeneratorResult(
                generated_answer="Cannot answer: the retrieved passages do not contain sufficient evidence matching the question.",
                evidence_citations=[],
                cited_chunk_ids=[],
                is_abstention=True,
                generation_mode=self.mode_name,
                generator_model=self.model_name,
                generator_provider=self.provider_name,
                prompt_version="extractive_heuristic_v1",
                generation_config=config_snapshot,
                generation_latency_seconds=round(time.monotonic() - t_start, 4),
                execution_status="abstained",
            )

        # Pick top sentences (first must clear threshold; second only if non-empty overlap and reasonably strong)
        selected_items: List[Dict[str, Any]] = []
        seen_texts = set()
        for sc, m_cnt, cs in scored:
            if len(selected_items) >= self.max_sentences:
                break
            if len(selected_items) == 0:
                selected_items.append(cs)
                seen_texts.add(cs["text"])
            elif m_cnt >= self.min_matched_terms and sc >= max(self.min_score_threshold, best_score * 0.65):
                if cs["text"] not in seen_texts:
                    selected_items.append(cs)
                    seen_texts.add(cs["text"])

        extracted_answer = " ".join(item["text"] for item in selected_items)
        raw_citations = [item["evidence_id"] for item in selected_items]
        valid_cits, valid_cids, invalid_cits = validate_evidence_citations(raw_citations, built_context)

        return GeneratorResult(
            generated_answer=extracted_answer,
            evidence_citations=valid_cits,
            cited_chunk_ids=valid_cids,
            invalid_citations_filtered=invalid_cits,
            is_abstention=False,
            generation_mode=self.mode_name,
            generator_model=self.model_name,
            generator_provider=self.provider_name,
            prompt_version="extractive_heuristic_v1",
            generation_config=config_snapshot,
            generation_latency_seconds=round(time.monotonic() - t_start, 4),
            execution_status="completed",
        )
