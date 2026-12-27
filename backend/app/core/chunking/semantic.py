"""Semantic chunker using sentence boundaries and embedding-based cosine similarity."""

import os
from typing import Any, Dict, List, Optional
import numpy as np

# Force offline mode for local cached models
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.core.chunking.base import BaseChunker, ChunkResult, estimate_tokens, split_into_sentences


class SemanticChunker(BaseChunker):
    """Partitions text based on semantic transitions between consecutive sentences.

    Uses sentence embeddings (e.g., all-MiniLM-L6-v2) to detect topical shift valleys.
    """

    _model_cache = {}

    def __init__(
        self,
        chunk_size: int = 512,
        chunk_overlap: int = 0,
        model_name: str = "all-MiniLM-L6-v2",
        similarity_threshold: float = 0.50,
        min_chunk_size: int = 40,
    ):
        super().__init__(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        self.model_name = model_name
        self.similarity_threshold = similarity_threshold
        self.min_chunk_size = min_chunk_size

    @property
    def strategy_name(self) -> str:
        return "semantic"

    def _get_embedding_model(self):
        """Lazy load and cache SentenceTransformer model on CPU using cached local weights."""
        if self.model_name not in self._model_cache:
            try:
                from sentence_transformers import SentenceTransformer
                self._model_cache[self.model_name] = SentenceTransformer(
                    self.model_name,
                    device="cpu",
                    model_kwargs={"local_files_only": True},
                )
            except Exception as e:
                # If model_kwargs fails or model not cached, try direct load
                try:
                    from sentence_transformers import SentenceTransformer
                    self._model_cache[self.model_name] = SentenceTransformer(
                        self.model_name, device="cpu"
                    )
                except Exception:
                    self._model_cache[self.model_name] = None
        return self._model_cache[self.model_name]

    def _compute_sentence_embeddings(self, sentences: List[str]) -> np.ndarray:
        """Compute normalized dense embeddings for sentences with robust fallback."""
        model = self._get_embedding_model()
        if model is not None:
            try:
                embeddings = model.encode(
                    sentences,
                    batch_size=64,
                    show_progress_bar=False,
                    normalize_embeddings=True,
                )
                return np.asarray(embeddings, dtype=np.float32)
            except Exception:
                pass

        # Robust Fallback: Sublinear TF-IDF word vectors if neural model encounters memory error
        from sklearn.feature_extraction.text import TfidfVectorizer
        vec = TfidfVectorizer(max_features=256, sublinear_tf=True)
        try:
            tfidf = vec.fit_transform(sentences).toarray()
            norms = np.linalg.norm(tfidf, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            return np.asarray(tfidf / norms, dtype=np.float32)
        except Exception:
            return np.zeros((len(sentences), 16), dtype=np.float32)

    def chunk_paper(
        self,
        paper_id: str,
        title: str,
        abstract: str,
        sections: List[Dict[str, Any]],
    ) -> List[ChunkResult]:
        """Group sentences into semantic clusters based on cosine similarity."""
        # 1. Deconstruct paper into sentences with section and paragraph provenance
        sentences_with_meta = []
        global_p_idx = 0

        # Title
        if title:
            sentences_with_meta.append({
                "text": title.strip(),
                "section": "Title",
                "para_idx": global_p_idx,
            })
            global_p_idx += 1

        # Abstract
        if abstract:
            for s in split_into_sentences(abstract):
                if s.strip():
                    sentences_with_meta.append({
                        "text": s.strip(),
                        "section": "Abstract",
                        "para_idx": global_p_idx,
                    })
            global_p_idx += 1

        # Body Sections
        for sec in sections:
            sec_name = sec.get("section_name") or "Section"
            for p in sec.get("paragraphs", []):
                p_text = p.strip() if isinstance(p, str) else ""
                if p_text:
                    for s in split_into_sentences(p_text):
                        if s.strip():
                            sentences_with_meta.append({
                                "text": s.strip(),
                                "section": sec_name,
                                "para_idx": global_p_idx,
                            })
                    global_p_idx += 1

        if not sentences_with_meta:
            return []

        # 2. Compute embeddings for all sentences in the paper
        raw_texts = [item["text"] for item in sentences_with_meta]
        embeddings = self._compute_sentence_embeddings(raw_texts)

        # 3. Form semantic chunks
        chunks = []
        chunk_idx = 0
        current_sentences = [sentences_with_meta[0]]
        current_token_count = estimate_tokens(sentences_with_meta[0]["text"])

        for i in range(len(sentences_with_meta) - 1):
            next_sent = sentences_with_meta[i + 1]
            next_tokens = estimate_tokens(next_sent["text"])

            # Cosine similarity between sentence i and sentence i + 1 (since embeddings are normalized, dot product = cosine)
            sim = float(np.dot(embeddings[i], embeddings[i + 1]))

            # Criteria for boundary split:
            # 1. Section boundary shift
            section_changed = current_sentences[-1]["section"] != next_sent["section"]
            # 2. Exceeding max chunk size budget
            budget_exceeded = (current_token_count + next_tokens) > self.chunk_size
            # 3. Semantic similarity valley drop below threshold
            semantic_drop = (sim < self.similarity_threshold) and (current_token_count >= self.min_chunk_size)

            should_split = section_changed or budget_exceeded or semantic_drop

            if should_split and current_token_count >= self.min_chunk_size:
                # Flush current chunk
                content = " ".join(s["text"] for s in current_sentences)
                sec_title = current_sentences[0]["section"]
                para_refs = list(dict.fromkeys(s["para_idx"] for s in current_sentences))
                chunk_id = f"{paper_id}_semantic_{chunk_idx:04d}"

                chunks.append(
                    ChunkResult(
                        chunk_id=chunk_id,
                        paper_id=paper_id,
                        chunking_strategy="semantic",
                        chunk_size=self.chunk_size,
                        chunk_overlap=0,
                        chunk_index=chunk_idx,
                        section_title=sec_title,
                        content=content,
                        token_count=current_token_count,
                        source_paragraph_refs=para_refs,
                        metadata={
                            "sentence_count": len(current_sentences),
                            "embedding_model": self.model_name,
                            "similarity_threshold": self.similarity_threshold,
                        },
                    )
                )

                chunk_idx += 1
                current_sentences = [next_sent]
                current_token_count = next_tokens
            else:
                current_sentences.append(next_sent)
                current_token_count += next_tokens

        # Flush any trailing sentences
        if current_sentences:
            content = " ".join(s["text"] for s in current_sentences)
            sec_title = current_sentences[0]["section"]
            para_refs = list(dict.fromkeys(s["para_idx"] for s in current_sentences))
            chunk_id = f"{paper_id}_semantic_{chunk_idx:04d}"

            chunks.append(
                ChunkResult(
                    chunk_id=chunk_id,
                    paper_id=paper_id,
                    chunking_strategy="semantic",
                    chunk_size=self.chunk_size,
                    chunk_overlap=0,
                    chunk_index=chunk_idx,
                    section_title=sec_title,
                    content=content,
                    token_count=current_token_count,
                    source_paragraph_refs=para_refs,
                    metadata={
                        "sentence_count": len(current_sentences),
                        "embedding_model": self.model_name,
                        "similarity_threshold": self.similarity_threshold,
                    },
                )
            )

        return chunks
