"""Deterministic evidence context builder for Retrieval-Augmented Generation.

Context Assembly and Truncation Policy:
1. Rank Preservation: Processes retrieved passages strictly in retrieval rank order.
2. Deterministic Deduplication: Deduplicates identical chunk_ids or identical normalized
   passage text, keeping the highest-ranked occurrence.
3. Identifiable Evidence Labels: Assigns sequential labels E1, E2, E3, ... to kept passages.
4. Token Budget Packing: Estimates passage tokens using `estimate_tokens()` (BPE subword estimate).
   Appends whole passages while total_tokens_estimate <= max_context_tokens.
   If the first passage (E1) alone exceeds max_context_tokens and `truncate_rank1_if_needed=True`,
   E1 is cleanly truncated at word boundary to fit within max_context_tokens so the context is
   never left empty when retrieval succeeded; subsequent passages that exceed remaining budget stop packing.
5. Gold Isolation: Never inspects or formats gold evidence flags or reference answers.
"""

from typing import Any, List, Optional, Sequence
from app.core.chunking.base import estimate_tokens
from app.core.generation.base import BuiltContext, EvidenceContextItem


def _normalize_whitespace(text: str) -> str:
    return " ".join(str(text or "").split())


def _truncate_text_to_token_budget(text: str, max_tokens: int) -> str:
    """Truncates text at word boundaries until estimate_tokens(text) <= max_tokens."""
    if max_tokens <= 0 or not text:
        return ""
    if estimate_tokens(text) <= max_tokens:
        return text

    words = text.split()
    # Binary search on word count for deterministic, exact budget fit
    lo, hi = 1, len(words)
    best = ""
    while lo <= hi:
        mid = (lo + hi) // 2
        candidate = " ".join(words[:mid])
        if estimate_tokens(candidate) <= max_tokens:
            best = candidate
            lo = mid + 1
        else:
            hi = mid - 1
    return best


class ContextBuilder:
    """Constructs bounded, evidence-labeled context blocks from ranked retrieved passages."""

    def __init__(
        self,
        max_context_tokens: int = 1800,
        include_section_headers: bool = True,
        truncate_rank1_if_needed: bool = True,
    ):
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens must be positive.")
        self.max_context_tokens = max_context_tokens
        self.include_section_headers = include_section_headers
        self.truncate_rank1_if_needed = truncate_rank1_if_needed

    def build(self, candidates: Sequence[Any]) -> BuiltContext:
        """Assembles ranked retrieval candidates into a deterministic BuiltContext."""
        if not candidates:
            return BuiltContext(
                items=[],
                formatted_context="",
                total_tokens_estimate=0,
                max_context_tokens=self.max_context_tokens,
                dropped_duplicate_count=0,
                truncated_by_budget_count=0,
                is_empty=True,
            )

        # Normalize candidates into uniform attribute dicts sorted by rank (preserving input order on tie)
        normalized_list = []
        for idx, cand in enumerate(candidates, start=1):
            if isinstance(cand, dict):
                cid = str(cand.get("chunk_id", ""))
                pid = cand.get("paper_id")
                sec = cand.get("section_title")
                content = str(cand.get("content", "") or "")
                score = float(cand.get("score", 0.0) or 0.0)
                rank = int(cand.get("rank", idx) or idx)
            else:
                cid = str(getattr(cand, "chunk_id", ""))
                pid = getattr(cand, "paper_id", None)
                sec = getattr(cand, "section_title", None)
                content = str(getattr(cand, "content", "") or "")
                score = float(getattr(cand, "score", 0.0) or 0.0)
                rank = int(getattr(cand, "rank", idx) or idx)

            if not content.strip():
                continue
            normalized_list.append({
                "chunk_id": cid,
                "paper_id": pid,
                "section_title": sec,
                "content": content.strip(),
                "score": score,
                "rank": rank,
            })

        normalized_list.sort(key=lambda x: x["rank"])

        seen_chunk_ids = set()
        seen_norm_texts = set()
        kept_items: List[EvidenceContextItem] = []
        formatted_blocks: List[str] = []

        accumulated_tokens = 0
        dropped_duplicates = 0
        truncated_by_budget = 0

        for cand in normalized_list:
            cid = cand["chunk_id"]
            norm_text = _normalize_whitespace(cand["content"])

            if (cid and cid in seen_chunk_ids) or norm_text in seen_norm_texts:
                dropped_duplicates += 1
                continue

            if cid:
                seen_chunk_ids.add(cid)
            seen_norm_texts.add(norm_text)

            label = f"E{len(kept_items) + 1}"
            sec_title = cand["section_title"] or "Unknown Section"
            header = (
                f"[{label}] (chunk_id={cid}, section={sec_title}, rank={cand['rank']})"
                if self.include_section_headers
                else f"[{label}] (chunk_id={cid})"
            )
            block_text = f"{header}\n{cand['content']}"
            block_tokens = estimate_tokens(block_text)

            if accumulated_tokens + block_tokens <= self.max_context_tokens:
                kept_items.append(
                    EvidenceContextItem(
                        evidence_id=label,
                        chunk_id=cid,
                        paper_id=cand["paper_id"],
                        section_title=cand["section_title"],
                        content=cand["content"],
                        rank=cand["rank"],
                        retrieval_score=cand["score"],
                        token_count_estimate=block_tokens,
                        truncated=False,
                    )
                )
                formatted_blocks.append(block_text)
                accumulated_tokens += block_tokens
            else:
                # Rank-1 truncation fallback if the very first item exceeds total budget
                if len(kept_items) == 0 and self.truncate_rank1_if_needed:
                    header_tokens = estimate_tokens(header)
                    avail_tokens = max(16, self.max_context_tokens - header_tokens - 4)
                    trimmed_content = _truncate_text_to_token_budget(cand["content"], avail_tokens)
                    if trimmed_content:
                        trimmed_block = f"{header}\n{trimmed_content}"
                        trimmed_tokens = estimate_tokens(trimmed_block)
                        kept_items.append(
                            EvidenceContextItem(
                                evidence_id=label,
                                chunk_id=cid,
                                paper_id=cand["paper_id"],
                                section_title=cand["section_title"],
                                content=trimmed_content,
                                rank=cand["rank"],
                                retrieval_score=cand["score"],
                                token_count_estimate=trimmed_tokens,
                                truncated=True,
                            )
                        )
                        formatted_blocks.append(trimmed_block)
                        accumulated_tokens += trimmed_tokens
                        truncated_by_budget += 1
                else:
                    # Remaining passages cannot fit; count how many unique passages were dropped
                    truncated_by_budget += 1
                # Stop adding further items to preserve strict rank-prefix packing
                break

        formatted_context = "\n\n".join(formatted_blocks)
        return BuiltContext(
            items=kept_items,
            formatted_context=formatted_context,
            total_tokens_estimate=accumulated_tokens,
            max_context_tokens=self.max_context_tokens,
            dropped_duplicate_count=dropped_duplicates,
            truncated_by_budget_count=truncated_by_budget,
            is_empty=(len(kept_items) == 0),
        )
