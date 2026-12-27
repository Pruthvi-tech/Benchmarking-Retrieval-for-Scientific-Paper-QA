"""Chunk-to-gold-evidence mapper evaluating whether chunks contain supporting evidence."""

import json
import re
from typing import Any, Dict, List, Tuple
from app.core.chunking.base import ChunkResult


def tokenize(text: str) -> set:
    """Normalize text into lowercase alphanumeric token set."""
    return set(re.findall(r"\b\w+\b", text.lower()))


def evaluate_chunk_evidence_overlap(
    chunk_content: str,
    evidence_text: str,
) -> Tuple[float, bool, str]:
    """Evaluate lexical overlap between a generated chunk and a gold evidence span.

    Returns:
        (overlap_ratio: float, is_gold_evidence: bool, match_type: str)
        match_type is one of: 'exact', 'high_overlap', 'partial_overlap', 'no_match'
    """
    clean_chunk = chunk_content.strip()
    clean_ev = evidence_text.strip()

    if not clean_chunk or not clean_ev:
        return 0.0, False, "no_match"

    # Remove FLOAT SELECTED prefix if comparing caption
    query_ev = clean_ev.replace("FLOAT SELECTED:", "").strip()

    # 1. Exact Substring Containment
    if query_ev.lower() in clean_chunk.lower():
        return 1.0, True, "exact"

    # 2. Token Recall Overlap (Proportion of gold evidence tokens captured inside the chunk)
    ev_tokens = tokenize(query_ev)
    chunk_tokens = tokenize(clean_chunk)

    if not ev_tokens:
        return 0.0, False, "no_match"

    intersection = ev_tokens & chunk_tokens
    recall = len(intersection) / len(ev_tokens)

    if recall >= 0.50:
        return round(recall, 4), True, "high_overlap"
    elif recall >= 0.20:
        # Partial overlap: insufficient for true gold evidence, but recorded accurately
        return round(recall, 4), False, "partial_overlap"
    else:
        return round(recall, 4), False, "no_match"


def map_chunks_to_ground_truths(
    chunks: List[ChunkResult],
    ground_truths: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """Map every chunk to ground truth answers for a paper, recording true gold evidence links.

    Returns:
        List of mapping records:
        - mapping_id: str
        - chunk_id: str
        - answer_id: str
        - overlap_ratio: float
        - is_gold_evidence: bool
        - match_type: str
    """
    mappings = []

    for chunk in chunks:
        for gt in ground_truths:
            answer_id = gt["answer_id"]
            evidence_spans = gt.get("evidence_spans", [])

            best_overlap = 0.0
            best_is_gold = False
            best_match_type = "no_match"

            for ev in evidence_spans:
                ev_text = ev.get("raw_evidence_text") or ev.get("text", "")
                if not ev_text:
                    continue

                overlap, is_gold, match_type = evaluate_chunk_evidence_overlap(
                    chunk.content, ev_text
                )

                if is_gold:
                    best_overlap = max(best_overlap, overlap)
                    best_is_gold = True
                    best_match_type = "exact" if match_type == "exact" else "high_overlap"
                elif overlap > best_overlap:
                    best_overlap = overlap
                    best_match_type = match_type

            # Only record mappings that have non-zero relationship, or record all true gold mappings
            if best_is_gold or best_overlap >= 0.20:
                mapping_id = f"{chunk.chunk_id}_m_{answer_id}"
                mappings.append({
                    "mapping_id": mapping_id,
                    "chunk_id": chunk.chunk_id,
                    "answer_id": answer_id,
                    "overlap_ratio": best_overlap,
                    "is_gold_evidence": best_is_gold,
                    "match_type": best_match_type,
                })

    return mappings
