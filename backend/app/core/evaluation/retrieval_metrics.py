"""Retrieval evaluation harness implementing Recall@K, HitRate@K, and MRR.

Adheres to strict tiered relevance criteria:
- Tier 1 (Strict): Exact passage matches only.
- Tier 2 (Broad): Exact + High-overlap (>=50% token overlap) matches.
- Partial Overlap (20%-50%): Documented separately, excluded from true gold sets.
- Zero-evidence / unanswerable questions: Handled in separate partition.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np


@dataclass
class QuestionRetrievalMetrics:
    """Individual retrieval metrics for a single question."""

    question_id: str
    paper_id: str
    has_gold_evidence: bool
    gold_chunk_ids_strict: Set[str] = field(default_factory=set)  # Exact only
    gold_chunk_ids_broad: Set[str] = field(default_factory=set)   # Exact + High overlap
    partial_chunk_ids: Set[str] = field(default_factory=set)      # 20% - 50%
    retrieved_chunk_ids: List[str] = field(default_factory=list)

    # Tier 1: Strict (Exact Matches Only)
    recall_at_1_strict: float = 0.0
    recall_at_3_strict: float = 0.0
    recall_at_5_strict: float = 0.0
    recall_at_10_strict: float = 0.0
    hit_at_1_strict: float = 0.0
    hit_at_3_strict: float = 0.0
    hit_at_5_strict: float = 0.0
    hit_at_10_strict: float = 0.0
    mrr_strict: float = 0.0

    # Tier 2: Broad (Exact + High Overlap >= 50%)
    recall_at_1_broad: float = 0.0
    recall_at_3_broad: float = 0.0
    recall_at_5_broad: float = 0.0
    recall_at_10_broad: float = 0.0
    hit_at_1_broad: float = 0.0
    hit_at_3_broad: float = 0.0
    hit_at_5_broad: float = 0.0
    hit_at_10_broad: float = 0.0
    mrr_broad: float = 0.0

    # Diagnostic metadata
    partial_overlap_count_in_top10: int = 0
    first_gold_rank_strict: Optional[int] = None
    first_gold_rank_broad: Optional[int] = None


def compute_single_question_metrics(
    question_id: str,
    paper_id: str,
    retrieved_chunk_ids: List[str],
    gold_strict: Set[str],
    gold_broad: Set[str],
    partial_chunks: Optional[Set[str]] = None,
) -> QuestionRetrievalMetrics:
    """Compute exact, broad, and partial retrieval metrics for one question."""
    partial_set = partial_chunks or set()
    has_gold = bool(gold_broad or gold_strict)

    q_metrics = QuestionRetrievalMetrics(
        question_id=question_id,
        paper_id=paper_id,
        has_gold_evidence=has_gold,
        gold_chunk_ids_strict=gold_strict,
        gold_chunk_ids_broad=gold_broad,
        partial_chunk_ids=partial_set,
        retrieved_chunk_ids=retrieved_chunk_ids,
    )

    if not has_gold:
        return q_metrics

    # Count partial overlaps in top-10 for transparency
    top_10 = retrieved_chunk_ids[:10]
    q_metrics.partial_overlap_count_in_top10 = sum(1 for cid in top_10 if cid in partial_set)

    # 1. Evaluate Tier 1 (Strict: Exact matches only)
    if gold_strict:
        total_strict = len(gold_strict)
        for k in (1, 3, 5, 10):
            sub_k = retrieved_chunk_ids[:k]
            intersect = set(sub_k) & gold_strict
            rec = len(intersect) / total_strict
            hit = 1.0 if len(intersect) > 0 else 0.0

            if k == 1:
                q_metrics.recall_at_1_strict = rec
                q_metrics.hit_at_1_strict = hit
            elif k == 3:
                q_metrics.recall_at_3_strict = rec
                q_metrics.hit_at_3_strict = hit
            elif k == 5:
                q_metrics.recall_at_5_strict = rec
                q_metrics.hit_at_5_strict = hit
            elif k == 10:
                q_metrics.recall_at_10_strict = rec
                q_metrics.hit_at_10_strict = hit

        # MRR Strict
        for rank, cid in enumerate(retrieved_chunk_ids, start=1):
            if cid in gold_strict:
                q_metrics.first_gold_rank_strict = rank
                q_metrics.mrr_strict = 1.0 / rank
                break

    # 2. Evaluate Tier 2 (Broad: Exact + High Overlap >= 50%)
    if gold_broad:
        total_broad = len(gold_broad)
        for k in (1, 3, 5, 10):
            sub_k = retrieved_chunk_ids[:k]
            intersect = set(sub_k) & gold_broad
            rec = len(intersect) / total_broad
            hit = 1.0 if len(intersect) > 0 else 0.0

            if k == 1:
                q_metrics.recall_at_1_broad = rec
                q_metrics.hit_at_1_broad = hit
            elif k == 3:
                q_metrics.recall_at_3_broad = rec
                q_metrics.hit_at_3_broad = hit
            elif k == 5:
                q_metrics.recall_at_5_broad = rec
                q_metrics.hit_at_5_broad = hit
            elif k == 10:
                q_metrics.recall_at_10_broad = rec
                q_metrics.hit_at_10_broad = hit

        # MRR Broad
        for rank, cid in enumerate(retrieved_chunk_ids, start=1):
            if cid in gold_broad:
                q_metrics.first_gold_rank_broad = rank
                q_metrics.mrr_broad = 1.0 / rank
                break

    return q_metrics


def aggregate_retrieval_metrics(
    question_metrics_list: List[QuestionRetrievalMetrics],
) -> Dict[str, Any]:
    """Aggregate per-question retrieval metrics into a macro-averaged benchmark summary."""
    total_questions = len(question_metrics_list)
    evaluated_questions = [qm for qm in question_metrics_list if qm.has_gold_evidence]
    excluded_questions = [qm for qm in question_metrics_list if not qm.has_gold_evidence]

    n_eval = len(evaluated_questions)

    if n_eval == 0:
        return {
            "total_questions": total_questions,
            "evaluated_questions_count": 0,
            "excluded_no_evidence_count": len(excluded_questions),
            "tier1_strict": {},
            "tier2_broad": {},
        }

    # Strict Tier Aggregation (filter to questions that actually possess strict exact gold evidence)
    strict_eval = [qm for qm in evaluated_questions if len(qm.gold_chunk_ids_strict) > 0]
    n_strict = len(strict_eval)

    tier1_strict = {
        "questions_evaluated": n_strict,
        "mean_recall_at_1": round(float(np.mean([qm.recall_at_1_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "mean_recall_at_3": round(float(np.mean([qm.recall_at_3_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "mean_recall_at_5": round(float(np.mean([qm.recall_at_5_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "mean_recall_at_10": round(float(np.mean([qm.recall_at_10_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "hit_rate_at_1": round(float(np.mean([qm.hit_at_1_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "hit_rate_at_3": round(float(np.mean([qm.hit_at_3_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "hit_rate_at_5": round(float(np.mean([qm.hit_at_5_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "hit_rate_at_10": round(float(np.mean([qm.hit_at_10_strict for qm in strict_eval])), 4) if n_strict else 0.0,
        "mrr": round(float(np.mean([qm.mrr_strict for qm in strict_eval])), 4) if n_strict else 0.0,
    }

    # Broad Tier Aggregation (Exact + High Overlap >= 50%)
    tier2_broad = {
        "questions_evaluated": n_eval,
        "mean_recall_at_1": round(float(np.mean([qm.recall_at_1_broad for qm in evaluated_questions])), 4),
        "mean_recall_at_3": round(float(np.mean([qm.recall_at_3_broad for qm in evaluated_questions])), 4),
        "mean_recall_at_5": round(float(np.mean([qm.recall_at_5_broad for qm in evaluated_questions])), 4),
        "mean_recall_at_10": round(float(np.mean([qm.recall_at_10_broad for qm in evaluated_questions])), 4),
        "hit_rate_at_1": round(float(np.mean([qm.hit_at_1_broad for qm in evaluated_questions])), 4),
        "hit_rate_at_3": round(float(np.mean([qm.hit_at_3_broad for qm in evaluated_questions])), 4),
        "hit_rate_at_5": round(float(np.mean([qm.hit_at_5_broad for qm in evaluated_questions])), 4),
        "hit_rate_at_10": round(float(np.mean([qm.hit_at_10_broad for qm in evaluated_questions])), 4),
        "mrr": round(float(np.mean([qm.mrr_broad for qm in evaluated_questions])), 4),
    }

    # Partial Overlap Diagnostics
    total_partials_in_top10 = sum(qm.partial_overlap_count_in_top10 for qm in evaluated_questions)

    return {
        "total_questions_in_benchmark": total_questions,
        "evaluated_questions_count": n_eval,
        "excluded_no_evidence_count": len(excluded_questions),
        "exclusion_reason": "Questions marked unanswerable or lacking aligned body-evidence chunks",
        "partial_overlaps_observed_in_top10": total_partials_in_top10,
        "tier1_strict_exact_matches": tier1_strict,
        "tier2_broad_evidence_matches": tier2_broad,
    }
