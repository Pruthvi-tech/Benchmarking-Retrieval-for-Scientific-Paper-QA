"""Synthetic and mathematical unit tests for Recall@K and MRR calculations."""

import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    compute_single_question_metrics,
)


def test_synthetic_case_1_rank_1():
    """Case 1: Single gold chunk at rank 1. Expected Recall@K=1.0, MRR=1.0."""
    retrieved = ["c1", "c2", "c3", "c4", "c5"]
    gold = {"c1"}

    metrics = compute_single_question_metrics(
        question_id="Q1",
        paper_id="P1",
        retrieved_chunk_ids=retrieved,
        gold_strict=gold,
        gold_broad=gold,
    )

    assert metrics.has_gold_evidence is True
    assert metrics.recall_at_1_strict == 1.0
    assert metrics.recall_at_3_strict == 1.0
    assert metrics.recall_at_5_strict == 1.0
    assert metrics.recall_at_10_strict == 1.0
    assert metrics.hit_at_1_strict == 1.0
    assert metrics.first_gold_rank_strict == 1
    assert metrics.mrr_strict == 1.0


def test_synthetic_case_2_multiple_gold_chunks():
    """Case 2: 2 gold chunks ranked at positions 2 and 5.

    Expected:
    - Recall@1 = 0/2 = 0.0
    - Recall@3 = 1/2 = 0.5 (Hit@3 = 1.0)
    - Recall@5 = 2/2 = 1.0 (Hit@5 = 1.0)
    - MRR = 1/2 = 0.5
    """
    retrieved = ["c_irr1", "c_gold1", "c_irr2", "c_irr3", "c_gold2", "c_irr4"]
    gold = {"c_gold1", "c_gold2"}

    metrics = compute_single_question_metrics(
        question_id="Q2",
        paper_id="P1",
        retrieved_chunk_ids=retrieved,
        gold_strict=gold,
        gold_broad=gold,
    )

    assert metrics.recall_at_1_strict == 0.0
    assert metrics.hit_at_1_strict == 0.0

    assert metrics.recall_at_3_strict == 0.5
    assert metrics.hit_at_3_strict == 1.0

    assert metrics.recall_at_5_strict == 1.0
    assert metrics.hit_at_5_strict == 1.0

    assert metrics.first_gold_rank_strict == 2
    assert metrics.mrr_strict == 0.5


def test_synthetic_case_3_missing_evidence():
    """Case 3: Gold evidence not retrieved in top 10. Expected Recall@K=0, MRR=0."""
    retrieved = [f"irr_{i}" for i in range(10)]
    gold = {"c_gold_missing"}

    metrics = compute_single_question_metrics(
        question_id="Q3",
        paper_id="P1",
        retrieved_chunk_ids=retrieved,
        gold_strict=gold,
        gold_broad=gold,
    )

    assert metrics.recall_at_1_strict == 0.0
    assert metrics.recall_at_3_strict == 0.0
    assert metrics.recall_at_5_strict == 0.0
    assert metrics.recall_at_10_strict == 0.0
    assert metrics.hit_at_10_strict == 0.0
    assert metrics.first_gold_rank_strict is None
    assert metrics.mrr_strict == 0.0


def test_synthetic_case_4_rank_4():
    """Case 4: Gold chunk ranked at position 4. Expected MRR = 1/4 = 0.25."""
    retrieved = ["c1", "c2", "c3", "c_gold", "c5"]
    gold = {"c_gold"}

    metrics = compute_single_question_metrics(
        question_id="Q4",
        paper_id="P1",
        retrieved_chunk_ids=retrieved,
        gold_strict=gold,
        gold_broad=gold,
    )

    assert metrics.recall_at_1_strict == 0.0
    assert metrics.recall_at_3_strict == 0.0
    assert metrics.recall_at_5_strict == 1.0
    assert metrics.first_gold_rank_strict == 4
    assert metrics.mrr_strict == 0.25


def test_synthetic_case_5_unanswerable_exclusion():
    """Case 5: Question with no gold evidence (unanswerable)."""
    retrieved = ["c1", "c2", "c3"]
    metrics = compute_single_question_metrics(
        question_id="Q5_unans",
        paper_id="P1",
        retrieved_chunk_ids=retrieved,
        gold_strict=set(),
        gold_broad=set(),
    )
    assert metrics.has_gold_evidence is False
    assert metrics.mrr_strict == 0.0


def test_synthetic_macro_aggregation():
    """Case 6: Macro aggregate across Case 1 (1.0), Case 2 (0.5), Case 4 (0.25).

    Manually calculated expected averages:
    - Recall@1: (1.0 + 0.0 + 0.0) / 3 = 0.3333
    - Recall@3: (1.0 + 0.5 + 0.0) / 3 = 0.5000
    - Recall@5: (1.0 + 1.0 + 1.0) / 3 = 1.0000
    - MRR:      (1.0 + 0.5 + 0.25) / 3 = 1.75 / 3 = 0.5833
    """
    m1 = compute_single_question_metrics("Q1", "P1", ["g1", "x", "y"], {"g1"}, {"g1"})
    m2 = compute_single_question_metrics("Q2", "P1", ["x", "g2_a", "y", "z", "g2_b"], {"g2_a", "g2_b"}, {"g2_a", "g2_b"})
    m4 = compute_single_question_metrics("Q4", "P1", ["x", "y", "z", "g4", "w"], {"g4"}, {"g4"})
    m_unans = compute_single_question_metrics("Q_un", "P1", ["x", "y"], set(), set())

    agg = aggregate_retrieval_metrics([m1, m2, m4, m_unans])

    assert agg["total_questions_in_benchmark"] == 4
    assert agg["evaluated_questions_count"] == 3
    assert agg["excluded_no_evidence_count"] == 1

    strict = agg["tier1_strict_exact_matches"]
    assert abs(strict["mean_recall_at_1"] - 0.3333) < 0.001
    assert abs(strict["mean_recall_at_3"] - 0.5000) < 0.001
    assert abs(strict["mean_recall_at_5"] - 1.0000) < 0.001
    assert abs(strict["mrr"] - 0.5833) < 0.001


def test_partial_overlap_never_counted_as_gold():
    """Case 7: Partial overlap chunks must not be counted in Recall or MRR."""
    retrieved = ["c_part", "c_irr"]
    partial_chunks = {"c_part"}
    gold_strict = set()
    gold_broad = set()

    metrics = compute_single_question_metrics(
        question_id="Q7",
        paper_id="P1",
        retrieved_chunk_ids=retrieved,
        gold_strict=gold_strict,
        gold_broad=gold_broad,
        partial_chunks=partial_chunks,
    )
    # Must be tracked as zero-gold query
    assert metrics.has_gold_evidence is False
    assert metrics.recall_at_5_strict == 0.0
    assert metrics.mrr_strict == 0.0


if __name__ == "__main__":
    test_synthetic_case_1_rank_1()
    test_synthetic_case_2_multiple_gold_chunks()
    test_synthetic_case_3_missing_evidence()
    test_synthetic_case_4_rank_4()
    test_synthetic_case_5_unanswerable_exclusion()
    test_synthetic_macro_aggregation()
    test_partial_overlap_never_counted_as_gold()
    print("All synthetic retrieval metric unit tests passed successfully! [OK]")
