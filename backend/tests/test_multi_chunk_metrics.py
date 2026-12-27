"""Unit tests for standalone multi-chunk retrieval evaluation metrics.

Tests all core mathematical invariants and policies:
1. Lexical token deduplication across overlapping chunks.
2. Monotonicity of cumulative coverage across increasing horizons K.
3. Multi-annotator behavior: Max-Over-Annotators vs Question-Level Union.
4. Per-annotator greedy maximum-coverage reference properties.
5. Relative Retrieval Efficiency (RRE) and zero-oracle exclusion handling.
6. Prefix Whole-Chunk Packing Policy with Mandatory Rank-1 Fallback.
7. Edge cases: empty evidence, empty retrieval, unanswerable queries.
"""

import sys
from pathlib import Path

# Path setup to import from backend
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.evaluation.multi_chunk_metrics import (
    accumulate_chunks_by_budget,
    compute_coverage_for_annotator,
    compute_max_annotator_coverage,
    compute_per_annotator_greedy_oracle,
    compute_relative_retrieval_efficiency,
    tokenize_alphanumeric,
)


def test_token_deduplication():
    """Verify that identical tokens across overlapping chunks are not double counted."""
    gold_tokens = {"neural", "networks", "optimization", "deep"}
    chunk1 = "deep neural networks and representations"  # matches: deep, neural, networks
    chunk2 = "neural networks optimization algorithms"  # matches: neural, networks, optimization

    # Individually
    cov1 = compute_coverage_for_annotator([chunk1], gold_tokens)
    assert round(cov1, 4) == 0.75  # 3/4 (deep, neural, networks)

    # Combined (union)
    cov_union = compute_coverage_for_annotator([chunk1, chunk2], gold_tokens)
    # The union has: deep, neural, networks, optimization (all 4/4)
    assert cov_union == 1.0, f"Expected 1.0, got {cov_union}"
    print("PASS: test_token_deduplication")


def test_monotonicity_across_k():
    """Verify that cumulative coverage is non-decreasing as K increases."""
    gold_tokens = {"transformers", "attention", "mechanism", "encoder", "decoder", "self"}
    chunks = [
        "self attention mechanism in neural models",   # matches: self, attention, mechanism (3)
        "convolutional neural layers without attention", # matches: attention (already covered)
        "encoder and decoder architectures for seq2seq", # matches: encoder, decoder (2 new)
        "transformers models based on attention",        # matches: transformers, attention (1 new)
    ]

    covs = []
    for k in range(1, len(chunks) + 1):
        c = compute_coverage_for_annotator(chunks[:k], gold_tokens)
        covs.append(c)

    # Monotonicity check
    for i in range(len(covs) - 1):
        assert covs[i] <= covs[i + 1], f"Monotonicity violated at rank {i}: {covs[i]} > {covs[i+1]}"

    assert covs[0] == 3 / 6  # 0.50
    assert covs[1] == 3 / 6  # 0.50 (no new tokens)
    assert covs[2] == 5 / 6  # ~0.8333 (added encoder, decoder)
    assert covs[3] == 6 / 6  # 1.0 (added transformers)
    print("PASS: test_monotonicity_across_k")


def test_max_over_annotators_vs_union():
    """Verify that Max-Over-Annotators recognizes alternative valid evidence."""
    # Annotator 1 cites Section 2
    ann1_gold = {"bert", "pretraining", "masked", "language"}
    # Annotator 2 cites Section 4
    ann2_gold = {"roberta", "dynamic", "masking", "hyperparameters"}

    # Retrieved chunk matches Annotator 1 perfectly, but Annotator 2 not at all
    retrieved = ["bert pretraining uses masked language modeling"]

    cov_max, cov_union = compute_max_annotator_coverage(retrieved, [ann1_gold, ann2_gold])

    assert cov_max == 1.0, f"Expected cov_max=1.0, got {cov_max}"
    # Union gold has 8 distinct tokens, retrieved matches 4 of them (4/8 = 0.50)
    assert round(cov_union, 4) == 0.50, f"Expected cov_union=0.50, got {cov_union}"
    assert cov_max >= cov_union
    print("PASS: test_max_over_annotators_vs_union")


def test_greedy_oracle_optimality_and_bounds():
    """Verify per-annotator greedy oracle behavior and bounds."""
    ann1_gold = {"a", "b", "c", "d", "e", "f"}
    
    # Candidate pool:
    # Chunk 1: {a, b, c} (overlap 3/6)
    # Chunk 2: {a, b, c} (redundant with Chunk 1, overlap 3/6)
    # Chunk 3: {d, e, f} (complementary to Chunk 1, overlap 3/6)
    candidates = [
        {"chunk_id": "c1", "content": "a b c"},
        {"chunk_id": "c2", "content": "a b c"},
        {"chunk_id": "c3", "content": "d e f"},
    ]

    # At K=1, greedy picks any chunk with 3 tokens -> 3/6 = 0.50
    g_k1 = compute_per_annotator_greedy_oracle(candidates, [ann1_gold], k=1)
    assert round(g_k1, 4) == 0.50

    # At K=2, individual overlap heuristic might pick (c1, c2) = 0.50.
    # Greedy picks c1, then sees c3 adds 3 new tokens while c2 adds 0.
    # Greedy picks (c1, c3) -> 6/6 = 1.0!
    g_k2 = compute_per_annotator_greedy_oracle(candidates, [ann1_gold], k=2)
    assert g_k2 == 1.0, f"Greedy should achieve 1.0 by selecting complementary chunks, got {g_k2}"
    print("PASS: test_greedy_oracle_optimality_and_bounds")


def test_relative_retrieval_efficiency_zero_handling():
    """Verify RRE computation and explicit zero-oracle exclusion."""
    # Normal case: Actual achieves 0.6, Oracle achieves 0.8 -> 0.6 / 0.8 = 0.75
    rre = compute_relative_retrieval_efficiency(0.60, 0.80)
    assert round(rre, 4) == 0.75

    # Zero-oracle case: No chunk contains any gold tokens (oracle = 0.0)
    # RRE must be None (undefined), NOT 0.0
    rre_zero = compute_relative_retrieval_efficiency(0.0, 0.0)
    assert rre_zero is None, f"Expected None for zero oracle, got {rre_zero}"
    print("PASS: test_relative_retrieval_efficiency_zero_handling")


def test_budget_accumulation_policy():
    """Verify Prefix Whole-Chunk Packing Policy with Mandatory Rank-1 Fallback."""
    chunks = [
        {"chunk_id": "c1", "content": "first", "token_count": 200},
        {"chunk_id": "c2", "content": "second", "token_count": 250},
        {"chunk_id": "c3", "content": "third", "token_count": 200},
    ]

    # Target Budget B = 500:
    # Rank 1 (200) fits (200 <= 500)
    # Rank 2 (250) fits (200 + 250 = 450 <= 500)
    # Rank 3 (200) breaches (450 + 200 = 650 > 500) -> STOP.
    res500 = accumulate_chunks_by_budget(chunks, token_budget=500)
    assert res500["chunks_count"] == 2
    assert res500["accumulated_tokens"] == 450
    assert not res500["is_fallback_rank1"]
    assert not res500["is_over_budget"]

    # Target Budget B = 1000:
    # All three fit (200 + 250 + 200 = 650 <= 1000)
    res1000 = accumulate_chunks_by_budget(chunks, token_budget=1000)
    assert res1000["chunks_count"] == 3
    assert res1000["accumulated_tokens"] == 650

    # Mandatory Rank-1 Fallback:
    # Rank 1 alone is 600 tokens, Target Budget B = 500
    oversized_chunks = [
        {"chunk_id": "big1", "content": "very long section aware paragraph", "token_count": 600},
        {"chunk_id": "c2", "content": "second paragraph", "token_count": 100},
    ]
    res_oversized = accumulate_chunks_by_budget(oversized_chunks, token_budget=500)
    assert res_oversized["chunks_count"] == 1
    assert res_oversized["accumulated_tokens"] == 600
    assert res_oversized["is_fallback_rank1"] is True
    assert res_oversized["is_over_budget"] is True
    print("PASS: test_budget_accumulation_policy")


def test_empty_and_unanswerable_handling():
    """Verify edge case handling for empty annotators and unanswerable questions."""
    # Unanswerable question has empty evidence sets
    cov_max, cov_union = compute_max_annotator_coverage(["some retrieved text"], [set(), set()])
    assert cov_max == 0.0
    assert cov_union == 0.0

    # Empty candidate pool in oracle
    oracle_cov = compute_per_annotator_greedy_oracle([], [{"word1", "word2"}], k=5)
    assert oracle_cov == 0.0
    print("PASS: test_empty_and_unanswerable_handling")


if __name__ == "__main__":
    print("=" * 70)
    print("Running Standalone Multi-Chunk Metrics Verification Suite")
    print("=" * 70)
    test_token_deduplication()
    test_monotonicity_across_k()
    test_max_over_annotators_vs_union()
    test_greedy_oracle_optimality_and_bounds()
    test_relative_retrieval_efficiency_zero_handling()
    test_budget_accumulation_policy()
    test_empty_and_unanswerable_handling()
    print("=" * 70)
    print("ALL 7 UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)
