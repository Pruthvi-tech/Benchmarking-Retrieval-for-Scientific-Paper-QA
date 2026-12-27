"""Unit tests for extractive and generative answer evaluation metrics.

Tests cover:
1. Exact match for identical answers.
2. Case, article, and punctuation normalization.
3. Token-level precision, recall, and F1 calculation.
4. Partial answer matches and token overlap.
5. Multiple annotator references using Max-Over-Annotators.
6. Extractive vs abstractive answers.
7. Yes/No answer polarity evaluation.
8. Unanswerable question handling across valid and invalid combinations.
9. Empty and invalid predictions.
10. Zero-token and whitespace edge cases.
"""

import sys
from pathlib import Path

# Path setup to import from backend
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.evaluation.answer_metrics import (
    aggregate_answer_metrics,
    compute_exact_match,
    compute_token_f1,
    evaluate_answer_multi_annotator,
    is_unanswerable_prediction,
    normalize_answer,
)


def test_normalization():
    """Verify standard QASPER/SQuAD normalization rules."""
    # Lowercase, strip punctuation, remove articles, collapse whitespace
    assert normalize_answer("The quick, brown fox.") == "quick brown fox"
    assert normalize_answer("A convolutional neural network!") == "convolutional neural network"
    assert normalize_answer("An   optimization algorithm   ") == "optimization algorithm"
    assert normalize_answer("BERT: Pre-training of Deep Bidirectional Transformers") == "bert pretraining of deep bidirectional transformers"
    assert normalize_answer("") == ""
    assert normalize_answer(None) == ""
    print("PASS: test_normalization")


def test_exact_match_identical_and_normalized():
    """Verify EM for identical and normalization-equivalent strings."""
    # Exact identical
    assert compute_exact_match("transformer model", "transformer model") == 1.0
    # Normalization-equivalent (casing, punctuation, articles)
    assert compute_exact_match("The Transformer Model.", "transformer model") == 1.0
    assert compute_exact_match("A recurrent unit!", "recurrent unit") == 1.0
    # Different answers
    assert compute_exact_match("LSTM", "GRU") == 0.0
    print("PASS: test_exact_match_identical_and_normalized")


def test_token_f1_partial_overlap():
    """Verify token-level precision, recall, and F1 on partial overlaps."""
    pred = "deep convolutional neural network"  # 4 tokens: deep, convolutional, neural, network
    ref = "convolutional neural network model"  # 4 tokens: convolutional, neural, network, model

    # Overlap = 3 tokens (convolutional, neural, network)
    # Precision = 3/4 = 0.75
    # Recall = 3/4 = 0.75
    # F1 = 2 * (0.75 * 0.75) / (0.75 + 0.75) = 0.75
    prec, rec, f1 = compute_token_f1(pred, ref)
    assert round(prec, 4) == 0.75
    assert round(rec, 4) == 0.75
    assert round(f1, 4) == 0.75

    # Asymmetric length
    pred2 = "support vector machines" # 3 tokens
    ref2 = "linear support vector machines with kernels" # 6 tokens: linear, support, vector, machines, with, kernels
    # Overlap = 3 tokens (support, vector, machines)
    # Precision = 3/3 = 1.0
    # Recall = 3/6 = 0.5
    # F1 = 2 * (1.0 * 0.5) / (1.0 + 0.5) = 1.0 / 1.5 = 2/3 ~ 0.6667
    p2, r2, f2 = compute_token_f1(pred2, ref2)
    assert round(p2, 4) == 1.0
    assert round(r2, 4) == 0.50
    assert round(f2, 4) == 0.6667

    # Disjoint tokens
    p_dis, r_dis, f_dis = compute_token_f1("random forest", "logistic regression")
    assert p_dis == 0.0 and r_dis == 0.0 and f_dis == 0.0
    print("PASS: test_token_f1_partial_overlap")


def test_yes_no_answers():
    """Verify Yes/No answer polarity handling."""
    # Positive matches
    assert compute_exact_match("Yes", "yes", answer_type="yes_no") == 1.0
    assert compute_exact_match("yes, it is.", "Yes", answer_type="yes_no") == 1.0
    p, r, f1 = compute_token_f1("Yes", "yes", answer_type="yes_no")
    assert p == 1.0 and r == 1.0 and f1 == 1.0

    # Negative matches
    assert compute_exact_match("No", "no", answer_type="yes_no") == 1.0
    assert compute_exact_match("No, they do not.", "No", answer_type="yes_no") == 1.0

    # Polarity mismatches
    assert compute_exact_match("Yes", "No", answer_type="yes_no") == 0.0
    assert compute_exact_match("No", "Yes", answer_type="yes_no") == 0.0
    p_mismatch, r_mismatch, f_mismatch = compute_token_f1("Yes", "No", answer_type="yes_no")
    assert p_mismatch == 0.0 and r_mismatch == 0.0 and f_mismatch == 0.0
    print("PASS: test_yes_no_answers")


def test_unanswerable_questions():
    """Verify evaluation policy for unanswerable questions."""
    # Both model and reference identify unanswerable -> 1.0 (Hit)
    for cue in ["Unanswerable", "unanswerable", "cannot be answered", "none", "", None]:
        em = compute_exact_match(prediction=cue, reference="Unanswerable", is_unanswerable=True)
        p, r, f1 = compute_token_f1(prediction=cue, reference="Unanswerable", is_unanswerable=True)
        assert em == 1.0, f"Failed EM for cue {repr(cue)}"
        assert f1 == 1.0, f"Failed F1 for cue {repr(cue)}"

    # Reference is unanswerable, but model predicted a hallucinated answer -> 0.0 (False Positive)
    em_fp = compute_exact_match(prediction="42 accuracy", reference="Unanswerable", is_unanswerable=True)
    p_fp, r_fp, f1_fp = compute_token_f1(prediction="42 accuracy", reference="Unanswerable", is_unanswerable=True)
    assert em_fp == 0.0
    assert f1_fp == 0.0

    # Reference is answerable, but model predicted unanswerable -> 0.0 (False Negative)
    em_fn = compute_exact_match(prediction="unanswerable", reference="Support Vector Machine", is_unanswerable=False)
    p_fn, r_fn, f1_fn = compute_token_f1(prediction="unanswerable", reference="Support Vector Machine", is_unanswerable=False)
    assert em_fn == 0.0
    assert f1_fn == 0.0
    print("PASS: test_unanswerable_questions")


def test_multiple_annotators_max_aggregation():
    """Verify Max-Over-Annotators aggregation across multiple reference answers."""
    references = [
        {"reference_answer": "linear regression model", "is_answerable": True, "answer_type": "extractive"},
        {"reference_answer": "support vector classification", "is_answerable": True, "answer_type": "extractive"},
    ]

    # Prediction matches Annotator 2 perfectly, but Annotator 1 not at all
    pred = "support vector classification"
    res = evaluate_answer_multi_annotator(pred, references)

    assert res["exact_match"] == 1.0
    assert res["f1"] == 1.0
    assert res["best_annotator_index"] == 1  # matched annotator 2
    assert len(res["annotator_scores"]) == 2
    assert res["annotator_scores"][0]["f1"] == 0.0
    assert res["annotator_scores"][1]["f1"] == 1.0

    # Prediction matches partially across both: picks the higher F1
    pred_partial = "support vector regression"
    # Overlap with ann 1: "regression" (1/3 pred, 1/3 ref -> F1=0.3333)
    # Overlap with ann 2: "support", "vector" (2/3 pred, 2/3 ref -> F1=0.6667)
    res_part = evaluate_answer_multi_annotator(pred_partial, references)
    assert round(res_part["f1"], 4) == 0.6667
    assert res_part["best_annotator_index"] == 1
    print("PASS: test_multiple_annotators_max_aggregation")


def test_extractive_and_abstractive_mixed():
    """Verify questions with mixed extractive and abstractive annotations."""
    references = [
        {"reference_answer": "54.2%", "is_answerable": True, "answer_type": "extractive"},
        {"reference_answer": "the accuracy reached 54.2 percent on test set", "is_answerable": True, "answer_type": "abstractive"},
    ]

    pred_exact = "54.2%"
    res = evaluate_answer_multi_annotator(pred_exact, references)
    assert res["exact_match"] == 1.0  # matches extractive annotator 0
    assert res["f1"] == 1.0
    print("PASS: test_extractive_and_abstractive_mixed")


def test_empty_and_zero_token_edge_cases():
    """Verify handling of empty strings, None, whitespace, and punctuation-only inputs."""
    # Punctuation only normalized to empty
    assert normalize_answer("!@#$%^&*()") == ""

    # Answerable question with empty prediction gives 0.0 (model gave no answer)
    em = compute_exact_match("", "valid answer", is_unanswerable=False)
    p, r, f1 = compute_token_f1("", "valid answer", is_unanswerable=False)
    assert em == 0.0 and f1 == 0.0

    # Unanswerable question with empty prediction gives 1.0 (correctly identified no answer)
    em_unans_empty = compute_exact_match("", "", is_unanswerable=True)
    assert em_unans_empty == 1.0

    # Multi-annotator with empty references list
    res_empty_refs = evaluate_answer_multi_annotator("some answer", [])
    assert res_empty_refs["exact_match"] == 0.0
    assert res_empty_refs["f1"] == 0.0
    print("PASS: test_empty_and_zero_token_edge_cases")


def test_aggregate_answer_metrics():
    """Verify macro-averaging and breakdown by answer type."""
    evaluations = [
        {"exact_match": 1.0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "primary_answer_type": "extractive"},
        {"exact_match": 0.0, "f1": 0.5, "precision": 0.5, "recall": 0.5, "primary_answer_type": "extractive"},
        {"exact_match": 1.0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "primary_answer_type": "yes_no"},
        {"exact_match": 1.0, "f1": 1.0, "precision": 1.0, "recall": 1.0, "primary_answer_type": "unanswerable"},
    ]

    summary = aggregate_answer_metrics(evaluations)
    assert summary["total_questions"] == 4
    # Overall mean EM = (1.0 + 0.0 + 1.0 + 1.0) / 4 = 0.75
    assert summary["overall"]["mean_em"] == 0.75
    # Overall mean F1 = (1.0 + 0.5 + 1.0 + 1.0) / 4 = 3.5 / 4 = 0.875
    assert summary["overall"]["mean_f1"] == 0.875

    # Check extractive breakdown (2 questions: EM = 0.50, F1 = 0.75)
    ext_stats = summary["by_answer_type"]["extractive"]
    assert ext_stats["question_count"] == 2
    assert ext_stats["mean_em"] == 0.50
    assert ext_stats["mean_f1"] == 0.75

    # Check yes_no breakdown (1 question: EM = 1.0, F1 = 1.0)
    assert summary["by_answer_type"]["yes_no"]["mean_em"] == 1.0
    print("PASS: test_aggregate_answer_metrics")


if __name__ == "__main__":
    print("=" * 70)
    print("Running Extractive Answer Metrics Verification Suite")
    print("=" * 70)
    test_normalization()
    test_exact_match_identical_and_normalized()
    test_token_f1_partial_overlap()
    test_yes_no_answers()
    test_unanswerable_questions()
    test_multiple_annotators_max_aggregation()
    test_extractive_and_abstractive_mixed()
    test_empty_and_zero_token_edge_cases()
    test_aggregate_answer_metrics()
    print("=" * 70)
    print("ALL 9 UNIT TESTS PASSED SUCCESSFULLY!")
    print("=" * 70)
