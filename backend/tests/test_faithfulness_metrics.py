"""Unit tests for faithfulness metrics, scoring rubric, edge cases, and aggregation."""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.evaluation.faithfulness_metrics import (
    EvidencePassage,
    FaithfulnessEvalRequest,
    FaithfulnessEvalResult,
    FaithfulnessVerdict,
    RelevanceVerdict,
    aggregate_faithfulness_results,
    evaluate_edge_case,
    is_empty_answer,
    is_explicit_abstention,
    validate_judge_response_dict,
)


def test_rubric_supported_partial_and_unfaithful():
    """Verify validation and canonical scoring for FAITHFUL, PARTIALLY_FAITHFUL, UNFAITHFUL."""
    supplied = ["chunk_1", "chunk_2"]

    faithful = validate_judge_response_dict(
        {
            "faithfulness_verdict": "FAITHFUL",
            "relevance_score": 0.95,
            "supported_claims": ["Uses AdamW optimizer"],
            "unsupported_claims": [],
            "supporting_evidence_ids": ["chunk_1", "hallucinated_chunk_99"],
            "brief_justification": "Supported by chunk_1.",
        },
        supplied_chunk_ids=supplied,
    )
    assert faithful["faithfulness_score"] == 1.0
    assert faithful["relevance_verdict"] == RelevanceVerdict.RELEVANT.value
    assert faithful["supporting_evidence_ids"] == ["chunk_1"]

    partial = validate_judge_response_dict(
        {
            "faithfulness_verdict": "PARTIALLY_FAITHFUL",
            "relevance_score": 0.8,
            "supported_claims": ["Uses AdamW optimizer"],
            "unsupported_claims": ["Trained on 64 TPUs"],
            "supporting_evidence_ids": ["chunk_1"],
            "brief_justification": "Optimizer is supported; TPU count is unsupported.",
        },
        supplied_chunk_ids=supplied,
    )
    assert partial["faithfulness_score"] == 0.5

    unfaithful = validate_judge_response_dict(
        {
            "faithfulness_verdict": "UNFAITHFUL",
            "relevance_score": 1.0,  # Directly relevant to question, yet unsupported/contradictory!
            "supported_claims": [],
            "unsupported_claims": ["Achieves 99% F1 on QASPER"],
            "supporting_evidence_ids": [],
            "brief_justification": "Contradicts chunk_2 which reports 62% F1.",
        },
        supplied_chunk_ids=supplied,
    )
    assert unfaithful["faithfulness_score"] == 0.0
    assert unfaithful["relevance_score"] == 1.0
    print("PASS: test_rubric_supported_partial_and_unfaithful")


def test_empty_answers_never_rewarded():
    """Verify empty and whitespace answers always score 0.0, even when evidence is missing."""
    for empty_val in [None, "", "   \n\t  "]:
        assert is_empty_answer(empty_val) is True
        assert is_explicit_abstention(empty_val) is False

        req = FaithfulnessEvalRequest(
            question_id="q_empty",
            question_text="What learning rate was used?",
            generated_answer=empty_val,
            retrieved_passages=[],
        )
        res = evaluate_edge_case(req, "test-model", "mock", "v1")
        assert res is not None
        assert res.faithfulness_verdict == FaithfulnessVerdict.UNFAITHFUL.value
        assert res.faithfulness_score == 0.0
        assert res.relevance_score == 0.0
        assert res.evaluation_status == "empty_answer"
    print("PASS: test_empty_answers_never_rewarded")


def test_missing_evidence_and_appropriate_abstention():
    """Verify missing evidence penalizes claims and rewards explicit abstention."""
    # Non-abstaining claim with zero evidence -> UNFAITHFUL (0.0)
    req_hallucinate = FaithfulnessEvalRequest(
        question_id="q_no_ev_claim",
        question_text="What dataset size was used?",
        generated_answer="The authors used 50,000 papers.",
        retrieved_passages=[],
    )
    res_hallucinate = evaluate_edge_case(req_hallucinate, "test-model", "mock", "v1")
    assert res_hallucinate is not None
    assert res_hallucinate.faithfulness_verdict == FaithfulnessVerdict.UNFAITHFUL.value
    assert res_hallucinate.faithfulness_score == 0.0
    assert res_hallucinate.evaluation_status == "missing_evidence"

    # Explicit abstention with zero evidence -> FAITHFUL (1.0), status='appropriate_abstention'
    req_abstain = FaithfulnessEvalRequest(
        question_id="q_no_ev_abstain",
        question_text="What dataset size was used?",
        generated_answer="This question cannot be answered because no relevant evidence was provided.",
        retrieved_passages=[],
    )
    res_abstain = evaluate_edge_case(req_abstain, "test-model", "mock", "v1")
    assert res_abstain is not None
    assert res_abstain.faithfulness_verdict == FaithfulnessVerdict.FAITHFUL.value
    assert res_abstain.faithfulness_score == 1.0
    assert res_abstain.evaluation_status == "appropriate_abstention"

    # Explicit abstention when evidence IS provided -> returns None so LLM judge decides
    req_with_ev = FaithfulnessEvalRequest(
        question_id="q_with_ev_abstain",
        question_text="What dataset size was used?",
        generated_answer="Insufficient information in the context.",
        retrieved_passages=[EvidencePassage(chunk_id="c1", content="We evaluate on 175 papers.")],
    )
    assert evaluate_edge_case(req_with_ev, "test-model", "mock", "v1") is None
    print("PASS: test_missing_evidence_and_appropriate_abstention")


def test_invalid_judge_payloads_rejected():
    """Verify strict schema validation raises ValueError on invalid judge outputs."""
    invalid_cases = [
        {"faithfulness_verdict": "MAYBE", "relevance_score": 0.5, "brief_justification": "x"},
        {"faithfulness_verdict": "FAITHFUL", "relevance_score": 1.5, "brief_justification": "x"},
        {"faithfulness_verdict": "FAITHFUL", "relevance_score": -0.1, "brief_justification": "x"},
        {"faithfulness_verdict": "FAITHFUL", "relevance_score": 0.9, "brief_justification": ""},
        {"faithfulness_verdict": "FAITHFUL", "brief_justification": "missing relevance"},
        "not-a-dict",
    ]
    for bad in invalid_cases:
        raised = False
        try:
            validate_judge_response_dict(bad, ["c1"])
        except ValueError:
            raised = True
        assert raised, f"Expected ValueError for invalid payload: {bad}"
    print("PASS: test_invalid_judge_payloads_rejected")


def test_aggregation_separates_mock_and_real():
    """Verify aggregation refuses silent mixing of mock and real results."""
    r_real = FaithfulnessEvalResult(
        question_id="q1",
        faithfulness_verdict="FAITHFUL",
        faithfulness_score=1.0,
        relevance_score=0.9,
        judge_model="gemini-2.5-flash",
        judge_provider="gemini",
        prompt_version="v1",
        evaluation_mode="real",
        evaluation_status="completed",
    )
    r_mock = FaithfulnessEvalResult(
        question_id="q2",
        faithfulness_verdict="UNFAITHFUL",
        faithfulness_score=0.0,
        relevance_score=0.2,
        judge_model="mock-judge",
        judge_provider="mock",
        prompt_version="v1",
        evaluation_mode="mock",
        evaluation_status="completed",
    )

    raised = False
    try:
        aggregate_faithfulness_results([r_real, r_mock], allow_mixed_modes=False)
    except ValueError:
        raised = True
    assert raised, "Mixing mock and real results must raise ValueError by default."

    real_summary = aggregate_faithfulness_results([r_real])
    assert real_summary["mean_faithfulness_score"] == 1.0
    assert real_summary["contains_mock_results"] is False

    mock_summary = aggregate_faithfulness_results([r_mock])
    assert mock_summary["contains_mock_results"] is True
    assert mock_summary["mean_faithfulness_score"] == 0.0
    print("PASS: test_aggregation_separates_mock_and_real")


if __name__ == "__main__":
    print("=" * 70)
    print("Running Faithfulness Metrics Unit Tests")
    print("=" * 70)
    test_rubric_supported_partial_and_unfaithful()
    test_empty_answers_never_rewarded()
    test_missing_evidence_and_appropriate_abstention()
    test_invalid_judge_payloads_rejected()
    test_aggregation_separates_mock_and_real()
    print("=" * 70)
    print("ALL 5 FAITHFULNESS METRICS TESTS PASSED!")
    print("=" * 70)
