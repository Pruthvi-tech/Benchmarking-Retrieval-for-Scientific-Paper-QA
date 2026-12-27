"""Unit tests for human validation sampling, blind templates, and agreement metrics."""

import json
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.evaluation.faithfulness_metrics import FaithfulnessEvalResult
from app.core.evaluation.human_validation import (
    compute_cohens_kappa,
    compute_human_llm_agreement,
    export_human_annotation_template,
    load_human_annotations,
    select_stratified_validation_samples,
)


def _mock_rag_candidates():
    strategies = ["fixed", "section_aware", "semantic"]
    methods = ["bm25", "dense", "hybrid"]
    records = []
    idx = 0
    for s in strategies:
        for m in methods:
            for j in range(2):
                idx += 1
                records.append({
                    "result_id": f"res_{idx}",
                    "question_id": f"q_{idx:03d}",
                    "paper_id": f"paper_{j}",
                    "chunking_strategy": s,
                    "retrieval_method": m,
                    "question_type": "extractive",
                    "question_text": f"Question {idx}?",
                    "generated_answer": f"Generated answer {idx}.",
                    "retrieved_passages": [{"chunk_id": f"c_{idx}", "content": "Evidence text."}],
                    # Even if upstream record accidentally had LLM fields, blind export must strip them
                    "faithfulness_verdict": "FAITHFUL",
                    "brief_justification": "SECRET JUDGE TEXT",
                })
    return records


def test_reproducible_stratified_sampling_and_reference_guard():
    """Verify deterministic stratification and rejection of QASPER reference answers."""
    candidates = _mock_rag_candidates()
    s1 = select_stratified_validation_samples(candidates, sample_size=9, seed=123)
    s2 = select_stratified_validation_samples(candidates, sample_size=9, seed=123)

    assert len(s1) == 9
    assert [x["question_id"] for x in s1] == [x["question_id"] for x in s2]

    # All 9 (strategy, method) combinations should be represented once when sample_size=9
    combos = {(x["chunking_strategy"], x["retrieval_method"]) for x in s1}
    assert len(combos) == 9

    # Ensure QASPER reference answers cannot sneak into validation
    bad_candidates = [{"question_id": "q1", "generated_answer": "ref", "is_reference_answer": True}]
    raised = False
    try:
        select_stratified_validation_samples(bad_candidates, sample_size=1)
    except ValueError:
        raised = True
    assert raised, "Reference answers must be rejected."
    print("PASS: test_reproducible_stratified_sampling_and_reference_guard")


def test_blind_template_export_and_import():
    """Verify exported JSON/CSV templates never expose LLM verdicts and import handles blanks."""
    candidates = _mock_rag_candidates()
    blind = select_stratified_validation_samples(candidates, sample_size=4, seed=42)

    with tempfile.TemporaryDirectory() as tmpdir:
        j_path = Path(tmpdir) / "template.json"
        c_path = Path(tmpdir) / "template.csv"
        export_human_annotation_template(blind, json_output_path=j_path, csv_output_path=c_path, seed=42)

        raw_json = j_path.read_text(encoding="utf-8")
        raw_csv = c_path.read_text(encoding="utf-8")
        assert "SECRET JUDGE TEXT" not in raw_json
        assert "SECRET JUDGE TEXT" not in raw_csv

        # Simulate human completing 3 of 4 labels and leaving 1 blank
        loaded_json = json.loads(raw_json)
        loaded_json["samples"][0]["human_faithfulness_verdict"] = "FAITHFUL"
        loaded_json["samples"][1]["human_faithfulness_verdict"] = "PARTIALLY_FAITHFUL"
        loaded_json["samples"][2]["human_faithfulness_verdict"] = "0.0"  # numeric alias for UNFAITHFUL
        loaded_json["samples"][3]["human_faithfulness_verdict"] = ""     # missing annotation
        j_path.write_text(json.dumps(loaded_json), encoding="utf-8")

        parsed = load_human_annotations(j_path)
        assert parsed[0]["human_faithfulness_verdict"] == "FAITHFUL"
        assert parsed[1]["human_faithfulness_verdict"] == "PARTIALLY_FAITHFUL"
        assert parsed[2]["human_faithfulness_verdict"] == "UNFAITHFUL"
        assert parsed[3]["human_faithfulness_verdict"] is None
    print("PASS: test_blind_template_export_and_import")


def test_cohens_kappa_and_undefined_edges():
    """Verify manual Cohen's Kappa math and undefined-Kappa edge handling."""
    # Hand-calculated example:
    # 10 items:
    # Human: [F, F, F, F, P, P, P, U, U, U] -> marginals F=4, P=3, U=3
    # LLM:   [F, F, F, P, P, P, U, U, U, F] -> marginals F=4, P=3, U=3
    # Matches: F-F:3, P-P:2, U-U:2 => p_o = 7/10 = 0.70
    # p_e = (4*4 + 3*3 + 3*3) / 100 = (16 + 9 + 9) / 100 = 34/100 = 0.34
    # kappa = (0.70 - 0.34) / (1.0 - 0.34) = 0.36 / 0.66 = 0.545454... -> 0.5455
    human = ["FAITHFUL", "FAITHFUL", "FAITHFUL", "FAITHFUL", "PARTIALLY_FAITHFUL",
             "PARTIALLY_FAITHFUL", "PARTIALLY_FAITHFUL", "UNFAITHFUL", "UNFAITHFUL", "UNFAITHFUL"]
    llm = ["FAITHFUL", "FAITHFUL", "FAITHFUL", "PARTIALLY_FAITHFUL", "PARTIALLY_FAITHFUL",
           "PARTIALLY_FAITHFUL", "UNFAITHFUL", "UNFAITHFUL", "UNFAITHFUL", "FAITHFUL"]

    stats = compute_cohens_kappa(human, llm)
    assert stats["n"] == 10
    assert stats["observed_agreement"] == 0.7
    assert stats["expected_agreement"] == 0.34
    assert stats["cohens_kappa"] == 0.5455
    assert stats["percentage_agreement"] == 70.0
    assert stats["confusion_matrix"]["FAITHFUL"]["PARTIALLY_FAITHFUL"] == 1

    # Edge 1: Empty input -> None
    empty_stats = compute_cohens_kappa([], [])
    assert empty_stats["cohens_kappa"] is None
    assert empty_stats["kappa_status"] == "undefined_no_samples"

    # Edge 2: Zero variance (both predict 100% FAITHFUL -> p_e = 1.0) -> None
    zv_stats = compute_cohens_kappa(["FAITHFUL", "FAITHFUL"], ["FAITHFUL", "FAITHFUL"])
    assert zv_stats["cohens_kappa"] is None
    assert zv_stats["kappa_status"] == "undefined_zero_variance"
    assert zv_stats["percentage_agreement"] == 100.0
    print("PASS: test_cohens_kappa_and_undefined_edges")


def test_human_llm_agreement_missing_labels_and_mock_guard():
    """Verify missing label tracking, disagreement analysis, and mock-LLM exclusion guard."""
    human_anns = [
        {"sample_id": "s1", "question_id": "q1", "human_faithfulness_verdict": "FAITHFUL", "human_notes": "exact"},
        {"sample_id": "s2", "question_id": "q2", "human_faithfulness_verdict": "PARTIALLY_FAITHFUL", "human_notes": "one gap"},
        {"sample_id": "s3", "question_id": "q3", "human_faithfulness_verdict": None, "human_notes": ""},  # missing human
        {"sample_id": "s4", "question_id": "q4", "human_faithfulness_verdict": "UNFAITHFUL", "human_notes": "wrong"},
    ]
    llm_real = [
        FaithfulnessEvalResult(
            question_id="q1", faithfulness_verdict="FAITHFUL", faithfulness_score=1.0,
            relevance_score=1.0, brief_justification="ok", judge_model="g", judge_provider="gemini",
            prompt_version="v1", evaluation_mode="real", evaluation_status="completed",
        ),
        FaithfulnessEvalResult(
            question_id="q2", faithfulness_verdict="UNFAITHFUL", faithfulness_score=0.0,
            relevance_score=0.8, brief_justification="stricter", judge_model="g", judge_provider="gemini",
            prompt_version="v1", evaluation_mode="real", evaluation_status="completed",
        ),
        FaithfulnessEvalResult(
            question_id="q3", faithfulness_verdict="FAITHFUL", faithfulness_score=1.0,
            relevance_score=1.0, brief_justification="ok", judge_model="g", judge_provider="gemini",
            prompt_version="v1", evaluation_mode="real", evaluation_status="completed",
        ),
        FaithfulnessEvalResult(
            question_id="q4", faithfulness_verdict="ERROR", faithfulness_score=None,
            relevance_score=None, judge_model="g", judge_provider="gemini",
            prompt_version="v1", evaluation_mode="real", evaluation_status="failed", is_valid=False,
        ),
    ]

    report = compute_human_llm_agreement(human_anns, llm_real, require_real_llm=True)
    assert report["total_human_records"] == 4
    assert report["evaluated_samples"] == 2  # q1 and q2 only (q3 missing human, q4 failed LLM)
    assert report["missing_human_labels_count"] == 1
    assert report["missing_or_failed_llm_count"] == 1
    assert report["disagreement_analysis"]["total_disagreements"] == 1
    assert report["disagreement_analysis"]["llm_stricter_count"] == 1

    # Mock LLM must be rejected when require_real_llm=True
    llm_mock = [
        FaithfulnessEvalResult(
            question_id="q1", faithfulness_verdict="FAITHFUL", faithfulness_score=1.0,
            relevance_score=1.0, brief_justification="mock", judge_model="m", judge_provider="mock",
            prompt_version="v1", evaluation_mode="mock", evaluation_status="completed",
        )
    ]
    raised = False
    try:
        compute_human_llm_agreement(human_anns[:1], llm_mock, require_real_llm=True)
    except ValueError:
        raised = True
    assert raised, "Mock judge outputs must not be accepted as genuine human-LLM agreement."
    print("PASS: test_human_llm_agreement_missing_labels_and_mock_guard")


if __name__ == "__main__":
    print("=" * 70)
    print("Running Human Validation & Cohen's Kappa Unit Tests")
    print("=" * 70)
    test_reproducible_stratified_sampling_and_reference_guard()
    test_blind_template_export_and_import()
    test_cohens_kappa_and_undefined_edges()
    test_human_llm_agreement_missing_labels_and_mock_guard()
    print("=" * 70)
    print("ALL 4 HUMAN VALIDATION TESTS PASSED!")
    print("=" * 70)
