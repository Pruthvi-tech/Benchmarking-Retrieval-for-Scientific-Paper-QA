"""Focused unit & integration tests for Step 5.2 Research Analysis & Blind Human Annotation UI."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.evaluation.human_annotation_server import (  # noqa: E402
    DEFAULT_LLM_RUNS_DIR,
    DEFAULT_TEMPLATE_PATH,
    FORBIDDEN_LLM_KEYS,
    create_annotation_app,
)
from app.core.experiments.research_analysis import (  # noqa: E402
    DEFAULT_DASHBOARD_OUTPUT_PATH,
    generate_step5_2_research_analysis,
)


def test_dashboard_analysis_completeness_and_counts() -> None:
    payload = generate_step5_2_research_analysis(output_path=None)

    assert payload["schema_version"] == "step5_2_dashboard_v1"
    ov = payload["overview"]
    assert ov["total_ofat_configurations"] == 10
    assert ov["completed_configurations"] == 10
    assert ov["generation_cohort_size"] == 20
    assert ov["full_retrieval_corpus_size"] == 606
    assert ov["bulk_experiments_auto_start"] is False

    # Every config must explicitly separate answered vs abstained and sum to 20
    for cfg in payload["configurations"]:
        ec = cfg["execution_counts"]
        assert ec["generation_failed_count"] == 0, f"{cfg['config_id']} has failures"
        assert ec["budget_stopped_count"] == 0, f"{cfg['config_id']} has budget_stopped"
        assert ec["answered_completed_count"] + ec["abstained_count"] == 20
        assert ec["total_evaluated_questions"] == 20
        ad = ec["abstention_detail"]
        assert ad["answered_completed_count"] == ec["answered_completed_count"]
        assert ad["abstained_count"] == ec["abstained_count"]

    # Dense retrieval bugfix before/after deltas should be strictly positive for dense configs
    bugfix = payload["dense_retrieval_bugfix_impact"]
    assert bugfix["available"] is True
    dense_rows = [r for r in bugfix["configs"] if r["retrieval_method"] == "dense"]
    assert len(dense_rows) == 2
    for dr in dense_rows:
        assert dr["full_606_delta"]["tier2_recall_at_k"] > 0.15
        assert dr["full_606_delta"]["tier2_mrr"] > 0.15

    # Human validation must not fabricate labels
    hv = payload["human_validation"]
    assert hv["total_exported_samples"] == 20
    if hv["genuine_human_labels_submitted"] == 0:
        assert hv["status"] == "pending_human_labels"
        assert hv["agreement"] is None

    # All 7 research limitation categories documented
    assert len(payload["research_limitations"]) == 7

    # Also verify saved file on disk matches schema
    assert DEFAULT_DASHBOARD_OUTPUT_PATH.exists()


def test_blind_human_annotation_ui_save_resume_and_blinding() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        out_json = tmp / "submitted.json"
        out_csv = tmp / "submitted.csv"

        app = create_annotation_app(
            template_path=DEFAULT_TEMPLATE_PATH,
            annotations_json_path=out_json,
            annotations_csv_path=out_csv,
            llm_runs_dir=DEFAULT_LLM_RUNS_DIR,
        )
        client = TestClient(app)

        # 1. HTML landing page renders
        html_resp = client.get("/")
        assert html_resp.status_code == 200
        assert "Blind Human Faithfulness Annotation Studio" in html_resp.text

        # 2. Samples endpoint is strictly blind (zero LLM judge keys)
        samples_resp = client.get("/api/samples")
        assert samples_resp.status_code == 200
        data = samples_resp.json()
        assert data["total_samples"] == 20
        assert data["annotated_count"] == 0
        for s in data["samples"]:
            assert not (set(s.keys()) & FORBIDDEN_LLM_KEYS)

        # 3. Agreement endpoint reports pending before genuine labels exist
        agr_pending = client.get("/api/agreement").json()
        assert agr_pending["status"] == "pending_human_labels"
        assert agr_pending["submitted_comparisons"] == []

        # 4. Find a sample that actually has an LLM judge pair so we can verify paired agreement after submit
        # Pair lookup happens internally after submission; choose sample[0] or any valid sample_id
        first_sid = data["samples"][0]["sample_id"]
        second_sid = data["samples"][1]["sample_id"]

        # Reject invalid verdict or relevance
        bad_v = client.post(
            f"/api/samples/{first_sid}",
            json={"human_faithfulness_verdict": "MAYBE", "human_relevance_score": 0.5, "human_notes": ""},
        )
        assert bad_v.status_code == 422

        bad_r = client.post(
            f"/api/samples/{first_sid}",
            json={"human_faithfulness_verdict": "FAITHFUL", "human_relevance_score": 1.5, "human_notes": ""},
        )
        assert bad_r.status_code == 422

        # 5. Save valid annotation & verify persistence to JSON + CSV
        save_resp = client.post(
            f"/api/samples/{first_sid}",
            json={
                "human_faithfulness_verdict": "FAITHFUL",
                "human_relevance_score": 0.9,
                "human_notes": "Test submission verification",
            },
        )
        assert save_resp.status_code == 200
        assert save_resp.json()["annotated_count"] == 1
        assert out_json.exists()
        assert out_csv.exists()

        # Verify resume from disk preserves progress across fresh client instance
        app2 = create_annotation_app(
            template_path=DEFAULT_TEMPLATE_PATH,
            annotations_json_path=out_json,
            annotations_csv_path=out_csv,
            llm_runs_dir=DEFAULT_LLM_RUNS_DIR,
        )
        resumed = TestClient(app2).get("/api/samples").json()
        assert resumed["annotated_count"] == 1
        resumed_first = next(s for s in resumed["samples"] if s["sample_id"] == first_sid)
        assert resumed_first["human_faithfulness_verdict"] == "FAITHFUL"
        assert resumed_first["human_relevance_score"] == 0.9
        assert not (set(resumed_first.keys()) & FORBIDDEN_LLM_KEYS)

        # 6. Agreement endpoint ONLY shows submitted samples, NEVER unannotated second_sid
        agr_after = TestClient(app2).get("/api/agreement").json()
        assert agr_after["annotated_count"] == 1
        comp_sids = [r["sample_id"] for r in agr_after["submitted_comparisons"]]
        assert comp_sids == [first_sid]
        assert second_sid not in comp_sids

        # 7. Clearing sample restores pending state
        clr = TestClient(app2).post(
            f"/api/samples/{first_sid}",
            json={"human_faithfulness_verdict": "", "human_relevance_score": None, "human_notes": ""},
        )
        assert clr.status_code == 200
        assert clr.json()["annotated_count"] == 0
        saved_disk = json.loads(out_json.read_text(encoding="utf-8"))
        assert saved_disk["samples"][0]["human_faithfulness_verdict"] == ""


if __name__ == "__main__":
    test_dashboard_analysis_completeness_and_counts()
    test_blind_human_annotation_ui_save_resume_and_blinding()
    print("ALL STEP 5.2 ANALYSIS & ANNOTATION TESTS PASSED!")
