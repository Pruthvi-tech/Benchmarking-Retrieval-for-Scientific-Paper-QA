"""FastAPI Step 6.1 Integration Tests (offline & mocked Gemini, zero live API usage)."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.api.endpoints import human_validation as hv_endpoint  # noqa: E402
from app.config import settings  # noqa: E402
from app.core.evaluation.human_annotation_server import FORBIDDEN_LLM_KEYS  # noqa: E402
from app.core.evaluation.llm_judge import (  # noqa: E402
    BaseLLMJudgeAdapter,
    JudgeConfig,
    JudgeProviderError,
)
from app.main import create_app  # noqa: E402
from app.services.rag_service import rag_service  # noqa: E402
from app.services.safeguards import GlobalGeminiRateLimiter, global_gemini_rate_limiter  # noqa: E402


class _FakeGeminiAdapter(BaseLLMJudgeAdapter):
    def __init__(self, fail_429: bool = False):
        self.calls = 0
        self.fail_429 = fail_429
        self.last_usage_metadata = {
            "prompt_tokens": 120,
            "candidates_tokens": 25,
            "total_tokens": 145,
        }

    @property
    def provider_name(self) -> str:
        return "gemini"

    @property
    def evaluation_mode(self) -> str:
        return "real"

    def is_configured(self) -> bool:
        return True

    def invoke_raw(self, system_prompt: str, user_prompt: str, config: JudgeConfig) -> str:
        self.calls += 1
        if self.fail_429:
            raise JudgeProviderError("Gemini API rate limit (HTTP 429) RESOURCE_EXHAUSTED.", retryable=True)
        return json.dumps({
            "answer": "They use a neural CRF model [E1].",
            "evidence_ids": ["E1"],
            "is_unanswerable": False,
        })


def test_health_config_and_zero_gemini_on_startup() -> None:
    global_gemini_rate_limiter.reset_for_tests()
    app = create_app()

    with TestClient(app) as client:
        assert global_gemini_rate_limiter.total_requests_started == 0

        root_resp = client.get("/")
        assert root_resp.status_code == 200
        assert root_resp.json()["bulk_experiments_auto_start"] is False

        health_resp = client.get("/api/v1/health")
        assert health_resp.status_code == 200
        health = health_resp.json()
        assert health["status"] == "ok"
        assert health["database_available"] is True
        assert health["database_counts"]["papers"] == 175
        assert health["database_counts"]["questions"] == 606
        assert health["database_counts"]["experiments"] >= 12
        assert health["gemini_rate_limit_min_interval_seconds"] == 6.05
        assert health["bulk_experiments_auto_start"] is False

        cfg_resp = client.get("/api/v1/config")
        assert cfg_resp.status_code == 200
        cfg_text = cfg_resp.text
        if settings.GEMINI_API_KEY and len(settings.GEMINI_API_KEY.strip()) >= 6:
            assert settings.GEMINI_API_KEY.strip() not in cfg_text
            assert settings.GEMINI_API_KEY.strip() not in health_resp.text

        assert global_gemini_rate_limiter.total_requests_started == 0


def test_corpus_endpoints_pagination_search_and_questions() -> None:
    app = create_app()
    with TestClient(app) as client:
        stats = client.get("/api/v1/corpus/stats").json()
        assert stats["total_papers"] == 175
        assert stats["total_questions"] == 606
        assert stats["total_experiments"] >= 12

        page1 = client.get("/api/v1/corpus/papers?page=1&page_size=5").json()
        assert page1["total"] == 175
        assert len(page1["items"]) == 5
        first_pid = page1["items"][0]["paper_id"]

        detail = client.get(f"/api/v1/corpus/papers/{first_pid}").json()
        assert detail["paper_id"] == first_pid
        assert isinstance(detail["full_sections"], list)
        assert detail["chunk_counts_by_strategy"]["section_aware"] > 0

        qs = client.get(f"/api/v1/corpus/papers/{first_pid}/questions").json()
        assert qs["paper_id"] == first_pid
        assert qs["total_questions"] == len(qs["questions"])
        assert qs["total_questions"] > 0

        # Search endpoint
        search_res = client.get(f"/api/v1/corpus/papers?search={first_pid}").json()
        assert search_res["total"] >= 1
        assert any(p["paper_id"] == first_pid for p in search_res["items"])

        missing = client.get("/api/v1/corpus/papers/nonexistent_paper_999")
        assert missing.status_code == 404


def test_retrieval_and_offline_extractive_qa_and_validation() -> None:
    global_gemini_rate_limiter.reset_for_tests()
    app = create_app()
    with TestClient(app) as client:
        papers = client.get("/api/v1/corpus/papers?page=1&page_size=1").json()["items"]
        pid = papers[0]["paper_id"]
        qs = client.get(f"/api/v1/corpus/papers/{pid}/questions").json()["questions"]
        q0 = qs[0]

        # 1. Retrieval-only without Gemini
        ret_resp = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": q0["question_text"],
                "paper_id": pid,
                "chunking_strategy": "section_aware",
                "retrieval_method": "bm25",
                "embedding_model": "all-MiniLM-L6-v2",
                "top_k": 3,
                "question_id": q0["question_id"],
            },
        )
        assert ret_resp.status_code == 200
        ret_data = ret_resp.json()
        assert 1 <= ret_data["candidates_count"] <= 3
        assert ret_data["retrieval_metrics"] is not None
        assert global_gemini_rate_limiter.total_requests_started == 0

        # 2. Offline extractive QA on benchmark question
        qa_bench = client.post(
            "/api/v1/qa/ask",
            json={
                "question_text": q0["question_text"],
                "paper_id": pid,
                "question_id": q0["question_id"],
                "chunking_strategy": "section_aware",
                "retrieval_method": "bm25",
                "embedding_model": "all-MiniLM-L6-v2",
                "top_k": 3,
                "generation_mode": "extractive",
            },
        )
        assert qa_bench.status_code == 200
        qb = qa_bench.json()
        assert qb["generation_mode"] == "extractive_baseline"
        assert qb["is_benchmark_question"] is True
        assert qb["has_ground_truth"] is True
        assert qb["answer_evaluation"] is not None
        assert qb["faithfulness_evaluated"] is False

        # 3. Offline extractive QA on arbitrary custom user question (no ground truth)
        qa_custom = client.post(
            "/api/v1/qa/ask",
            json={
                "question_text": "What datasets are evaluated in this study?",
                "paper_id": pid,
                "chunking_strategy": "section_aware",
                "retrieval_method": "bm25",
                "embedding_model": "all-MiniLM-L6-v2",
                "top_k": 3,
                "generation_mode": "extractive",
            },
        )
        assert qa_custom.status_code == 200
        qc = qa_custom.json()
        assert qc["is_benchmark_question"] is False
        assert qc["has_ground_truth"] is False
        assert qc["answer_evaluation"] is None
        assert qc["faithfulness_evaluated"] is False
        assert global_gemini_rate_limiter.total_requests_started == 0

        # 4. Invalid config rejection (no silent fallback!)
        bad_emb = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": "test",
                "paper_id": pid,
                "chunking_strategy": "section_aware",
                "retrieval_method": "bm25",
                "embedding_model": "unsupported-model-xyz",
                "top_k": 5,
            },
        )
        assert bad_emb.status_code == 400

        bad_combo = client.post(
            "/api/v1/qa/ask",
            json={
                "question_text": "test?",
                "paper_id": pid,
                "chunking_strategy": "fixed",
                "retrieval_method": "dense",
                "embedding_model": "BAAI/bge-small-en-v1.5",
                "top_k": 5,
                "generation_mode": "extractive",
            },
        )
        assert bad_combo.status_code == 400
        assert "BAAI/bge-small-en-v1.5" in bad_combo.json()["detail"]

        bad_chunker = client.post(
            "/api/v1/retrieval/search",
            json={
                "query": "test",
                "paper_id": pid,
                "chunking_strategy": "sliding_window_unknown",
                "retrieval_method": "bm25",
                "embedding_model": "all-MiniLM-L6-v2",
                "top_k": 5,
            },
        )
        assert bad_chunker.status_code == 400


def test_mocked_gemini_qa_rate_limiter_quota_error_and_explicit_judge() -> None:
    app = create_app()
    fake = _FakeGeminiAdapter(fail_429=False)
    orig_factory = rag_service._gemini_adapter_factory

    # Synthetic clock to verify >= 6.05s rate limiter without sleeping in real time
    clock = [100.0]
    sleeps = []

    def _mono():
        return clock[0]

    def _sleep(sec: float):
        sleeps.append(round(sec, 4))
        clock[0] += sec

    limiter = GlobalGeminiRateLimiter(min_interval_seconds=6.05, monotonic_fn=_mono, sleep_fn=_sleep)
    limiter.wait_for_slot()
    clock[0] += 1.0  # Only 1.0s elapsed -> should wait 5.05s
    waited = limiter.wait_for_slot()
    assert abs(waited - 5.05) < 1e-6
    assert sleeps == [5.05]

    try:
        global_gemini_rate_limiter.reset_for_tests()
        rag_service._gemini_adapter_factory = lambda: fake

        with TestClient(app) as client:
            pid = client.get("/api/v1/corpus/papers?page=1&page_size=1").json()["items"][0]["paper_id"]
            resp = client.post(
                "/api/v1/qa/ask",
                json={
                    "question_text": "What model is proposed?",
                    "paper_id": pid,
                    "chunking_strategy": "section_aware",
                    "retrieval_method": "bm25",
                    "embedding_model": "all-MiniLM-L6-v2",
                    "top_k": 2,
                    "generation_mode": "gemini",
                },
            )
            assert resp.status_code == 200
            body = resp.json()
            # Strictly 1 Gemini API call, zero automatic judge calls
            assert fake.calls == 1
            assert body["faithfulness_evaluated"] is False
            assert body["token_usage"]["total_tokens"] == 145

            # Test graceful 429 quota handling
            fake_429 = _FakeGeminiAdapter(fail_429=True)
            rag_service._gemini_adapter_factory = lambda: fake_429
            global_gemini_rate_limiter.reset_for_tests()
            resp_429 = client.post(
                "/api/v1/qa/ask",
                json={
                    "question_text": "Quota check?",
                    "paper_id": pid,
                    "chunking_strategy": "section_aware",
                    "retrieval_method": "bm25",
                    "embedding_model": "all-MiniLM-L6-v2",
                    "top_k": 2,
                    "generation_mode": "gemini",
                },
            )
            assert resp_429.status_code == 429

            # Explicit faithfulness endpoint with mock judge
            eval_resp = client.post(
                "/api/v1/faithfulness/evaluate",
                json={
                    "question_text": "What model is proposed?",
                    "generated_answer": body["generated_answer"],
                    "retrieved_passages": [
                        {
                            "chunk_id": body["retrieved_chunks"][0]["chunk_id"],
                            "content": body["retrieved_chunks"][0]["content"],
                        }
                    ],
                    "judge_provider": "mock",
                },
            )
            assert eval_resp.status_code == 200
            assert eval_resp.json()["evaluation_mode"] == "mock"
            assert eval_resp.json()["is_valid"] is True
    finally:
        rag_service._gemini_adapter_factory = orig_factory
        global_gemini_rate_limiter.reset_for_tests()


def test_experiments_dashboard_answer_eval_and_blind_human_validation() -> None:
    app = create_app()

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        orig_json = hv_endpoint.ANNOTATIONS_JSON_PATH
        orig_csv = hv_endpoint.ANNOTATIONS_CSV_PATH
        hv_endpoint.ANNOTATIONS_JSON_PATH = tmp / "hv_submitted.json"
        hv_endpoint.ANNOTATIONS_CSV_PATH = tmp / "hv_submitted.csv"

        try:
            with TestClient(app) as client:
                # Experiments & Dashboard
                exps = client.get("/api/v1/experiments").json()
                assert exps["total_experiments"] >= 12
                first_eid = exps["experiments"][0]["experiment_id"]

                detail = client.get(f"/api/v1/experiments/{first_eid}").json()
                assert detail["experiment_id"] == first_eid
                assert detail["stored_result_count"] == 20

                res_page = client.get(f"/api/v1/experiments/{first_eid}/results?page=1&page_size=5").json()
                assert res_page["total"] == 20
                assert len(res_page["items"]) == 5

                dash = client.get("/api/v1/experiments/analysis/dashboard").json()
                assert dash["schema_version"] == "step5_2_dashboard_v1"
                assert dash["overview"]["completed_configurations"] == 10

                comp = client.get("/api/v1/experiments/analysis/comparisons").json()
                assert "groups_comparison" in comp
                assert len(comp["research_limitations"]) == 7

                ret_b = client.get("/api/v1/retrieval/benchmarks").json()
                assert ret_b["frozen_step4_1_matrix"]["total_benchmark_questions"] == 606

                ret_c = client.get("/api/v1/retrieval/comparisons").json()
                assert ret_c["dense_retrieval_bugfix_impact"]["available"] is True

                ans_b = client.get("/api/v1/evaluation/answers/benchmarks").json()
                assert len(ans_b["ofat_answer_evaluation_by_config"]) == 10

                # Distinguish custom ungrounded vs benchmark answer evaluation
                no_gt = client.post(
                    "/api/v1/evaluation/answers/score",
                    json={"predicted_answer": "Some user answer"},
                ).json()
                assert no_gt["has_ground_truth"] is False
                assert no_gt["evaluation_source"] == "no_ground_truth"

                saved_f = client.get("/api/v1/faithfulness/saved").json()
                assert saved_f["total_experiments_with_faithfulness"] == 10

                # Blind Human Validation
                hv_samples = client.get("/api/v1/human-validation/samples").json()
                assert hv_samples["total_samples"] == 20
                assert hv_samples["annotated_count"] == 0
                for s in hv_samples["samples"]:
                    assert not (set(s.keys()) & FORBIDDEN_LLM_KEYS)

                agr0 = client.get("/api/v1/human-validation/agreement").json()
                assert agr0["status"] == "pending_human_labels"

                sid0 = hv_samples["samples"][0]["sample_id"]
                sub = client.post(
                    f"/api/v1/human-validation/samples/{sid0}",
                    json={
                        "human_faithfulness_verdict": "FAITHFUL",
                        "human_relevance_score": 1.0,
                        "human_notes": "Verified blind API save",
                    },
                )
                assert sub.status_code == 200
                assert sub.json()["annotated_count"] == 1
                assert hv_endpoint.ANNOTATIONS_JSON_PATH.exists()
        finally:
            hv_endpoint.ANNOTATIONS_JSON_PATH = orig_json
            hv_endpoint.ANNOTATIONS_CSV_PATH = orig_csv


if __name__ == "__main__":
    test_health_config_and_zero_gemini_on_startup()
    test_corpus_endpoints_pagination_search_and_questions()
    test_retrieval_and_offline_extractive_qa_and_validation()
    test_mocked_gemini_qa_rate_limiter_quota_error_and_explicit_judge()
    test_experiments_dashboard_answer_eval_and_blind_human_validation()
    print("ALL STEP 6.1 FASTAPI INTEGRATION TESTS PASSED!")
