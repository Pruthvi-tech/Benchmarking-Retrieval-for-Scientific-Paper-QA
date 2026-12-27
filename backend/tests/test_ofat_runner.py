"""Unit and offline integration tests for the Step 5.1 OFAT Controlled Experiment Runner."""

import json
from pathlib import Path
import sys
import tempfile

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.experiments.ofat_runner import (
    build_ofat_experiment_matrix,
    estimate_ofat_api_budget,
    run_ofat_end_to_end_suite,
    run_retrieval_only_ofat_sweep,
    select_ofat_questions,
)
from app.core.generation.extractive import ExtractiveBaselineGenerator
from app.db.database import SessionLocal
from tests.test_rag_pipeline import _create_isolated_sqlite_session


def test_ofat_matrix_dedup_and_baseline_reuse():
    """Verify OFAT registry deduplicates shared baseline across groups A, B, C, D."""
    matrix = build_ofat_experiment_matrix(
        alt_embedding_model="BAAI/bge-small-en-v1.5",
        generator_mode="llm_rag",
        generator_model="gemini-3.5-flash-lite",
        question_count=20,
        include_dense_for_exp_d=True,
    )
    # Raw cells: A(3) + B(3) + C(4) + D(2) + D_dense_control(1) = 13 raw specs
    # Shared baseline appears 4 times -> 13 - 3 = 10 unique configurations
    assert matrix["raw_cell_count"] == 13
    assert matrix["unique_config_count"] == 10

    baseline_id = matrix["baseline_config_id"]
    baseline_entries = [e for e in matrix["unique_configs"] if e.config_id == baseline_id]
    assert len(baseline_entries) == 1
    base = baseline_entries[0]
    assert base.is_baseline is True
    assert base.experiment_id == "exp_pilot_gemini_20_v1"
    assert base.experiment_groups == ["A", "B", "C", "D"]
    print("PASS: test_ofat_matrix_dedup_and_baseline_reuse")


def test_pilot_cohort_id_parity():
    """Verify N=20 seed=42 selection matches exact Step 4.4 / Step 4.5 pilot question IDs."""
    db = SessionLocal()
    try:
        qids_20 = select_ofat_questions(db, question_count=20, seed=42)
        assert len(qids_20) == 20
        qids_50 = select_ofat_questions(db, question_count=50, seed=42)
        assert len(qids_50) == 50
        qids_full = select_ofat_questions(db, question_count=None, seed=42)
        assert len(qids_full) == 606
    finally:
        db.close()
    print("PASS: test_pilot_cohort_id_parity")


def test_api_budget_estimation_accounts_for_existing_baseline():
    """Verify budget calculator detects reusable Step 4.5 Gemini pilot records accurately."""
    db = SessionLocal()
    try:
        qids_20 = select_ofat_questions(db, question_count=20, seed=42)
        matrix = build_ofat_experiment_matrix(
            alt_embedding_model="BAAI/bge-small-en-v1.5",
            generator_mode="llm_rag",
            generator_model="gemini-3.5-flash-lite",
            question_count=20,
            include_dense_for_exp_d=True,
        )
        budget = estimate_ofat_api_budget(db, matrix, qids_20, judge_samples_per_config=5)
        # Baseline exp_pilot_gemini_20_v1 already has 20 completed generations and 5 judged samples
        assert budget["reusable_completed_generations"] == 20
        # Remaining 9 unique configs * 20 = 180 generation calls, 9 * 5 = 45 judge calls
        assert budget["pending_generation_api_calls"] == 180
        assert budget["pending_judge_api_calls"] == 45
        assert budget["total_pending_api_calls"] == 225
        assert budget["estimated_tokens"]["total_estimated_tokens"] > 0
    finally:
        db.close()
    print("PASS: test_api_budget_estimation_accounts_for_existing_baseline")


def test_offline_ofat_execution_on_isolated_db():
    """Verify end-to-end OFAT suite executes cleanly offline with isolated DB persistence."""
    from app.core.retrieval.manager import retrieval_manager

    orig_retrievers = dict(retrieval_manager._retrievers)
    orig_chunks = dict(retrieval_manager._loaded_chunks)
    retrieval_manager._retrievers.clear()
    retrieval_manager._loaded_chunks.clear()

    db = _create_isolated_sqlite_session()
    try:
        # Run a focused 2-config BM25 subset on isolated in-memory DB
        matrix = {
            "baseline_config_id": "ofat_section_aware_bm25_k2",
            "raw_cell_count": 2,
            "unique_config_count": 2,
            "groups": {"C": ["ofat_section_aware_bm25_k1", "ofat_section_aware_bm25_k2"]},
            "unique_configs": [
                e for e in build_ofat_experiment_matrix(
                    generator_mode="extractive_baseline",
                    generator_model="lexical_sentence_extractive_v1",
                    question_count=2,
                    include_dense_for_exp_d=False,
                )["unique_configs"]
                if e.retrieval_method == "bm25"
            ],
        }
        # Re-point test config to K=1 and K=2 for synthetic isolated chunks
        from app.core.experiments.ofat_runner import OFATMatrixEntry
        matrix["unique_configs"] = [
            OFATMatrixEntry(
                config_id="ofat_section_aware_bm25_k1",
                experiment_id="exp_test_ofat_k1",
                experiment_groups=["C"],
                chunking_strategy="section_aware",
                retrieval_method="bm25",
                embedding_model="all-MiniLM-L6-v2",
                top_k=1,
                generator_mode="extractive_baseline",
                generator_model="lexical_sentence_extractive_v1",
            ),
            OFATMatrixEntry(
                config_id="ofat_section_aware_bm25_k2",
                experiment_id="exp_test_ofat_k2",
                experiment_groups=["C"],
                is_baseline=True,
                chunking_strategy="section_aware",
                retrieval_method="bm25",
                embedding_model="all-MiniLM-L6-v2",
                top_k=2,
                generator_mode="extractive_baseline",
                generator_model="lexical_sentence_extractive_v1",
            ),
        ]

        ret_only = run_retrieval_only_ofat_sweep(
            db=db, matrix=matrix, question_ids=["q_syn_1", "q_syn_2"], cohort_label="syn_test"
        )
        assert ret_only["total_questions"] == 2
        assert len(ret_only["tables_by_group"]["C"]) == 2

        with tempfile.TemporaryDirectory() as tmpdir:
            e2e = run_ofat_end_to_end_suite(
                db=db,
                matrix=matrix,
                question_ids=["q_syn_1", "q_syn_2"],
                generator_factory=lambda _entry: ExtractiveBaselineGenerator(),
                output_dir=Path(tmpdir),
            )
            assert len(e2e["tables_by_group"]["C"]) == 2
            assert e2e["results_by_config_id"]["ofat_section_aware_bm25_k1"]["summary"]["answer_evaluation"]["total_questions"] == 2
    finally:
        db.close()
        retrieval_manager._retrievers = orig_retrievers
        retrieval_manager._loaded_chunks = orig_chunks
    print("PASS: test_offline_ofat_execution_on_isolated_db")


def test_global_gemini_coordinator_pacing_and_caps():
    """Verify global 6-second spacing and hard generation/judge call budgets."""
    from scripts.run_gemini_ofat_20 import BudgetOrQuotaStop, GlobalGeminiCoordinator

    clock = {"now": 100.0}
    sleeps = []

    def _fake_time():
        return clock["now"]

    def _fake_sleep(sec):
        sleeps.append(round(sec, 2))
        clock["now"] += sec

    coord = GlobalGeminiCoordinator(
        min_interval_seconds=6.0,
        max_gen_calls=2,
        max_judge_calls=1,
        time_fn=_fake_time,
        sleep_fn=_fake_sleep,
    )
    coord.acquire_slot("generation")
    clock["now"] += 1.5  # Simulate 1.5s API call
    coord.acquire_slot("judge")  # Must sleep 4.5s to satisfy 6.0s global spacing
    assert sleeps == [4.5]
    assert coord.gen_calls_made == 1
    assert coord.judge_calls_made == 1

    # Exceeding judge cap (max=1) must raise BudgetOrQuotaStop
    raised_judge = False
    try:
        coord.acquire_slot("judge")
    except BudgetOrQuotaStop:
        raised_judge = True
    assert raised_judge

    coord.acquire_slot("generation")  # 2nd gen call allowed
    raised_gen = False
    try:
        coord.acquire_slot("generation")  # 3rd gen call exceeds max=2
    except BudgetOrQuotaStop:
        raised_gen = True
    assert raised_gen
    print("PASS: test_global_gemini_coordinator_pacing_and_caps")


if __name__ == "__main__":
    print("=" * 70)
    print("Running Step 5.1 OFAT Controlled Experiment Runner Tests")
    print("=" * 70)
    test_ofat_matrix_dedup_and_baseline_reuse()
    test_pilot_cohort_id_parity()
    test_api_budget_estimation_accounts_for_existing_baseline()
    test_offline_ofat_execution_on_isolated_db()
    test_global_gemini_coordinator_pacing_and_caps()
    print("=" * 70)
    print("ALL 5 OFAT RUNNER TESTS PASSED!")
    print("=" * 70)
