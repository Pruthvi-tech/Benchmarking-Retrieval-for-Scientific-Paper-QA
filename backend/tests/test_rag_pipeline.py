"""Integration tests for end-to-end RAGPipeline, persistence, resumability, and evaluation linkage."""

import json
from pathlib import Path
import sys
import tempfile
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.core.evaluation.llm_judge import BaseLLMJudgeAdapter, JudgeProviderError, MockJudgeAdapter
from app.core.generation.base import RAGOutputRecord
from app.core.generation.extractive import ExtractiveBaselineGenerator
from app.core.generation.llm_generator import LLMGenerationConfig, LLMGenerator
from app.core.generation.rag_pipeline import (
    RAGExperimentConfig,
    RAGPipeline,
    check_embedding_index_readiness,
)
from app.db.database import Base, SessionLocal
from app.db.models import (
    Chunk,
    ChunkEvidenceMapping,
    Experiment,
    ExperimentResult,
    GroundTruth,
    Paper,
    Question,
)


def _create_isolated_sqlite_session():
    """Creates a disposable in-memory SQLite session so tests never mutate production DB."""
    eng = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
    Base.metadata.create_all(bind=eng)
    Session = sessionmaker(bind=eng)
    db = Session()

    paper = Paper(paper_id="p_syn", title="Test Paper", abstract="Abstract", full_sections_json="[]")
    db.add(paper)

    q1 = Question(question_id="q_syn_1", paper_id="p_syn", question_text="What optimizer was used?", question_type="extractive")
    q2 = Question(question_id="q_syn_2", paper_id="p_syn", question_text="What GPU was used?", question_type="unanswerable")
    db.add_all([q1, q2])

    gt1 = GroundTruth(
        answer_id="a_syn_1", question_id="q_syn_1",
        reference_answer="AdamW optimizer", answer_type="extractive",
        gold_evidence_spans_json="[]", is_answerable=True,
    )
    gt2 = GroundTruth(
        answer_id="a_syn_2", question_id="q_syn_2",
        reference_answer="Unanswerable", answer_type="unanswerable",
        gold_evidence_spans_json="[]", is_answerable=False,
    )
    db.add_all([gt1, gt2])

    c1 = Chunk(
        chunk_id="p_syn_section_aware_0001", paper_id="p_syn",
        chunking_strategy="section_aware", chunk_size=512, chunk_overlap=50,
        chunk_index=0, section_title="Training",
        content="We trained the transformer using the AdamW optimizer with weight decay 0.01.",
        token_count=15,
    )
    c2 = Chunk(
        chunk_id="p_syn_section_aware_0002", paper_id="p_syn",
        chunking_strategy="section_aware", chunk_size=512, chunk_overlap=50,
        chunk_index=1, section_title="Results",
        content="Experiments achieve 81.2 F1 on the benchmark dev split.",
        token_count=11,
    )
    db.add_all([c1, c2])

    db.add(ChunkEvidenceMapping(
        mapping_id="m_syn_1", chunk_id=c1.chunk_id, answer_id=gt1.answer_id,
        overlap_ratio=1.0, is_gold_evidence=True, match_type="exact",
    ))
    db.commit()
    return db


def test_controlled_config_embedding_index_check():
    """Verify pipeline checks FAISS index availability when non-default embeddings are requested."""
    # Valid default config
    check_embedding_index_readiness("section_aware", "bm25", "all-MiniLM-L6-v2")
    check_embedding_index_readiness("fixed", "dense", "all-MiniLM-L6-v2")

    # Non-existent alternative embedding index -> raises descriptive FileNotFoundError
    raised = False
    try:
        check_embedding_index_readiness("section_aware", "dense", "allenai/scibert_scivocab_uncased")
    except FileNotFoundError as exc:
        raised = True
        assert "no pre-built FAISS index" in str(exc)
    assert raised
    print("PASS: test_controlled_config_embedding_index_check")


def test_real_retrieval_integration_with_offline_extractive():
    """Verify end-to-end pipeline runs against real SQLite chunks + BM25 without gold leakage."""
    prod_db = SessionLocal()
    try:
        # Pick 1 real answerable question from DB
        q = prod_db.query(Question).filter(Question.question_type == "extractive").first()
        assert q is not None

        pipeline = RAGPipeline(generator=ExtractiveBaselineGenerator())
        rec = pipeline.run_question(
            question_id=q.question_id,
            question_text=q.question_text,
            paper_id=q.paper_id,
            chunking_strategy="section_aware",
            retrieval_method="bm25",
            top_k=3,
            db=prod_db,
        )
        assert isinstance(rec, RAGOutputRecord)
        assert rec.paper_id == q.paper_id
        assert len(rec.retrieved_evidence_chunks) <= 3
        assert all(c["paper_id"] == q.paper_id for c in rec.retrieved_evidence_chunks)
        assert rec.generation_mode == "extractive_baseline"
        assert rec.retrieval_latency_seconds >= 0.0
        assert rec.total_latency_seconds >= rec.retrieval_latency_seconds
    finally:
        prod_db.close()
    print("PASS: test_real_retrieval_integration_with_offline_extractive")


def test_experiment_persistence_resumability_and_failed_distinction():
    """Verify idempotent experiment persistence, resume skipping, and failed-generation isolation."""
    # Reset global retrieval_manager caches before using isolated DB chunks
    from app.core.retrieval.manager import retrieval_manager
    orig_retrievers = dict(retrieval_manager._retrievers)
    orig_chunks = dict(retrieval_manager._loaded_chunks)
    retrieval_manager._retrievers.clear()
    retrieval_manager._loaded_chunks.clear()

    db = _create_isolated_sqlite_session()
    try:
        cfg = RAGExperimentConfig(
            experiment_name="Unit Test Extractive Run",
            experiment_id="exp_unit_syn_01",
            chunking_strategy="section_aware",
            retrieval_method="bm25",
            top_k=2,
        )
        pipeline = RAGPipeline(generator=ExtractiveBaselineGenerator())

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "exp_out.json"
            # Run 1: executes q_syn_1 first
            res1 = pipeline.run_and_persist_experiment(
                db=db, config=cfg, question_ids=["q_syn_1"], output_artifact_path=out_path
            )
            assert res1["summary"]["execution_counts"]["newly_executed"] == 1
            assert res1["summary"]["execution_counts"]["resumed_skipped"] == 0
            assert db.query(ExperimentResult).filter_by(experiment_id="exp_unit_syn_01").count() == 1

            # Run 2: resume with both q_syn_1 and q_syn_2 -> skips q_syn_1, executes q_syn_2
            res2 = pipeline.run_and_persist_experiment(
                db=db, config=cfg, question_ids=["q_syn_1", "q_syn_2"], output_artifact_path=out_path
            )
            assert res2["summary"]["execution_counts"]["resumed_skipped"] == 1
            assert res2["summary"]["execution_counts"]["newly_executed"] == 1
            assert db.query(ExperimentResult).filter_by(experiment_id="exp_unit_syn_01").count() == 2

            # Verify answer evaluation summary populated
            assert res2["summary"]["answer_evaluation"]["total_questions"] == 2
            assert res2["summary"]["faithfulness_evaluation"]["evaluated"] is False

        # Test failed LLM generation stays distinct from unanswerable
        class FailOnceAdapter(BaseLLMJudgeAdapter):
            def __init__(self): self.calls = 0
            @property
            def provider_name(self): return "mock_fail"
            @property
            def evaluation_mode(self): return "mock"
            def invoke_raw(self, s, u, c):
                self.calls += 1
                if self.calls == 1:
                    raise JudgeProviderError("Simulated outage", retryable=False)
                return json.dumps({"answer": "AdamW", "evidence_ids": ["E1"], "is_unanswerable": False})

        fail_adapter = FailOnceAdapter()
        fail_pipe = RAGPipeline(
            generator=LLMGenerator(
                config=LLMGenerationConfig(provider="mock", model="m", min_request_interval_seconds=0.0),
                adapter=fail_adapter,
                sleep_fn=lambda _: None,
            )
        )
        cfg_fail = RAGExperimentConfig(
            experiment_name="Fail Retry Test",
            experiment_id="exp_unit_fail_01",
            chunking_strategy="section_aware",
            retrieval_method="bm25",
            top_k=2,
        )
        res_f1 = fail_pipe.run_and_persist_experiment(db=db, config=cfg_fail, question_ids=["q_syn_1"])
        assert res_f1["summary"]["execution_counts"]["generation_failed_count"] == 1
        assert res_f1["summary"]["answer_evaluation"]["total_questions"] == 0  # Failed generation excluded from EM/F1!
        row_f = db.query(ExperimentResult).filter_by(experiment_id="exp_unit_fail_01", question_id="q_syn_1").first()
        assert row_f.generated_answer is None
        assert (row_f.faithfulness_rationale or "").startswith("GENERATION_FAILED:")

        # Retry recovers the failed row
        res_f2 = fail_pipe.run_and_persist_experiment(db=db, config=cfg_fail, question_ids=["q_syn_1"], retry_failed=True)
        assert res_f2["summary"]["execution_counts"]["generation_failed_count"] == 0
        assert res_f2["summary"]["answer_evaluation"]["total_questions"] == 1
        assert res_f2["summary"]["answer_evaluation"]["overall"]["mean_f1"] > 0.0
    finally:
        db.close()
        retrieval_manager._retrievers = orig_retrievers
        retrieval_manager._loaded_chunks = orig_chunks
    print("PASS: test_experiment_persistence_resumability_and_failed_distinction")


def test_abstention_canonicalized_at_evaluation_boundary():
    """Verify explicit abstentions use canonical 'Unanswerable' at evaluation boundary while preserving raw text."""
    pipeline = RAGPipeline(generator=ExtractiveBaselineGenerator())
    refs = [{"reference_answer": "Unanswerable", "is_answerable": False, "answer_type": "unanswerable"}]

    abstain_rec = RAGOutputRecord(
        question_id="q_abs",
        question_text="What GPU?",
        paper_id="p_syn",
        chunking_strategy="section_aware",
        retrieval_method="hybrid",
        top_k=5,
        generation_mode="llm_rag",
        generator_model="gemini-3.5-flash-lite",
        generated_answer="Cannot be answered from the provided evidence.",
        is_abstention=True,
        execution_status="abstained",
    )
    eval_out = pipeline.evaluate_record(abstain_rec, gold_chunk_sets={}, annotator_refs=refs)
    assert abstain_rec.generated_answer == "Cannot be answered from the provided evidence."
    assert eval_out["answer_metrics"]["abstention_canonicalized"] is True
    assert eval_out["answer_metrics"]["evaluated_prediction"] == "Unanswerable"
    assert eval_out["answer_metrics"]["exact_match"] == 1.0
    assert eval_out["answer_metrics"]["f1"] == 1.0

    # Verify failed generation is NEVER scored as unanswerable
    failed_rec = RAGOutputRecord(
        question_id="q_fail",
        question_text="What GPU?",
        paper_id="p_syn",
        chunking_strategy="section_aware",
        retrieval_method="hybrid",
        top_k=5,
        generation_mode="llm_rag",
        generator_model="gemini-3.5-flash-lite",
        generated_answer="",
        is_abstention=False,
        execution_status="generation_failed",
        error_message="API timeout",
    )
    eval_fail = pipeline.evaluate_record(failed_rec, gold_chunk_sets={}, annotator_refs=refs)
    assert eval_fail["answer_metrics"]["evaluated"] is False
    assert eval_fail["answer_metrics"]["skip_reason"] == "generation_failed"
    print("PASS: test_abstention_canonicalized_at_evaluation_boundary")


if __name__ == "__main__":
    print("=" * 70)
    print("Running End-to-End RAG Pipeline Integration Tests")
    print("=" * 70)
    test_controlled_config_embedding_index_check()
    test_real_retrieval_integration_with_offline_extractive()
    test_experiment_persistence_resumability_and_failed_distinction()
    test_abstention_canonicalized_at_evaluation_boundary()
    print("=" * 70)
    print("ALL 4 RAG PIPELINE TESTS PASSED!")
    print("=" * 70)
