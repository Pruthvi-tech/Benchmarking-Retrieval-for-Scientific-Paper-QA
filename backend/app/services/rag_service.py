"""Service orchestrating live single-question RAG, retrieval-only search, answer scoring, and explicit faithfulness judging."""
from __future__ import annotations

import json
import time
from typing import Any, Callable, Dict, List, Optional, Set, Tuple
from fastapi import HTTPException
from sqlalchemy.orm import Session

from app.config import settings
from app.core.evaluation.answer_metrics import (
    evaluate_answer_multi_annotator,
    is_unanswerable_prediction,
)
from app.core.evaluation.faithfulness_metrics import (
    EvidencePassage,
    FaithfulnessEvalRequest,
    FaithfulnessEvalResult,
)
from app.core.evaluation.llm_judge import (
    BaseLLMJudgeAdapter,
    GeminiJudgeAdapter,
    JudgeConfig,
    JudgeProviderError,
    LLMJudgeEvaluator,
    MockJudgeAdapter,
)
from app.core.evaluation.retrieval_metrics import compute_single_question_metrics
from app.core.generation.context_builder import ContextBuilder
from app.core.generation.extractive import ExtractiveBaselineGenerator
from app.core.generation.llm_generator import LLMGenerationConfig, LLMGenerator
from app.core.generation.rag_pipeline import RAGPipeline, resolve_embedding_index_dir
from app.core.retrieval.manager import retrieval_manager
from app.db.models import ChunkEvidenceMapping, GroundTruth, Paper, Question
from app.schemas.api_schemas import (
    CitationItem,
    EvaluateAnswerRequest,
    EvaluateAnswerResponse,
    FaithfulnessEvaluateRequest,
    RAGQuestionRequest,
    RAGQuestionResponse,
    RetrieveEvidenceRequest,
    RetrieveEvidenceResponse,
    RetrievedEvidenceChunkItem,
)
from app.services.safeguards import (
    DEFAULT_GEMINI_MODEL,
    PacedLLMAdapter,
    global_gemini_rate_limiter,
    redact_sensitive_text,
    validate_generation_mode,
    validate_retrieval_configuration,
)


def _load_question_gold_evidence_and_refs(
    db: Session,
    question_id: str,
    chunking_strategy: str,
) -> Tuple[Optional[Question], Dict[str, Set[str]], List[Dict[str, Any]]]:
    """Loads Question, strict/broad/partial gold chunk sets, and multi-annotator reference answers."""
    q_obj = db.query(Question).filter_by(question_id=question_id).first()
    if q_obj is None:
        return None, {"strict": set(), "broad": set(), "partial": set()}, []

    gt_rows = db.query(GroundTruth).filter_by(question_id=question_id).all()
    annotator_refs: List[Dict[str, Any]] = []
    answer_ids: List[str] = []
    for gt in gt_rows:
        answer_ids.append(gt.answer_id)
        annotator_refs.append({
            "answer_id": gt.answer_id,
            "reference_answer": gt.reference_answer,
            "is_answerable": bool(gt.is_answerable),
            "answer_type": gt.answer_type or "extractive",
        })

    strict: Set[str] = set()
    broad: Set[str] = set()
    partial: Set[str] = set()

    if answer_ids:
        mappings = (
            db.query(ChunkEvidenceMapping)
            .filter(ChunkEvidenceMapping.answer_id.in_(answer_ids))
            .all()
        )
        for m in mappings:
            if not m.chunk or m.chunk.chunking_strategy != chunking_strategy:
                continue
            m_type = m.match_type or "none"
            if m.is_gold_evidence:
                broad.add(m.chunk_id)
                if m_type == "exact":
                    strict.add(m.chunk_id)
            if m_type == "partial_overlap":
                partial.add(m.chunk_id)

    return q_obj, {"strict": strict, "broad": broad, "partial": partial}, annotator_refs


class RAGService:
    """Service layer exposing single-question QA, retrieval-only inspection, and explicit evaluation."""

    def __init__(
        self,
        gemini_adapter_factory: Optional[Callable[[], BaseLLMJudgeAdapter]] = None,
    ):
        # Dependency injection factory for unit/integration tests without monkeypatching internals
        self._gemini_adapter_factory = gemini_adapter_factory

    def _build_paced_gemini_adapter(self) -> PacedLLMAdapter:
        raw_adapter = (
            self._gemini_adapter_factory()
            if self._gemini_adapter_factory is not None
            else GeminiJudgeAdapter()
        )
        if not raw_adapter.is_configured():
            raise HTTPException(
                status_code=503,
                detail="GEMINI_API_KEY is not configured. Choose generation_mode='extractive' or configure backend/.env.",
            )
        return PacedLLMAdapter(raw_adapter, rate_limiter=global_gemini_rate_limiter)

    def retrieve_only(
        self,
        db: Session,
        req: RetrieveEvidenceRequest,
    ) -> RetrieveEvidenceResponse:
        """Executes retrieval without calling any generator or LLM API."""
        validate_retrieval_configuration(
            chunking_strategy=req.chunking_strategy,
            retrieval_method=req.retrieval_method,
            embedding_model=req.embedding_model,
            top_k=req.top_k,
        )

        paper = db.query(Paper).filter_by(paper_id=req.paper_id).first()
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{req.paper_id}' not found in corpus.")

        t0 = time.monotonic()
        index_dir = resolve_embedding_index_dir(req.embedding_model)
        retriever = retrieval_manager.get_retriever(
            strategy=req.chunking_strategy,
            method=req.retrieval_method,
            embedding_model=req.embedding_model,
            db=db,
            index_dir=index_dir,
        )
        candidates = retriever.retrieve(query=req.query, top_k=req.top_k, paper_id=req.paper_id)
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

        retrieval_metrics_dict: Optional[Dict[str, Any]] = None
        gold_broad_set: Set[str] = set()
        gold_strict_set: Set[str] = set()
        partial_set: Set[str] = set()

        if req.question_id:
            q_obj, gold_sets, _ = _load_question_gold_evidence_and_refs(
                db, req.question_id, req.chunking_strategy
            )
            if q_obj is None:
                raise HTTPException(status_code=404, detail=f"Question '{req.question_id}' not found.")
            if q_obj.paper_id != req.paper_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Question '{req.question_id}' belongs to paper '{q_obj.paper_id}', not '{req.paper_id}'.",
                )
            gold_broad_set = gold_sets["broad"]
            gold_strict_set = gold_sets["strict"]
            partial_set = gold_sets["partial"]

            m_obj = compute_single_question_metrics(
                question_id=req.question_id,
                paper_id=req.paper_id,
                retrieved_chunk_ids=[c.chunk_id for c in candidates],
                gold_strict=gold_strict_set,
                gold_broad=gold_broad_set,
                partial_chunks=partial_set,
            )
            retrieval_metrics_dict = {
                "has_gold_evidence": m_obj.has_gold_evidence,
                "recall_at_1_broad": m_obj.recall_at_1_broad,
                "recall_at_3_broad": m_obj.recall_at_3_broad,
                "recall_at_5_broad": m_obj.recall_at_5_broad,
                "recall_at_10_broad": m_obj.recall_at_10_broad,
                "mrr_broad": m_obj.mrr_broad,
                "recall_at_1_strict": m_obj.recall_at_1_strict,
                "recall_at_5_strict": m_obj.recall_at_5_strict,
                "mrr_strict": m_obj.mrr_strict,
            }

        items: List[RetrievedEvidenceChunkItem] = []
        for c in candidates:
            is_gold: Optional[bool] = None
            m_type: Optional[str] = None
            if req.question_id:
                if c.chunk_id in gold_strict_set:
                    is_gold, m_type = True, "exact"
                elif c.chunk_id in gold_broad_set:
                    is_gold, m_type = True, "high_overlap"
                elif c.chunk_id in partial_set:
                    is_gold, m_type = False, "partial_overlap"
                else:
                    is_gold, m_type = False, "none"
            items.append(
                RetrievedEvidenceChunkItem(
                    chunk_id=c.chunk_id,
                    paper_id=c.paper_id,
                    section_title=c.section_title,
                    rank=c.rank,
                    score=round(float(c.score), 6),
                    token_count_estimate=None,
                    truncated=False,
                    content=c.content,
                    is_gold_evidence=is_gold,
                    match_type=m_type,
                )
            )

        return RetrieveEvidenceResponse(
            query=req.query,
            paper_id=req.paper_id,
            chunking_strategy=req.chunking_strategy,
            retrieval_method=req.retrieval_method,
            embedding_model=req.embedding_model,
            top_k=req.top_k,
            retrieval_latency_ms=latency_ms,
            candidates_count=len(items),
            candidates=items,
            retrieval_metrics=retrieval_metrics_dict,
        )

    def ask_question(
        self,
        db: Session,
        req: RAGQuestionRequest,
    ) -> RAGQuestionResponse:
        """Executes single-question RAG with at most one generation call and zero automatic judge calls."""
        mode = validate_generation_mode(req.generation_mode)
        validate_retrieval_configuration(
            chunking_strategy=req.chunking_strategy,
            retrieval_method=req.retrieval_method,
            embedding_model=req.embedding_model,
            top_k=req.top_k,
        )

        paper = db.query(Paper).filter_by(paper_id=req.paper_id).first()
        if paper is None:
            raise HTTPException(status_code=404, detail=f"Paper '{req.paper_id}' not found in corpus.")

        gold_sets: Dict[str, Set[str]] = {"strict": set(), "broad": set(), "partial": set()}
        annotator_refs: List[Dict[str, Any]] = []
        is_benchmark = False
        if req.question_id:
            q_obj, gold_sets, annotator_refs = _load_question_gold_evidence_and_refs(
                db, req.question_id, req.chunking_strategy
            )
            if q_obj is None:
                raise HTTPException(status_code=404, detail=f"Benchmark question '{req.question_id}' not found.")
            if q_obj.paper_id != req.paper_id:
                raise HTTPException(
                    status_code=400,
                    detail=f"Question '{req.question_id}' belongs to paper '{q_obj.paper_id}', not '{req.paper_id}'.",
                )
            is_benchmark = True

        if mode == "extractive":
            generator = ExtractiveBaselineGenerator()
        else:
            paced_adapter = self._build_paced_gemini_adapter()
            gen_model = req.generator_model or DEFAULT_GEMINI_MODEL
            gen_cfg = LLMGenerationConfig(
                provider="gemini",
                model=gen_model,
                temperature=req.temperature,
                max_output_tokens=1024,
                timeout_seconds=30.0,
                max_retries=0,  # Strictly single generation API call per request
                backoff_base_seconds=0.0,
                min_request_interval_seconds=0.0,  # Handled globally by PacedLLMAdapter
            )
            generator = LLMGenerator(config=gen_cfg, adapter=paced_adapter)

        pipeline = RAGPipeline(
            generator=generator,
            context_builder=ContextBuilder(max_context_tokens=req.max_context_tokens),
            judge_evaluator=None,  # Never auto-invoke judge on normal QA
        )

        record = pipeline.run_question(
            question_id=req.question_id or "custom_user_question",
            question_text=req.question_text,
            paper_id=req.paper_id,
            chunking_strategy=req.chunking_strategy,
            retrieval_method=req.retrieval_method,
            top_k=req.top_k,
            embedding_model=req.embedding_model,
            db=db,
        )

        if record.execution_status in ("budget_stopped", "generation_failed"):
            safe_err = redact_sensitive_text(record.error_message)
            status_code = 429 if record.execution_status == "budget_stopped" or "429" in safe_err else 502
            raise HTTPException(
                status_code=status_code,
                detail=f"Generator failed ({record.execution_status}): {safe_err}",
            )

        retrieval_eval: Optional[Dict[str, Any]] = None
        answer_eval: Optional[Dict[str, Any]] = None
        if is_benchmark:
            eval_bundle = pipeline.evaluate_record(
                record=record,
                gold_chunk_sets=gold_sets,
                annotator_refs=annotator_refs,
                run_real_judge=False,
            )
            retrieval_eval = eval_bundle["retrieval_summary"]
            answer_eval = eval_bundle["answer_metrics"]

        chunks_out = [
            RetrievedEvidenceChunkItem(
                evidence_id=ch.get("evidence_id"),
                chunk_id=ch["chunk_id"],
                paper_id=ch.get("paper_id") or req.paper_id,
                section_title=ch.get("section_title"),
                rank=int(ch["rank"]),
                score=round(float(ch.get("score") or 0.0), 6),
                token_count_estimate=ch.get("token_count_estimate"),
                truncated=bool(ch.get("truncated", False)),
                content=ch["content"],
                is_gold_evidence=(ch["chunk_id"] in gold_sets["broad"]) if is_benchmark else None,
            )
            for ch in record.retrieved_evidence_chunks
        ]

        citations_out = [
            CitationItem(evidence_id=c["evidence_id"], chunk_id=c["chunk_id"])
            for c in record.evidence_citations
        ]

        return RAGQuestionResponse(
            question_id=req.question_id,
            is_benchmark_question=is_benchmark,
            has_ground_truth=is_benchmark and len(annotator_refs) > 0,
            question_text=req.question_text,
            paper_id=req.paper_id,
            paper_title=paper.title,
            chunking_strategy=req.chunking_strategy,
            retrieval_method=req.retrieval_method,
            embedding_model=req.embedding_model,
            top_k=req.top_k,
            max_context_tokens=req.max_context_tokens,
            generation_mode=record.generation_mode,
            generator_model=record.generator_model,
            generated_answer=record.generated_answer,
            is_abstention=record.is_abstention,
            execution_status=record.execution_status,
            evidence_citations=citations_out,
            invalid_citations_filtered=record.invalid_citations_filtered,
            retrieved_chunks=chunks_out,
            context_token_count_estimate=record.context_token_count_estimate,
            retrieval_latency_ms=round(record.retrieval_latency_seconds * 1000.0, 2),
            generation_latency_ms=round(record.generation_latency_seconds * 1000.0, 2),
            total_latency_ms=round(record.total_latency_seconds * 1000.0, 2),
            token_usage=record.token_usage,
            retrieval_evaluation=retrieval_eval,
            answer_evaluation=answer_eval,
            faithfulness_evaluated=False,
            note=(
                None if is_benchmark
                else "Arbitrary custom user question has no stored QASPER ground-truth reference; EM/F1 omitted."
            ),
        )

    def score_answer(
        self,
        db: Session,
        req: EvaluateAnswerRequest,
    ) -> EvaluateAnswerResponse:
        """Evaluates a predicted answer against stored benchmark references or optional custom reference."""
        is_abstain = bool(req.is_abstention or is_unanswerable_prediction(req.predicted_answer))
        eval_pred = "Unanswerable" if is_abstain else req.predicted_answer

        if req.question_id:
            q_obj, _, annotator_refs = _load_question_gold_evidence_and_refs(
                db, req.question_id, "section_aware"
            )
            if q_obj is None:
                raise HTTPException(status_code=404, detail=f"Benchmark question '{req.question_id}' not found.")
            if not annotator_refs:
                return EvaluateAnswerResponse(
                    has_ground_truth=False,
                    evaluation_source="no_ground_truth",
                    question_id=req.question_id,
                    evaluated_prediction=eval_pred,
                    abstention_canonicalized=is_abstain,
                    message="Question found in database but has no ground-truth annotations.",
                )

            scores = evaluate_answer_multi_annotator(eval_pred, annotator_refs)
            best_idx = scores["best_annotator_index"]
            best_ref = annotator_refs[best_idx]["reference_answer"] if best_idx >= 0 else None
            primary_type = annotator_refs[best_idx]["answer_type"] if best_idx >= 0 else q_obj.question_type
            return EvaluateAnswerResponse(
                has_ground_truth=True,
                evaluation_source="benchmark_ground_truth",
                question_id=req.question_id,
                evaluated_prediction=eval_pred,
                abstention_canonicalized=is_abstain,
                exact_match=scores["exact_match"],
                f1=scores["f1"],
                precision=scores["precision"],
                recall=scores["recall"],
                primary_answer_type=primary_type,
                reference_answers_count=scores["num_annotators"],
                best_reference_answer=best_ref,
                message="Evaluated against frozen QASPER human reference answers (max-over-annotators).",
            )

        if req.custom_reference_answer is not None and req.custom_reference_answer.strip() != "":
            custom_refs = [{
                "reference_answer": req.custom_reference_answer,
                "is_answerable": req.custom_answer_type != "unanswerable",
                "answer_type": req.custom_answer_type,
            }]
            scores = evaluate_answer_multi_annotator(eval_pred, custom_refs)
            return EvaluateAnswerResponse(
                has_ground_truth=True,
                evaluation_source="custom_reference",
                question_id=None,
                evaluated_prediction=eval_pred,
                abstention_canonicalized=is_abstain,
                exact_match=scores["exact_match"],
                f1=scores["f1"],
                precision=scores["precision"],
                recall=scores["recall"],
                primary_answer_type=req.custom_answer_type,
                reference_answers_count=1,
                best_reference_answer=req.custom_reference_answer,
                message="Evaluated against user-supplied custom reference answer.",
            )

        return EvaluateAnswerResponse(
            has_ground_truth=False,
            evaluation_source="no_ground_truth",
            question_id=None,
            evaluated_prediction=eval_pred,
            abstention_canonicalized=is_abstain,
            message="No benchmark question_id or custom_reference_answer provided; EM/F1 cannot be computed without ground truth.",
        )

    def evaluate_faithfulness_explicit(
        self,
        req: FaithfulnessEvaluateRequest,
    ) -> FaithfulnessEvalResult:
        """Runs an explicitly requested single-item LLM faithfulness evaluation with rate-limit protection."""
        provider = (req.judge_provider or "gemini").strip().lower()
        if provider == "mock":
            adapter: BaseLLMJudgeAdapter = MockJudgeAdapter()
            model = req.judge_model or "mock-faithfulness-judge"
        elif provider == "gemini":
            adapter = self._build_paced_gemini_adapter()
            model = req.judge_model or DEFAULT_GEMINI_MODEL
        else:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported judge_provider '{req.judge_provider}'. Choose 'gemini' or 'mock'.",
            )

        cfg = JudgeConfig(
            provider=provider,
            model=model,
            temperature=0.0,
            max_retries=0,  # Single explicit judge call per request
            min_request_interval_seconds=0.0,  # Global spacing enforced by PacedLLMAdapter
            use_cache=True,
        )
        evaluator = LLMJudgeEvaluator(adapter=adapter, config=cfg)

        passages = [
            EvidencePassage(
                chunk_id=p.chunk_id,
                paper_id=p.paper_id or req.paper_id,
                section_title=p.section_title,
                content=p.content,
                rank=p.rank,
                score=p.score,
            )
            for p in req.retrieved_passages
        ]
        eval_req = FaithfulnessEvalRequest(
            question_id=req.question_id,
            paper_id=req.paper_id,
            question_text=req.question_text,
            generated_answer=req.generated_answer,
            retrieved_passages=passages,
            chunk_ids=[p.chunk_id for p in req.retrieved_passages],
            retrieval_config=req.retrieval_config,
        )

        try:
            result = evaluator.evaluate(eval_req)
        except JudgeProviderError as exc:
            safe_msg = redact_sensitive_text(str(exc))
            status_code = 429 if "429" in safe_msg or "quota" in safe_msg.lower() else 502
            raise HTTPException(status_code=status_code, detail=safe_msg) from exc

        if not result.is_valid:
            safe_err = redact_sensitive_text(result.error_message)
            status_code = 429 if "429" in safe_err or "quota" in safe_err.lower() else 502
            raise HTTPException(
                status_code=status_code,
                detail=f"Faithfulness evaluation failed ({result.evaluation_status}): {safe_err}",
            )

        return result


rag_service = RAGService()
