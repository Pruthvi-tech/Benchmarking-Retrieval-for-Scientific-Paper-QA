"""End-to-end Retrieval-Augmented Generation (RAG) pipeline and experiment runner.

Connects:
- Step 3.2 Retrieval Engines (`retrieval_manager`)
- Step 4.4 Context Builder & Answer Generators (`ContextBuilder`, `ExtractiveBaselineGenerator`, `LLMGenerator`)
- Step 4.1 Retrieval Evaluation (`compute_single_question_metrics`, `aggregate_retrieval_metrics`)
- Step 4.2 Answer Evaluation (`evaluate_answer_multi_annotator`, `aggregate_answer_metrics`)
- Step 4.3 Faithfulness Evaluation (`LLMJudgeEvaluator`, `aggregate_faithfulness_results` when real judge is enabled)
- SQLite `Experiment` & `ExperimentResult` resumable persistence.

Strictly keeps gold evidence annotations out of retrieval ranking, context assembly, and generation prompts.
"""

from collections import Counter
import datetime
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import uuid
from pydantic import BaseModel, Field

from app.config import settings
from app.core.evaluation.answer_metrics import (
    aggregate_answer_metrics,
    evaluate_answer_multi_annotator,
)
from app.core.evaluation.faithfulness_metrics import (
    EvidencePassage,
    FaithfulnessEvalRequest,
    FaithfulnessEvalResult,
    aggregate_faithfulness_results,
)
from app.core.evaluation.llm_judge import LLMJudgeEvaluator
from app.core.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    compute_single_question_metrics,
)
from app.core.generation.base import (
    BaseAnswerGenerator,
    BuiltContext,
    RAGOutputRecord,
)
from app.core.generation.context_builder import ContextBuilder
from app.core.retrieval.manager import retrieval_manager
from app.db.models import (
    ChunkEvidenceMapping,
    Experiment,
    ExperimentResult,
    GroundTruth,
    Question,
)


SUPPORTED_CHUNKING_STRATEGIES = {"fixed", "section_aware", "semantic"}
SUPPORTED_RETRIEVAL_METHODS = {"bm25", "dense", "hybrid"}


class RAGExperimentConfig(BaseModel):
    """Controlled experimental configuration keeping corpus, question set, and generator fixed."""

    experiment_name: str
    experiment_id: Optional[str] = None
    chunking_strategy: str = "section_aware"
    retrieval_method: str = "bm25"
    embedding_model: str = "all-MiniLM-L6-v2"
    embedding_index_dir: Optional[str] = None
    top_k: int = 5
    max_context_tokens: int = 1800
    chunk_size: int = 512
    chunk_overlap: int = 50
    notes: Optional[str] = None


def resolve_embedding_index_dir(
    embedding_model: str,
    explicit_index_dir: Optional[Path] = None,
) -> Path:
    """Returns separate index directory for alternative embedding models without touching original FAISS dir."""
    if explicit_index_dir is not None:
        return Path(explicit_index_dir)
    if embedding_model == settings.DEFAULT_EMBEDDING_MODEL:
        return settings.FAISS_INDICES_DIR
    clean_model = embedding_model.replace("/", "_").replace("\\", "_")
    alt_dir = settings.FAISS_INDICES_DIR.parent / "faiss_indices_alt" / clean_model
    if alt_dir.exists():
        return alt_dir
    return settings.FAISS_INDICES_DIR


def check_embedding_index_readiness(
    strategy: str,
    method: str,
    embedding_model: str,
    index_dir: Optional[Path] = None,
) -> Path:
    """Validates that required FAISS indices exist for dense/hybrid retrieval if non-default embeddings are requested."""
    if method not in SUPPORTED_RETRIEVAL_METHODS:
        raise ValueError(f"Unsupported retrieval_method '{method}'. Must be one of {SUPPORTED_RETRIEVAL_METHODS}.")
    if strategy not in SUPPORTED_CHUNKING_STRATEGIES:
        raise ValueError(f"Unsupported chunking_strategy '{strategy}'. Must be one of {SUPPORTED_CHUNKING_STRATEGIES}.")

    resolved_dir = resolve_embedding_index_dir(embedding_model, index_dir)
    if method in ("dense", "hybrid") and embedding_model != settings.DEFAULT_EMBEDDING_MODEL:
        clean_model = embedding_model.replace("/", "_").replace("\\", "_")
        expected_index = resolved_dir / f"{strategy}_{clean_model}.faiss"
        if not expected_index.exists():
            raise FileNotFoundError(
                f"Alternative embedding model '{embedding_model}' has no pre-built FAISS index at '{expected_index}'. "
                f"Build the index first or use default '{settings.DEFAULT_EMBEDDING_MODEL}'."
            )
    return resolved_dir


def _get_primary_answer_type(ann_list: Sequence[Dict[str, Any]]) -> str:
    types = [a.get("answer_type", "extractive") for a in ann_list]
    if "extractive" in types:
        return "extractive"
    if "abstractive" in types:
        return "abstractive"
    if "yes_no" in types:
        return "yes_no"
    return "unanswerable"


class RAGPipeline:
    """Orchestrates retrieval, bounded context assembly, generation, evaluation, and DB persistence."""

    def __init__(
        self,
        generator: BaseAnswerGenerator,
        context_builder: Optional[ContextBuilder] = None,
        judge_evaluator: Optional[LLMJudgeEvaluator] = None,
    ):
        self.generator = generator
        self.context_builder = context_builder or ContextBuilder()
        self.judge_evaluator = judge_evaluator

    def run_question(
        self,
        question_id: str,
        question_text: str,
        paper_id: str,
        chunking_strategy: str,
        retrieval_method: str,
        top_k: int = 5,
        embedding_model: str = "all-MiniLM-L6-v2",
        db=None,
        index_dir: Optional[Path] = None,
    ) -> RAGOutputRecord:
        """Executes end-to-end RAG for a single question without consulting gold evidence."""
        t_total_start = time.monotonic()

        resolved_index_dir = check_embedding_index_readiness(
            chunking_strategy, retrieval_method, embedding_model, index_dir=index_dir
        )

        # 1. Paper-scoped retrieval (no question_id passed -> zero gold-evidence leakage)
        t_ret_start = time.monotonic()
        retriever = retrieval_manager.get_retriever(
            strategy=chunking_strategy,
            method=retrieval_method,
            embedding_model=embedding_model,
            db=db,
            index_dir=resolved_index_dir,
        )
        candidates = retriever.retrieve(query=question_text, top_k=top_k, paper_id=paper_id)
        retrieval_latency = round(time.monotonic() - t_ret_start, 4)

        # 2. Deterministic bounded context construction
        built_context: BuiltContext = self.context_builder.build(candidates)

        # 3. Answer generation grounded strictly in BuiltContext
        gen_result = self.generator.generate(question_text=question_text, built_context=built_context)

        # Map generator status to end-to-end RAG execution status (distinguish budget stops from failures)
        if gen_result.execution_status == "failed":
            err_lower = (gen_result.error_message or "").lower()
            if "budget" in err_lower or "quota" in err_lower or "resource_exhausted" in err_lower:
                exec_status = "budget_stopped"
            else:
                exec_status = "generation_failed"
        elif built_context.is_empty:
            exec_status = "empty_retrieval"
        elif gen_result.is_abstention:
            exec_status = "abstained"
        else:
            exec_status = "completed"

        total_latency = round(time.monotonic() - t_total_start, 4)

        retrieved_chunks_meta = [
            {
                "evidence_id": item.evidence_id,
                "chunk_id": item.chunk_id,
                "paper_id": item.paper_id,
                "section_title": item.section_title,
                "rank": item.rank,
                "score": item.retrieval_score,
                "token_count_estimate": item.token_count_estimate,
                "truncated": item.truncated,
                "content": item.content,
            }
            for item in built_context.items
        ]

        return RAGOutputRecord(
            question_id=question_id,
            question_text=question_text,
            paper_id=paper_id,
            chunking_strategy=chunking_strategy,
            retrieval_method=retrieval_method,
            embedding_model=embedding_model,
            top_k=top_k,
            generation_mode=gen_result.generation_mode,
            generator_model=gen_result.generator_model,
            generator_config=gen_result.generation_config,
            generated_answer=gen_result.generated_answer,
            is_abstention=gen_result.is_abstention,
            retrieved_evidence_chunks=retrieved_chunks_meta,
            evidence_citations=gen_result.evidence_citations,
            invalid_citations_filtered=gen_result.invalid_citations_filtered,
            context_text=built_context.formatted_context,
            context_token_count_estimate=built_context.total_tokens_estimate,
            retrieval_latency_seconds=retrieval_latency,
            generation_latency_seconds=gen_result.generation_latency_seconds,
            total_latency_seconds=total_latency,
            token_usage=gen_result.token_usage,
            execution_status=exec_status,
            error_message=gen_result.error_message,
        )

    def evaluate_record(
        self,
        record: RAGOutputRecord,
        gold_chunk_sets: Dict[str, Set[str]],
        annotator_refs: List[Dict[str, Any]],
        run_real_judge: bool = False,
    ) -> Dict[str, Any]:
        """Connects a single RAGOutputRecord to Step 4.1, Step 4.2, and optional Step 4.3 evaluation."""
        retrieved_cids = [ch["chunk_id"] for ch in record.retrieved_evidence_chunks]

        # Step 4.1: Retrieval Metrics
        ret_metrics = compute_single_question_metrics(
            question_id=record.question_id,
            paper_id=record.paper_id,
            retrieved_chunk_ids=retrieved_cids,
            gold_strict=gold_chunk_sets.get("strict", set()),
            gold_broad=gold_chunk_sets.get("broad", set()),
            partial_chunks=gold_chunk_sets.get("partial", set()),
        )

        # Step 4.2: Answer Evaluation (only score non-failed/non-stopped generations; canonicalize genuine abstentions)
        primary_type = _get_primary_answer_type(annotator_refs)
        if record.execution_status in ("generation_failed", "budget_stopped"):
            ans_eval = {
                "evaluated": False,
                "exact_match": None,
                "f1": None,
                "precision": None,
                "recall": None,
                "primary_answer_type": primary_type,
                "abstention_canonicalized": False,
                "skip_reason": record.execution_status,
            }
        else:
            is_abstain_eval = bool(
                record.is_abstention or record.execution_status in ("abstained", "empty_retrieval")
            )
            eval_prediction = "Unanswerable" if is_abstain_eval else record.generated_answer
            ans_res = evaluate_answer_multi_annotator(eval_prediction, annotator_refs)
            ans_eval = {
                "evaluated": True,
                "exact_match": ans_res["exact_match"],
                "f1": ans_res["f1"],
                "precision": ans_res["precision"],
                "recall": ans_res["recall"],
                "best_annotator_index": ans_res["best_annotator_index"],
                "num_annotators": ans_res["num_annotators"],
                "primary_answer_type": primary_type,
                "abstention_canonicalized": is_abstain_eval,
                "evaluated_prediction": eval_prediction,
            }

        # Step 4.3: Faithfulness Evaluation (ONLY if explicit real judge evaluator is provided)
        faith_eval: Optional[FaithfulnessEvalResult] = None
        if run_real_judge and self.judge_evaluator is not None:
            if self.judge_evaluator.adapter.evaluation_mode != "real":
                raise ValueError(
                    "Refusing to run non-real judge in experiment pipeline; pass evaluation_mode='real' judge."
                )
            if record.execution_status != "generation_failed":
                passages = [
                    EvidencePassage(
                        chunk_id=ch["chunk_id"],
                        paper_id=ch.get("paper_id"),
                        section_title=ch.get("section_title"),
                        content=ch["content"],
                        rank=ch.get("rank"),
                        score=ch.get("score"),
                    )
                    for ch in record.retrieved_evidence_chunks
                ]
                req = FaithfulnessEvalRequest(
                    question_id=record.question_id,
                    paper_id=record.paper_id,
                    question_text=record.question_text,
                    generated_answer=record.generated_answer,
                    retrieved_passages=passages,
                    chunk_ids=retrieved_cids,
                    retrieval_config={
                        "chunking_strategy": record.chunking_strategy,
                        "retrieval_method": record.retrieval_method,
                        "top_k": record.top_k,
                        "generation_mode": record.generation_mode,
                    },
                )
                faith_eval = self.judge_evaluator.evaluate(req)

        eval_dict = {
            "retrieval_metrics_obj": ret_metrics,
            "retrieval_summary": {
                "has_gold_evidence": ret_metrics.has_gold_evidence,
                "recall_at_1_broad": ret_metrics.recall_at_1_broad,
                "recall_at_3_broad": ret_metrics.recall_at_3_broad,
                "recall_at_5_broad": ret_metrics.recall_at_5_broad,
                "recall_at_10_broad": ret_metrics.recall_at_10_broad,
                "mrr_broad": ret_metrics.mrr_broad,
                "recall_at_1_strict": ret_metrics.recall_at_1_strict,
                "recall_at_5_strict": ret_metrics.recall_at_5_strict,
                "mrr_strict": ret_metrics.mrr_strict,
            },
            "answer_metrics": ans_eval,
            "faithfulness_result": faith_eval.model_dump() if faith_eval is not None else None,
        }
        return eval_dict

    def run_and_persist_experiment(
        self,
        db,
        config: RAGExperimentConfig,
        question_ids: Sequence[str],
        retry_failed: bool = True,
        run_real_judge: bool = False,
        output_artifact_path: Optional[Path] = None,
    ) -> Dict[str, Any]:
        """Executes a controlled RAG experiment, persisting resumable results to SQLite."""
        explicit_idx_dir = Path(config.embedding_index_dir) if config.embedding_index_dir else None
        check_embedding_index_readiness(
            config.chunking_strategy,
            config.retrieval_method,
            config.embedding_model,
            index_dir=explicit_idx_dir,
        )
        self.context_builder = ContextBuilder(max_context_tokens=config.max_context_tokens)

        exp_id = config.experiment_id or f"exp_{config.chunking_strategy}_{config.retrieval_method}_k{config.top_k}_{uuid.uuid4().hex[:8]}"

        # Upsert Experiment header without overwriting existing completed experiments unless resuming same ID
        exp_obj = db.query(Experiment).filter_by(experiment_id=exp_id).first()
        if exp_obj is None:
            exp_obj = Experiment(
                experiment_id=exp_id,
                experiment_name=config.experiment_name,
                chunking_strategy=config.chunking_strategy,
                chunk_size=config.chunk_size,
                chunk_overlap=config.chunk_overlap,
                retrieval_method=config.retrieval_method,
                embedding_model=config.embedding_model,
                top_k=config.top_k,
                generator_model=f"{self.generator.mode_name}:{self.generator.model_name}",
                status="running",
                notes=config.notes,
            )
            db.add(exp_obj)
            db.commit()
        else:
            exp_obj.status = "running"
            db.commit()

        # Check existing ExperimentResult rows for resumability/idempotency
        existing_rows = {
            r.question_id: r
            for r in db.query(ExperimentResult).filter_by(experiment_id=exp_id).all()
        }

        # Load questions, ground truths, and chunk-evidence mappings for post-hoc evaluation
        questions_map = {
            q.question_id: q
            for q in db.query(Question).filter(Question.question_id.in_(list(question_ids))).all()
        }
        gt_rows = db.query(GroundTruth).filter(GroundTruth.question_id.in_(list(question_ids))).all()
        ann_by_q: Dict[str, List[Dict[str, Any]]] = {}
        for gt in gt_rows:
            ann_by_q.setdefault(gt.question_id, []).append({
                "answer_id": gt.answer_id,
                "reference_answer": gt.reference_answer or "",
                "answer_type": gt.answer_type or "extractive",
                "is_answerable": bool(gt.is_answerable),
            })

        mapping_rows = (
            db.query(
                GroundTruth.question_id,
                ChunkEvidenceMapping.chunk_id,
                ChunkEvidenceMapping.is_gold_evidence,
                ChunkEvidenceMapping.match_type,
            )
            .join(GroundTruth, ChunkEvidenceMapping.answer_id == GroundTruth.answer_id)
            .filter(GroundTruth.question_id.in_(list(question_ids)))
            .all()
        )
        gold_by_q: Dict[str, Dict[str, Set[str]]] = {}
        for qid, cid, is_gold, m_type in mapping_rows:
            entry = gold_by_q.setdefault(qid, {"strict": set(), "broad": set(), "partial": set()})
            if m_type == "exact":
                entry["strict"].add(cid)
            if is_gold:
                entry["broad"].add(cid)
            elif m_type == "partial_overlap":
                entry["partial"].add(cid)

        records_out: List[RAGOutputRecord] = []
        retrieval_metrics_objs = []
        answer_eval_items = []
        faithfulness_eval_items: List[FaithfulnessEvalResult] = []
        skipped_resumed = 0
        generation_failed_count = 0

        for qid in question_ids:
            q_obj = questions_map.get(qid)
            if q_obj is None:
                raise KeyError(f"Question ID '{qid}' not found in database.")

            prev_row = existing_rows.get(qid)
            prev_rat = prev_row.faithfulness_rationale or "" if prev_row is not None else ""
            prev_failed = prev_row is not None and (
                prev_row.generated_answer is None
                or prev_rat.startswith("GENERATION_FAILED:")
                or prev_rat.startswith("BUDGET_STOPPED:")
            )
            if prev_row is not None and (not prev_failed or not retry_failed):
                skipped_resumed += 1
                # Reconstruct minimal record summary from persisted row for aggregate report
                cids = json.loads(prev_row.retrieved_chunk_ids_json) if prev_row.retrieved_chunk_ids_json else []
                g_sets = gold_by_q.get(qid, {"strict": set(), "broad": set(), "partial": set()})
                ret_m = compute_single_question_metrics(
                    question_id=qid,
                    paper_id=q_obj.paper_id,
                    retrieved_chunk_ids=cids,
                    gold_strict=g_sets["strict"],
                    gold_broad=g_sets["broad"],
                    partial_chunks=g_sets["partial"],
                )
                retrieval_metrics_objs.append(ret_m)
                if prev_row.generated_answer is not None and not prev_failed:
                    prev_rationale = prev_row.faithfulness_rationale or ""
                    was_abstained = (
                        prev_rationale.startswith("STATUS:abstained|")
                        or prev_rationale.startswith("STATUS:empty_retrieval|")
                    )
                    eval_pred = "Unanswerable" if was_abstained else prev_row.generated_answer
                    ans_res = evaluate_answer_multi_annotator(eval_pred, ann_by_q.get(qid, []))
                    answer_eval_items.append({
                        "exact_match": ans_res["exact_match"],
                        "f1": ans_res["f1"],
                        "precision": ans_res["precision"],
                        "recall": ans_res["recall"],
                        "primary_answer_type": _get_primary_answer_type(ann_by_q.get(qid, [])),
                    })
                continue

            # Execute end-to-end RAG
            record = self.run_question(
                question_id=qid,
                question_text=q_obj.question_text,
                paper_id=q_obj.paper_id,
                chunking_strategy=config.chunking_strategy,
                retrieval_method=config.retrieval_method,
                top_k=config.top_k,
                embedding_model=config.embedding_model,
                db=db,
                index_dir=explicit_idx_dir,
            )

            eval_out = self.evaluate_record(
                record=record,
                gold_chunk_sets=gold_by_q.get(qid, {"strict": set(), "broad": set(), "partial": set()}),
                annotator_refs=ann_by_q.get(qid, []),
                run_real_judge=run_real_judge,
            )

            ret_m = eval_out["retrieval_metrics_obj"]
            retrieval_metrics_objs.append(ret_m)

            ans_m = eval_out["answer_metrics"]
            if ans_m["evaluated"]:
                answer_eval_items.append(ans_m)
            else:
                generation_failed_count += 1

            faith_res_dict = eval_out["faithfulness_result"]
            if faith_res_dict is not None:
                faithfulness_eval_items.append(FaithfulnessEvalResult(**faith_res_dict))

            # Attach serializable evaluation to record
            record.evaluation = {
                "retrieval": eval_out["retrieval_summary"],
                "answer": ans_m,
                "faithfulness": faith_res_dict,
            }
            records_out.append(record)

            # Persist ExperimentResult row (update if retrying failed row, else insert)
            retrieved_cids_json = json.dumps([ch["chunk_id"] for ch in record.retrieved_evidence_chunks])
            if record.execution_status == "budget_stopped":
                persisted_ans = None
                persisted_em = 0.0
                persisted_f1 = 0.0
                persisted_faith = None
                persisted_rationale = f"BUDGET_STOPPED: {record.error_message or 'Budget/quota limit'}"
            elif record.execution_status == "generation_failed":
                persisted_ans = None
                persisted_em = 0.0
                persisted_f1 = 0.0
                persisted_faith = None
                persisted_rationale = f"GENERATION_FAILED: {record.error_message or 'Unknown error'}"
            else:
                persisted_ans = record.generated_answer
                persisted_em = float(ans_m["exact_match"])
                persisted_f1 = float(ans_m["f1"])
                if faith_res_dict and faith_res_dict.get("is_valid"):
                    persisted_faith = faith_res_dict["faithfulness_score"]
                    persisted_rationale = faith_res_dict["brief_justification"]
                else:
                    persisted_faith = None
                    persisted_rationale = f"STATUS:{record.execution_status}|MODE:{record.generation_mode}"

            if prev_row is not None:
                prev_row.retrieved_chunk_ids_json = retrieved_cids_json
                prev_row.recall_at_1 = ret_m.recall_at_1_broad
                prev_row.recall_at_3 = ret_m.recall_at_3_broad
                prev_row.recall_at_5 = ret_m.recall_at_5_broad
                prev_row.recall_at_10 = ret_m.recall_at_10_broad
                prev_row.reciprocal_rank = ret_m.mrr_broad
                prev_row.generated_answer = persisted_ans
                prev_row.exact_match = persisted_em
                prev_row.token_f1 = persisted_f1
                prev_row.faithfulness_score = persisted_faith
                prev_row.faithfulness_rationale = persisted_rationale
            else:
                db.add(
                    ExperimentResult(
                        result_id=f"res_{exp_id}_{qid[:16]}",
                        experiment_id=exp_id,
                        question_id=qid,
                        retrieved_chunk_ids_json=retrieved_cids_json,
                        recall_at_1=ret_m.recall_at_1_broad,
                        recall_at_3=ret_m.recall_at_3_broad,
                        recall_at_5=ret_m.recall_at_5_broad,
                        recall_at_10=ret_m.recall_at_10_broad,
                        reciprocal_rank=ret_m.mrr_broad,
                        generated_answer=persisted_ans,
                        exact_match=persisted_em,
                        token_f1=persisted_f1,
                        faithfulness_score=persisted_faith,
                        faithfulness_rationale=persisted_rationale,
                    )
                )
            db.commit()

        # Merge with prior non-failed artifact records so resumed runs compute full-cohort summaries
        records_by_qid: Dict[str, Dict[str, Any]] = {}
        if output_artifact_path is not None and output_artifact_path.exists():
            try:
                with open(output_artifact_path, "r", encoding="utf-8") as f:
                    prev_art = json.load(f)
                for old_r in prev_art.get("records", []):
                    if old_r.get("execution_status") not in ("generation_failed", "budget_stopped"):
                        records_by_qid[old_r["question_id"]] = old_r
            except Exception:
                pass
        for r in records_out:
            records_by_qid[r.question_id] = r.model_dump()
        merged_records = [records_by_qid[qid] for qid in question_ids if qid in records_by_qid]

        # Aggregate experiment-level summary
        ret_summary = aggregate_retrieval_metrics(retrieval_metrics_objs)
        ans_summary = aggregate_answer_metrics(answer_eval_items)
        faith_summary = (
            aggregate_faithfulness_results(faithfulness_eval_items)
            if faithfulness_eval_items
            else {"evaluated": False, "reason": "No real LLM faithfulness judge configured/executed."}
        )

        status_counts = dict(Counter(r.get("execution_status", "completed") for r in merged_records))
        answered_completed_cnt = status_counts.get("completed", 0)
        abstained_cnt = status_counts.get("abstained", 0) + status_counts.get("empty_retrieval", 0)
        budget_stopped_cnt = status_counts.get("budget_stopped", 0)
        genuine_failed_cnt = status_counts.get("generation_failed", 0)

        mean_ret_ms = (
            round(sum(float(r.get("retrieval_latency_seconds", 0.0)) for r in merged_records) / len(merged_records) * 1000, 2)
            if merged_records else 0.0
        )
        mean_gen_ms = (
            round(sum(float(r.get("generation_latency_seconds", 0.0)) for r in merged_records) / len(merged_records) * 1000, 2)
            if merged_records else 0.0
        )
        mean_tot_ms = (
            round(sum(float(r.get("total_latency_seconds", 0.0)) for r in merged_records) / len(merged_records) * 1000, 2)
            if merged_records else 0.0
        )
        token_records = [r.get("token_usage") for r in merged_records if r.get("token_usage")]
        token_usage_summary = {
            "api_calls_with_usage": len(token_records),
            "total_prompt_tokens": sum(int(t.get("prompt_tokens", 0)) for t in token_records),
            "total_candidates_tokens": sum(int(t.get("candidates_tokens", 0)) for t in token_records),
            "total_tokens": sum(int(t.get("total_tokens", 0)) for t in token_records),
        }

        summary_payload = {
            "experiment_id": exp_id,
            "experiment_name": config.experiment_name,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "controlled_config": config.model_dump(),
            "generator": {
                "generation_mode": self.generator.mode_name,
                "generator_model": self.generator.model_name,
                "generator_provider": self.generator.provider_name,
            },
            "execution_counts": {
                "requested_questions": len(question_ids),
                "total_evaluated_questions": answered_completed_cnt + abstained_cnt,
                "answered_completed_count": answered_completed_cnt,
                "abstained_count": abstained_cnt,
                "newly_executed": len(records_out),
                "resumed_skipped": skipped_resumed,
                "generation_failed_count": genuine_failed_cnt,
                "budget_stopped_count": budget_stopped_cnt,
                "status_breakdown": status_counts,
            },
            "latency_ms": {
                "mean_retrieval_ms": mean_ret_ms,
                "mean_generation_ms": mean_gen_ms,
                "mean_total_ms": mean_tot_ms,
            },
            "token_usage": token_usage_summary,
            "retrieval_evaluation": ret_summary,
            "answer_evaluation": ans_summary,
            "faithfulness_evaluation": faith_summary,
        }

        exp_obj.metrics_summary_json = json.dumps(summary_payload, indent=2)
        exp_obj.status = "completed"
        db.commit()

        artifact_data = {
            "summary": summary_payload,
            "records": merged_records,
        }
        if output_artifact_path is not None:
            output_artifact_path.parent.mkdir(parents=True, exist_ok=True)
            with open(output_artifact_path, "w", encoding="utf-8") as f:
                json.dump(artifact_data, f, indent=2, ensure_ascii=False)

        return artifact_data
