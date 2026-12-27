"""Configurable One-Factor-at-a-Time (OFAT) Controlled Experiment Runner (Step 5.1).

Supports:
1. Canonical baseline reuse & deduplication across OFAT groups A, B, C, D:
   - Experiment A: Chunking Strategy (fixed, section_aware, semantic)
   - Experiment B: Retrieval Method (bm25, dense, hybrid)
   - Experiment C: Top-K (1, 3, 5, 10)
   - Experiment D: Embedding Model (all-MiniLM-L6-v2 vs alternative CPU-compatible model)
2. Reproducible question cohort selection (20, 50, 100, or full 606) with exact QID lists.
3. Exact API call & token budget estimation prior to any live LLM generation.
4. Zero-API retrieval-only OFAT evaluation across both the 20-question cohort and full corpus,
   reporting common-cohort alongside strategy-specific eligible counts.
5. Offline extractive and real-LLM resumable end-to-end execution exporting dashboard-ready JSON.
"""

from collections import defaultdict
import datetime
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
from pydantic import BaseModel, Field

from app.config import settings
from app.core.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    compute_single_question_metrics,
)
from app.core.generation.base import BaseAnswerGenerator
from app.core.generation.context_builder import ContextBuilder
from app.core.generation.rag_pipeline import (
    RAGExperimentConfig,
    RAGPipeline,
    check_embedding_index_readiness,
)
from app.core.retrieval.manager import retrieval_manager
from app.db.models import ChunkEvidenceMapping, Experiment, ExperimentResult, GroundTruth, Question
from scripts.run_rag_experiment import select_reproducible_pilot_questions

DEFAULT_ALT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
BASELINE_PILOT_JSON = settings.DATA_PROCESSED_DIR / "rag_gemini_pilot_20.json"
EXTRACTIVE_PILOT_JSON = settings.DATA_PROCESSED_DIR / "rag_extractive_pilot_20.json"


class OFATMatrixEntry(BaseModel):
    """Single canonical experiment configuration in the OFAT registry."""

    config_id: str
    experiment_id: str
    experiment_groups: List[str]  # Subset of ["A", "B", "C", "D"]
    is_baseline: bool = False
    chunking_strategy: str
    retrieval_method: str
    embedding_model: str
    top_k: int
    max_context_tokens: int = 1800
    generator_mode: str = "llm_rag"
    generator_model: str = "gemini-3.5-flash-lite"
    temperature: float = 0.0
    notes: str = ""


def build_ofat_experiment_matrix(
    alt_embedding_model: str = DEFAULT_ALT_EMBEDDING_MODEL,
    generator_mode: str = "llm_rag",
    generator_model: str = "gemini-3.5-flash-lite",
    temperature: float = 0.0,
    max_context_tokens: int = 1800,
    question_count: int = 20,
    include_dense_for_exp_d: bool = True,
) -> Dict[str, Any]:
    """Builds the deduplicated OFAT experiment registry preserving identical baseline reuse.

    Raw specification cells:
    - Group A (Chunking): fixed, section_aware, semantic
    - Group B (Retrieval): bm25, dense, hybrid
    - Group C (Top-K): 1, 3, 5, 10
    - Group D (Embedding Model): all-MiniLM-L6-v2 vs alternative model
      (optionally includes section_aware + dense alongside hybrid so embedding impact is isolated from BM25).
    """
    baseline_tuple = ("section_aware", "hybrid", settings.DEFAULT_EMBEDDING_MODEL, 5)

    raw_specs: List[Tuple[str, Tuple[str, str, str, int], str]] = [
        # Experiment A: Chunking Strategy
        ("A", ("fixed", "hybrid", settings.DEFAULT_EMBEDDING_MODEL, 5), "Exp A: Fixed-size chunking"),
        ("A", baseline_tuple, "Shared Baseline (section_aware / hybrid / MiniLM / K=5)"),
        ("A", ("semantic", "hybrid", settings.DEFAULT_EMBEDDING_MODEL, 5), "Exp A: Semantic chunking"),
        # Experiment B: Retrieval Method
        ("B", ("section_aware", "bm25", settings.DEFAULT_EMBEDDING_MODEL, 5), "Exp B: Sparse BM25 retrieval"),
        ("B", ("section_aware", "dense", settings.DEFAULT_EMBEDDING_MODEL, 5), "Exp B: Dense FAISS retrieval"),
        ("B", baseline_tuple, "Shared Baseline"),
        # Experiment C: Top-K
        ("C", ("section_aware", "hybrid", settings.DEFAULT_EMBEDDING_MODEL, 1), "Exp C: Top-K = 1"),
        ("C", ("section_aware", "hybrid", settings.DEFAULT_EMBEDDING_MODEL, 3), "Exp C: Top-K = 3"),
        ("C", baseline_tuple, "Shared Baseline"),
        ("C", ("section_aware", "hybrid", settings.DEFAULT_EMBEDDING_MODEL, 10), "Exp C: Top-K = 10"),
        # Experiment D: Embedding Model
        ("D", baseline_tuple, "Shared Baseline"),
        ("D", ("section_aware", "hybrid", alt_embedding_model, 5), f"Exp D: Alternative embedding ({alt_embedding_model}) Hybrid"),
    ]
    if include_dense_for_exp_d:
        # Adding dense-only pair isolates embedding quality cleanly from BM25 lexical fusion
        raw_specs.append(("D_dense_control", ("section_aware", "dense", alt_embedding_model, 5), f"Exp D Dense Control ({alt_embedding_model})"))

    dedup: Dict[Tuple[str, str, str, int], OFATMatrixEntry] = {}
    group_map: Dict[str, List[str]] = defaultdict(list)

    for grp, key_tuple, desc in raw_specs:
        strat, meth, emb, k_val = key_tuple
        clean_emb = emb.replace("/", "_").replace("\\", "_").replace("-", "_")
        cfg_id = f"ofat_{strat}_{meth}_{clean_emb}_k{k_val}"

        # Reuse Step 4.5 pilot ID when N=20 & gemini-3.5-flash-lite matches shared baseline
        if key_tuple == baseline_tuple and question_count == 20 and generator_mode == "llm_rag" and generator_model == "gemini-3.5-flash-lite":
            exp_id = "exp_pilot_gemini_20_v1"
        elif key_tuple == baseline_tuple and question_count == 20 and generator_mode == "extractive_baseline":
            exp_id = "exp_pilot_extractive_20_v1"
        else:
            exp_id = f"exp_{cfg_id}_{generator_mode}_n{question_count}"

        if key_tuple not in dedup:
            dedup[key_tuple] = OFATMatrixEntry(
                config_id=cfg_id,
                experiment_id=exp_id,
                experiment_groups=[grp],
                is_baseline=(key_tuple == baseline_tuple),
                chunking_strategy=strat,
                retrieval_method=meth,
                embedding_model=emb,
                top_k=k_val,
                max_context_tokens=max_context_tokens,
                generator_mode=generator_mode,
                generator_model=generator_model,
                temperature=temperature,
                notes=desc,
            )
        else:
            if grp not in dedup[key_tuple].experiment_groups:
                dedup[key_tuple].experiment_groups.append(grp)

        if cfg_id not in group_map[grp]:
            group_map[grp].append(cfg_id)

    unique_entries = list(dedup.values())
    return {
        "baseline_config_id": dedup[baseline_tuple].config_id,
        "raw_cell_count": len(raw_specs),
        "unique_config_count": len(unique_entries),
        "groups": dict(group_map),
        "unique_configs": unique_entries,
    }


def select_ofat_questions(db, question_count: Optional[int] = 20, seed: int = 42) -> List[str]:
    """Selects deterministic question IDs for 20, 50, 100, or full (None / 606) benchmark."""
    if question_count is None or question_count >= 606:
        rows = db.query(Question.question_id).order_by(Question.paper_id, Question.question_id).all()
        return [r[0] for r in rows]

    selected = select_reproducible_pilot_questions(db, total_count=question_count, seed=seed)
    # Explicit ID parity check for the canonical 20-question cohort
    if question_count == 20 and seed == 42 and EXTRACTIVE_PILOT_JSON.exists():
        with open(EXTRACTIVE_PILOT_JSON, "r", encoding="utf-8") as f:
            pilot_ids = [r["question_id"] for r in json.load(f).get("records", [])]
        if pilot_ids and selected != pilot_ids:
            raise AssertionError("Selected 20-question IDs diverge from frozen pilot cohort!")
    return selected


def estimate_ofat_api_budget(
    db,
    matrix: Dict[str, Any],
    question_ids: Sequence[str],
    judge_samples_per_config: int = 5,
    avg_gen_prompt_tokens: int = 1872,
    avg_gen_output_tokens: int = 62,
    avg_judge_prompt_tokens: int = 1972,
    avg_judge_output_tokens: int = 181,
) -> Dict[str, Any]:
    """Estimates exact API requests and token usage accounting for resumable existing results."""
    unique_configs: List[OFATMatrixEntry] = matrix["unique_configs"]
    q_set = set(question_ids)
    total_q = len(question_ids)

    per_config_estimates = []
    total_reusable_gen = 0
    total_pending_gen = 0
    total_pending_judge = 0

    for entry in unique_configs:
        existing_rows = db.query(ExperimentResult).filter_by(experiment_id=entry.experiment_id).all()
        completed_qids = {
            r.question_id
            for r in existing_rows
            if r.question_id in q_set
            and r.generated_answer is not None
            and not (r.faithfulness_rationale or "").startswith("GENERATION_FAILED:")
        }
        judged_qids = {
            r.question_id
            for r in existing_rows
            if r.question_id in q_set
            and r.faithfulness_rationale is not None
            and not r.faithfulness_rationale.startswith("STATUS:")
            and not r.faithfulness_rationale.startswith("GENERATION_FAILED:")
        }

        reusable_gen = len(completed_qids)
        pending_gen = max(0, total_q - reusable_gen)
        target_judge = min(judge_samples_per_config, total_q)
        pending_judge = max(0, target_judge - len(judged_qids))

        total_reusable_gen += reusable_gen
        total_pending_gen += pending_gen
        total_pending_judge += pending_judge

        per_config_estimates.append({
            "config_id": entry.config_id,
            "experiment_id": entry.experiment_id,
            "groups": entry.experiment_groups,
            "is_baseline": entry.is_baseline,
            "reusable_completed_generations": reusable_gen,
            "pending_generation_calls": pending_gen,
            "already_judged_count": len(judged_qids),
            "pending_judge_calls": pending_judge,
        })

    est_gen_prompt = total_pending_gen * avg_gen_prompt_tokens
    est_gen_out = total_pending_gen * avg_gen_output_tokens
    est_judge_prompt = total_pending_judge * avg_judge_prompt_tokens
    est_judge_out = total_pending_judge * avg_judge_output_tokens

    return {
        "cohort_size": total_q,
        "unique_configurations": len(unique_configs),
        "raw_matrix_cells": matrix["raw_cell_count"],
        "reusable_completed_generations": total_reusable_gen,
        "pending_generation_api_calls": total_pending_gen,
        "pending_judge_api_calls": total_pending_judge,
        "total_pending_api_calls": total_pending_gen + total_pending_judge,
        "estimated_tokens": {
            "generation_prompt_tokens": est_gen_prompt,
            "generation_output_tokens": est_gen_out,
            "judge_prompt_tokens": est_judge_prompt,
            "judge_output_tokens": est_judge_out,
            "total_estimated_tokens": est_gen_prompt + est_gen_out + est_judge_prompt + est_judge_out,
        },
        "assumption_note": (
            f"Token estimates derived from empirical Step 4.5 Gemini pilot averages "
            f"({avg_gen_prompt_tokens} prompt + {avg_gen_output_tokens} output per gen; "
            f"{avg_judge_prompt_tokens} prompt + {avg_judge_output_tokens} output per judge)."
        ),
        "per_config": per_config_estimates,
    }


def _load_gold_chunk_sets(db, question_ids: Sequence[str]) -> Dict[str, Dict[str, Dict[str, Set[str]]]]:
    """Loads gold chunk sets per strategy and question for post-hoc Step 4.1 metric calculation."""
    from app.db.models import Chunk

    rows = (
        db.query(
            Chunk.chunking_strategy,
            GroundTruth.question_id,
            ChunkEvidenceMapping.chunk_id,
            ChunkEvidenceMapping.is_gold_evidence,
            ChunkEvidenceMapping.match_type,
        )
        .join(Chunk, ChunkEvidenceMapping.chunk_id == Chunk.chunk_id)
        .join(GroundTruth, ChunkEvidenceMapping.answer_id == GroundTruth.answer_id)
        .filter(GroundTruth.question_id.in_(list(question_ids)))
        .all()
    )
    by_strat: Dict[str, Dict[str, Dict[str, Set[str]]]] = {
        "fixed": {},
        "section_aware": {},
        "semantic": {},
    }
    for strat, qid, cid, is_gold, m_type in rows:
        entry = by_strat[strat].setdefault(qid, {"strict": set(), "broad": set(), "partial": set()})
        if m_type == "exact":
            entry["strict"].add(cid)
        if is_gold:
            entry["broad"].add(cid)
        elif m_type == "partial_overlap":
            entry["partial"].add(cid)
    return by_strat


def run_retrieval_only_ofat_sweep(
    db,
    matrix: Dict[str, Any],
    question_ids: Sequence[str],
    cohort_label: str = "pilot_20",
    max_context_tokens: int = 1800,
) -> Dict[str, Any]:
    """Executes all unique OFAT retrieval configs with zero LLM API calls.

    Also computes common-cohort cross-chunking eligible counts alongside strategy-specific counts.
    """
    q_rows = (
        db.query(Question)
        .filter(Question.question_id.in_(list(question_ids)))
        .all()
    )
    q_map = {q.question_id: q for q in q_rows}
    gold_by_strat = _load_gold_chunk_sets(db, question_ids)
    ctx_builder = ContextBuilder(max_context_tokens=max_context_tokens)

    # Compute exact common broad cohort across all 3 chunking strategies within this question list
    broad_sets = {
        s: {qid for qid in question_ids if gold_by_strat[s].get(qid, {}).get("broad")}
        for s in ("fixed", "section_aware", "semantic")
    }
    common_broad_qids = broad_sets["fixed"] & broad_sets["section_aware"] & broad_sets["semantic"]

    config_results: Dict[str, Any] = {}
    unique_configs: List[OFATMatrixEntry] = matrix["unique_configs"]

    for entry in unique_configs:
        resolved_dir = check_embedding_index_readiness(
            entry.chunking_strategy, entry.retrieval_method, entry.embedding_model
        )
        retriever = retrieval_manager.get_retriever(
            strategy=entry.chunking_strategy,
            method=entry.retrieval_method,
            embedding_model=entry.embedding_model,
            db=db,
            index_dir=resolved_dir,
        )

        qm_all = []
        qm_common_broad = []
        latencies_ms = []
        context_tokens_list = []
        retrieved_chunks_counts = []
        truncated_counts = []

        for qid in question_ids:
            q_obj = q_map[qid]
            t0 = time.monotonic()
            cands = retriever.retrieve(query=q_obj.question_text, top_k=entry.top_k, paper_id=q_obj.paper_id)
            lat_ms = (time.monotonic() - t0) * 1000.0
            latencies_ms.append(lat_ms)

            built = ctx_builder.build(cands)
            context_tokens_list.append(built.total_tokens_estimate)
            retrieved_chunks_counts.append(len(built.items))
            truncated_counts.append(built.truncated_by_budget_count)

            g_sets = gold_by_strat[entry.chunking_strategy].get(qid, {"strict": set(), "broad": set(), "partial": set()})
            qm = compute_single_question_metrics(
                question_id=qid,
                paper_id=q_obj.paper_id,
                retrieved_chunk_ids=[c.chunk_id for c in cands],
                gold_strict=g_sets["strict"],
                gold_broad=g_sets["broad"],
                partial_chunks=g_sets["partial"],
            )
            qm_all.append(qm)
            if qid in common_broad_qids:
                qm_common_broad.append(qm)

        agg_all = aggregate_retrieval_metrics(qm_all)
        agg_common = aggregate_retrieval_metrics(qm_common_broad) if qm_common_broad else {}

        config_results[entry.config_id] = {
            "config": entry.model_dump(),
            "cohort_label": cohort_label,
            "total_questions": len(question_ids),
            "strategy_specific_retrieval": agg_all,
            "common_broad_cohort_retrieval": agg_common,
            "context_packing_stats": {
                "requested_top_k": entry.top_k,
                "mean_packed_chunks": round(sum(retrieved_chunks_counts) / len(question_ids), 2),
                "mean_context_tokens_estimate": round(sum(context_tokens_list) / len(question_ids), 1),
                "max_context_tokens_budget": max_context_tokens,
                "questions_with_budget_truncation": sum(1 for t in truncated_counts if t > 0),
            },
            "mean_retrieval_latency_ms": round(sum(latencies_ms) / len(latencies_ms), 2),
        }

    # Build organized OFAT comparison tables by Group A, B, C, D
    tables = {
        grp: [config_results[cid] for cid in cids if cid in config_results]
        for grp, cids in matrix["groups"].items()
    }

    return {
        "cohort_label": cohort_label,
        "total_questions": len(question_ids),
        "common_broad_cohort_count": len(common_broad_qids),
        "strategy_broad_eligible_counts": {s: len(v) for s, v in broad_sets.items()},
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "tables_by_group": tables,
        "results_by_config_id": config_results,
    }


def run_ofat_end_to_end_suite(
    db,
    matrix: Dict[str, Any],
    question_ids: Sequence[str],
    generator_factory,
    output_dir: Optional[Path] = None,
    run_real_judge: bool = False,
    judge_evaluator=None,
) -> Dict[str, Any]:
    """Executes end-to-end OFAT experiments (extractive or real LLM) with resumable DB persistence."""
    out_dir = output_dir or (settings.DATA_PROCESSED_DIR / "ofat_runs")
    out_dir.mkdir(parents=True, exist_ok=True)

    unique_configs: List[OFATMatrixEntry] = matrix["unique_configs"]
    results_by_config: Dict[str, Any] = {}

    for entry in unique_configs:
        generator: BaseAnswerGenerator = generator_factory(entry)
        pipeline = RAGPipeline(
            generator=generator,
            context_builder=ContextBuilder(max_context_tokens=entry.max_context_tokens),
            judge_evaluator=judge_evaluator,
        )
        exp_cfg = RAGExperimentConfig(
            experiment_name=f"OFAT [{','.join(entry.experiment_groups)}] {entry.config_id}",
            experiment_id=entry.experiment_id,
            chunking_strategy=entry.chunking_strategy,
            retrieval_method=entry.retrieval_method,
            embedding_model=entry.embedding_model,
            top_k=entry.top_k,
            max_context_tokens=entry.max_context_tokens,
            notes=entry.notes,
        )
        artifact_path = out_dir / f"{entry.experiment_id}.json"
        artifact = pipeline.run_and_persist_experiment(
            db=db,
            config=exp_cfg,
            question_ids=question_ids,
            retry_failed=True,
            run_real_judge=run_real_judge,
            output_artifact_path=artifact_path,
        )
        results_by_config[entry.config_id] = {
            "config": entry.model_dump(),
            "artifact_path": str(artifact_path),
            "summary": artifact["summary"],
        }

    tables = {
        grp: [results_by_config[cid] for cid in cids if cid in results_by_config]
        for grp, cids in matrix["groups"].items()
    }
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "question_count": len(question_ids),
        "tables_by_group": tables,
        "results_by_config_id": results_by_config,
    }
