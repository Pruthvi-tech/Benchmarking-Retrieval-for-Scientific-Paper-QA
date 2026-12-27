"""Step 4.5 — Real Gemini LLM RAG Pilot (N=20) & Real Faithfulness Evaluation (N=5).

Executes:
1. Real Gemini RAG generation on the exact 20 reproducible questions from Step 4.4 (seed=42),
   with section_aware chunking, hybrid retrieval, top_k=5, max_context_tokens=1800.
2. Fair comparison rescoring of the historical offline extractive pilot (in memory only,
   preserving rag_extractive_pilot_20.json untouched) using canonical 'Unanswerable' boundary scoring.
3. Real Step 4.3 LLM-as-a-Judge faithfulness evaluation on 5 reproducibly selected
   Gemini-generated answers (stratified across answer types).

Respects free-tier rate limits via request pacing and stops immediately if billing/quota blocks execution.
Never logs or persists API keys.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings
from app.core.evaluation.answer_metrics import aggregate_answer_metrics, evaluate_answer_multi_annotator
from app.core.evaluation.faithfulness_metrics import (
    EvidencePassage,
    FaithfulnessEvalRequest,
    aggregate_faithfulness_results,
)
from app.core.evaluation.llm_judge import (
    FileJudgeCache,
    JudgeConfig,
    LLMJudgeEvaluator,
    create_judge_adapter,
)
from app.core.generation.base import RAGOutputRecord
from app.core.generation.context_builder import ContextBuilder
from app.core.generation.extractive import ExtractiveBaselineGenerator
from app.core.generation.llm_generator import LLMGenerationConfig, LLMGenerator
from app.core.generation.rag_pipeline import RAGExperimentConfig, RAGPipeline, _get_primary_answer_type
from app.db.database import SessionLocal
from app.db.models import ExperimentResult, GroundTruth
from scripts.run_rag_experiment import select_reproducible_pilot_questions

EXTRACTIVE_PILOT_PATH = settings.DATA_PROCESSED_DIR / "rag_extractive_pilot_20.json"
GEMINI_PILOT_PATH = settings.DATA_PROCESSED_DIR / "rag_gemini_pilot_20.json"
FAITHFULNESS_5_PATH = settings.DATA_PROCESSED_DIR / "rag_gemini_faithfulness_sample_5.json"
COMPARISON_PATH = settings.DATA_PROCESSED_DIR / "step4_5_pilot_comparison.json"


def rescore_extractive_pilot_fairly(db, pipeline: RAGPipeline) -> Dict[str, Any]:
    """Reads historical rag_extractive_pilot_20.json without modifying it and computes canonical-abstention EM/F1."""
    with open(EXTRACTIVE_PILOT_PATH, "r", encoding="utf-8") as f:
        ext_data = json.load(f)

    records_raw = ext_data.get("records", [])
    qids = [r["question_id"] for r in records_raw]
    gt_rows = db.query(GroundTruth).filter(GroundTruth.question_id.in_(qids)).all()
    ann_by_q: Dict[str, List[Dict[str, Any]]] = {}
    for gt in gt_rows:
        ann_by_q.setdefault(gt.question_id, []).append({
            "answer_id": gt.answer_id,
            "reference_answer": gt.reference_answer or "",
            "answer_type": gt.answer_type or "extractive",
            "is_answerable": bool(gt.is_answerable),
        })

    rescored_items = []
    for raw in records_raw:
        rec = RAGOutputRecord(
            question_id=raw["question_id"],
            question_text=raw["question_text"],
            paper_id=raw["paper_id"],
            chunking_strategy=raw["chunking_strategy"],
            retrieval_method=raw["retrieval_method"],
            embedding_model=raw.get("embedding_model", "all-MiniLM-L6-v2"),
            top_k=raw["top_k"],
            generation_mode=raw["generation_mode"],
            generator_model=raw["generator_model"],
            generator_config=raw.get("generator_config", {}),
            generated_answer=raw.get("generated_answer", ""),
            is_abstention=(raw.get("execution_status") in ("abstained", "empty_retrieval")),
            retrieved_evidence_chunks=raw.get("retrieved_evidence_chunks", []),
            evidence_citations=raw.get("evidence_citations", []),
            execution_status=raw.get("execution_status", "completed"),
        )
        eval_out = pipeline.evaluate_record(
            record=rec,
            gold_chunk_sets={},
            annotator_refs=ann_by_q.get(rec.question_id, []),
            run_real_judge=False,
        )
        rescored_items.append(eval_out["answer_metrics"])

    return {
        "historical_unmodified_summary": ext_data["summary"]["answer_evaluation"],
        "fair_canonical_abstention_rescore": aggregate_answer_metrics(rescored_items),
        "historical_latency_ms": ext_data["summary"]["latency_ms"],
        "historical_execution_counts": ext_data["summary"]["execution_counts"],
    }


def select_reproducible_judge_subset(records: List[Dict[str, Any]], count: int = 5, seed: int = 42) -> List[Dict[str, Any]]:
    """Selects 5 reproducible Gemini-generated answers spanning different answer types."""
    eligible = [r for r in records if r.get("execution_status") != "generation_failed"]
    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for rec in eligible:
        atype = rec.get("evaluation", {}).get("answer", {}).get("primary_answer_type", "unknown")
        by_type.setdefault(atype, []).append(rec)

    rng = random.Random(seed)
    for k in by_type:
        by_type[k].sort(key=lambda r: r["question_id"])
        rng.shuffle(by_type[k])

    selected: List[Dict[str, Any]] = []
    # Pick 2 extractive, 1 abstractive, 1 yes_no, 1 unanswerable where available
    targets = [("extractive", 2), ("abstractive", 1), ("yes_no", 1), ("unanswerable", 1)]
    for t_name, t_cnt in targets:
        for item in by_type.get(t_name, [])[:t_cnt]:
            if len(selected) < count:
                selected.append(item)

    if len(selected) < count:
        chosen_ids = {x["question_id"] for x in selected}
        remaining = [r for r in eligible if r["question_id"] not in chosen_ids]
        remaining.sort(key=lambda r: r["question_id"])
        rng.shuffle(remaining)
        for item in remaining:
            if len(selected) >= count:
                break
            selected.append(item)

    return selected[:count]


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4.5 Real Gemini RAG & Judge Pilot")
    parser.add_argument("--model", default="gemini-3.5-flash-lite")
    parser.add_argument("--interval", type=float, default=2.5, help="Seconds between API requests for rate-limit safety")
    parser.add_argument("--skip-judge", action="store_true")
    args = parser.parse_args()

    if not settings.GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not found in backend/.env or environment.")

    db = SessionLocal()
    try:
        # 1. Select exact same 20 questions as Step 4.4 offline pilot
        pilot_qids = select_reproducible_pilot_questions(db, total_count=20, seed=42)
        with open(EXTRACTIVE_PILOT_PATH, "r", encoding="utf-8") as f:
            ext_qids = [r["question_id"] for r in json.load(f).get("records", [])]
        assert pilot_qids == ext_qids, "Question cohort mismatch against Step 4.4 offline pilot!"

        # 2. Configure Gemini Generator
        gen_config = LLMGenerationConfig(
            provider="gemini",
            model=args.model,
            temperature=0.0,
            max_output_tokens=1024,
            timeout_seconds=30.0,
            max_retries=3,
            backoff_base_seconds=5.0,
            min_request_interval_seconds=args.interval,
        )
        generator = LLMGenerator(config=gen_config)
        pipeline = RAGPipeline(
            generator=generator,
            context_builder=ContextBuilder(max_context_tokens=1800),
        )

        exp_cfg = RAGExperimentConfig(
            experiment_name=f"Step 4.5 Real Gemini RAG Pilot (N=20, {args.model})",
            experiment_id="exp_pilot_gemini_20_v1",
            chunking_strategy="section_aware",
            retrieval_method="hybrid",
            embedding_model="all-MiniLM-L6-v2",
            top_k=5,
            max_context_tokens=1800,
            notes=f"Controlled comparison vs offline extractive pilot (seed=42, generator={args.model}).",
        )

        print(f"Running Real Gemini RAG Pilot (N=20, model={args.model})...")
        gemini_artifact = pipeline.run_and_persist_experiment(
            db=db,
            config=exp_cfg,
            question_ids=pilot_qids,
            retry_failed=True,
            run_real_judge=False,
            output_artifact_path=GEMINI_PILOT_PATH,
        )
        print("Gemini RAG Pilot summary:")
        print(json.dumps(gemini_artifact["summary"]["execution_counts"], indent=2))
        print("Token usage (Generation):", json.dumps(gemini_artifact["summary"]["token_usage"], indent=2))
        print("Answer evaluation (Gemini):", json.dumps(gemini_artifact["summary"]["answer_evaluation"], indent=2))

        # 3. Rescore offline extractive baseline fairly in memory
        fair_ext = rescore_extractive_pilot_fairly(db, pipeline)

        # 4. Evaluate 5 reproducible Gemini samples using Step 4.3 real LLM Judge
        faith_artifact: Dict[str, Any] = {"executed": False}
        if not args.skip_judge:
            # Reload records from saved JSON in case experiment resumed from DB
            with open(GEMINI_PILOT_PATH, "r", encoding="utf-8") as f:
                saved_gemini = json.load(f)
            gemini_records = saved_gemini.get("records", [])

            judge_subset = select_reproducible_judge_subset(gemini_records, count=5, seed=42)
            print(f"\nRunning Step 4.3 Real Faithfulness Judge on {len(judge_subset)} samples (judge={args.model})...")

            judge_cfg = JudgeConfig(
                provider="gemini",
                model=args.model,
                temperature=0.0,
                max_output_tokens=1024,
                timeout_seconds=30.0,
                max_retries=3,
                backoff_base_seconds=5.0,
                min_request_interval_seconds=args.interval,
                use_cache=True,
            )
            judge_evaluator = LLMJudgeEvaluator(
                adapter=create_judge_adapter("gemini"),
                config=judge_cfg,
                cache=FileJudgeCache(),
            )

            judge_results = []
            for rec in judge_subset:
                passages = [
                    EvidencePassage(
                        chunk_id=ch["chunk_id"],
                        paper_id=ch.get("paper_id"),
                        section_title=ch.get("section_title"),
                        content=ch["content"],
                        rank=ch.get("rank"),
                        score=ch.get("score"),
                    )
                    for ch in rec.get("retrieved_evidence_chunks", [])
                ]
                req = FaithfulnessEvalRequest(
                    question_id=rec["question_id"],
                    paper_id=rec.get("paper_id"),
                    question_text=rec["question_text"],
                    generated_answer=rec["generated_answer"],
                    retrieved_passages=passages,
                    chunk_ids=[ch["chunk_id"] for ch in rec.get("retrieved_evidence_chunks", [])],
                    retrieval_config={
                        "chunking_strategy": rec["chunking_strategy"],
                        "retrieval_method": rec["retrieval_method"],
                        "top_k": rec["top_k"],
                        "generation_mode": rec["generation_mode"],
                        "generator_model": rec["generator_model"],
                        "primary_answer_type": rec.get("evaluation", {}).get("answer", {}).get("primary_answer_type"),
                    },
                )
                j_res = judge_evaluator.evaluate(req)
                judge_results.append(j_res)

                # Update ExperimentResult row for this judged question
                if j_res.is_valid:
                    row = (
                        db.query(ExperimentResult)
                        .filter_by(experiment_id="exp_pilot_gemini_20_v1", question_id=rec["question_id"])
                        .first()
                    )
                    if row is not None:
                        row.faithfulness_score = j_res.faithfulness_score
                        row.faithfulness_rationale = j_res.brief_justification
            db.commit()

            judge_summary = aggregate_faithfulness_results(judge_results, allow_mixed_modes=True)
            judge_tokens = [r.token_usage for r in judge_results if r.token_usage]
            judge_token_summary = {
                "api_calls_with_usage": len(judge_tokens),
                "total_prompt_tokens": sum(int(t.get("prompt_tokens", 0)) for t in judge_tokens),
                "total_candidates_tokens": sum(int(t.get("candidates_tokens", 0)) for t in judge_tokens),
                "total_tokens": sum(int(t.get("total_tokens", 0)) for t in judge_tokens),
            }

            faith_artifact = {
                "executed": True,
                "sample_count": len(judge_results),
                "generator_model": args.model,
                "judge_model": args.model,
                "self_evaluation_bias_disclosure": (
                    f"Both answer generation and faithfulness judging used the same model family/variant "
                    f"({args.model}). Self-evaluation may exhibit mild leniency toward stylistic phrasing; "
                    f"independent cross-model judging or human validation is recommended for final thesis validation."
                ),
                "token_usage": judge_token_summary,
                "summary": judge_summary,
                "results": [r.model_dump() for r in judge_results],
            }
            with open(FAITHFULNESS_5_PATH, "w", encoding="utf-8") as f:
                json.dump(faith_artifact, f, indent=2, ensure_ascii=False)

        # Citation validation statistics for Gemini pilot
        with open(GEMINI_PILOT_PATH, "r", encoding="utf-8") as f:
            gem_recs = json.load(f).get("records", [])
        total_cited = sum(len(r.get("evidence_citations", [])) for r in gem_recs)
        total_invalid_filtered = sum(len(r.get("invalid_citations_filtered", [])) for r in gem_recs)

        comparison = {
            "cohort_size": 20,
            "seed": 42,
            "fixed_retrieval_config": {
                "chunking_strategy": "section_aware",
                "retrieval_method": "hybrid",
                "embedding_model": "all-MiniLM-L6-v2",
                "top_k": 5,
                "max_context_tokens": 1800,
            },
            "offline_extractive_baseline": fair_ext,
            "gemini_rag_pilot": {
                "model": args.model,
                "execution_counts": gemini_artifact["summary"]["execution_counts"],
                "latency_ms": gemini_artifact["summary"]["latency_ms"],
                "token_usage": gemini_artifact["summary"]["token_usage"],
                "citation_stats": {
                    "total_valid_citations": total_cited,
                    "invalid_hallucinated_citations_filtered": total_invalid_filtered,
                },
                "retrieval_evaluation": gemini_artifact["summary"]["retrieval_evaluation"],
                "answer_evaluation": gemini_artifact["summary"]["answer_evaluation"],
            },
            "faithfulness_sample_5": {
                k: v for k, v in faith_artifact.items() if k != "results"
            },
        }
        with open(COMPARISON_PATH, "w", encoding="utf-8") as f:
            json.dump(comparison, f, indent=2, ensure_ascii=False)

        print("\nSaved artifacts:")
        print(" -", GEMINI_PILOT_PATH)
        print(" -", FAITHFULNESS_5_PATH)
        print(" -", COMPARISON_PATH)
    finally:
        db.close()


if __name__ == "__main__":
    main()
