"""CLI orchestrator for Step 5.1 One-Factor-at-a-Time (OFAT) Controlled Retrieval Experiments.

Modes:
  --mode plan-budget          Builds deduplicated OFAT registry and computes exact API/token budget (no API calls).
  --mode retrieval-only       Runs all unique OFAT configs in retrieval-only mode (zero API calls) on 20q and full 606q.
  --mode extractive           Runs offline extractive OFAT sweep (zero API calls) with DB persistence.
  --mode llm                  Runs real Gemini OFAT sweep (requires explicit --confirm-api and enforces --max-api-calls).
  --mode export-human-sample  Exports reproducible blind human-validation worksheet from existing Gemini pilot/DB results.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings
from app.core.evaluation.human_validation import (
    export_human_annotation_template,
    select_stratified_validation_samples,
)
from app.core.evaluation.llm_judge import (
    FileJudgeCache,
    JudgeConfig,
    LLMJudgeEvaluator,
    create_judge_adapter,
    detect_available_real_providers,
)
from app.core.experiments.ofat_runner import (
    DEFAULT_ALT_EMBEDDING_MODEL,
    build_ofat_experiment_matrix,
    estimate_ofat_api_budget,
    run_ofat_end_to_end_suite,
    run_retrieval_only_ofat_sweep,
    select_ofat_questions,
)
from app.core.generation.extractive import ExtractiveBaselineGenerator
from app.core.generation.llm_generator import LLMGenerationConfig, LLMGenerator
from app.db.database import SessionLocal

REGISTRY_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "ofat_experiment_registry.json"
BUDGET_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "ofat_api_budget_estimate.json"
RETRIEVAL_ONLY_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "ofat_retrieval_only_corrected.json"
HUMAN_SAMPLE_JSON_PATH = settings.DATA_PROCESSED_DIR / "ofat_human_validation_template.json"
HUMAN_SAMPLE_CSV_PATH = settings.DATA_PROCESSED_DIR / "ofat_human_validation_template.csv"


def _load_real_generated_records_for_human_sample(experiment_id: str | None = "exp_pilot_gemini_20_v1") -> List[Dict[str, Any]]:
    """Loads actual generated RAG answers from DB for blind human validation."""
    from scripts.evaluate_faithfulness import load_candidates_from_db

    records = load_candidates_from_db(experiment_id=experiment_id)
    if records:
        return records
    return load_candidates_from_db()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 5.1 OFAT Controlled Experiment Runner")
    parser.add_argument(
        "--mode",
        choices=["plan-budget", "retrieval-only", "extractive", "llm", "export-human-sample"],
        default="plan-budget",
    )
    parser.add_argument("--question-count", type=int, default=20, help="20, 50, 100, or 606 for full corpus")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--alt-embedding", default=DEFAULT_ALT_EMBEDDING_MODEL)
    parser.add_argument("--llm-model", default="gemini-3.5-flash-lite")
    parser.add_argument("--judge-samples-per-config", type=int, default=5)
    parser.add_argument("--interval", type=float, default=2.5, help="API pacing seconds")
    parser.add_argument("--max-api-calls", type=int, default=250, help="Hard safety cap for live API calls")
    parser.add_argument("--confirm-api", action="store_true", help="Required for --mode llm")
    parser.add_argument("--human-sample-size", type=int, default=20)
    args = parser.parse_args()

    db = SessionLocal()
    try:
        q_count = None if args.question_count >= 606 else args.question_count

        if args.mode == "plan-budget":
            qids = select_ofat_questions(db, question_count=q_count, seed=args.seed)
            matrix = build_ofat_experiment_matrix(
                alt_embedding_model=args.alt_embedding,
                generator_mode="llm_rag",
                generator_model=args.llm_model,
                question_count=len(qids),
                include_dense_for_exp_d=True,
            )
            budget = estimate_ofat_api_budget(
                db=db,
                matrix=matrix,
                question_ids=qids,
                judge_samples_per_config=args.judge_samples_per_config,
            )
            # Also report scaling budgets for 50, 100, 606
            scaling = {}
            for sc_n in (20, 50, 100, 606):
                sc_qids = select_ofat_questions(db, question_count=(None if sc_n == 606 else sc_n), seed=args.seed)
                sc_mat = build_ofat_experiment_matrix(
                    alt_embedding_model=args.alt_embedding,
                    generator_mode="llm_rag",
                    generator_model=args.llm_model,
                    question_count=len(sc_qids),
                    include_dense_for_exp_d=True,
                )
                scaling[f"n_{sc_n}"] = estimate_ofat_api_budget(
                    db=db,
                    matrix=sc_mat,
                    question_ids=sc_qids,
                    judge_samples_per_config=args.judge_samples_per_config,
                )

            registry_payload = {
                "baseline_config_id": matrix["baseline_config_id"],
                "raw_cell_count": matrix["raw_cell_count"],
                "unique_config_count": matrix["unique_config_count"],
                "groups": matrix["groups"],
                "unique_configs": [c.model_dump() for c in matrix["unique_configs"]],
                "question_ids_n20_seed42": select_ofat_questions(db, question_count=20, seed=42),
            }
            with open(REGISTRY_OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(registry_payload, f, indent=2)

            budget_payload = {
                "active_target": budget,
                "scaling_projections": {
                    k: {
                        "cohort_size": v["cohort_size"],
                        "unique_configurations": v["unique_configurations"],
                        "reusable_completed_generations": v["reusable_completed_generations"],
                        "pending_generation_api_calls": v["pending_generation_api_calls"],
                        "pending_judge_api_calls": v["pending_judge_api_calls"],
                        "total_pending_api_calls": v["total_pending_api_calls"],
                        "estimated_tokens": v["estimated_tokens"],
                    }
                    for k, v in scaling.items()
                },
            }
            with open(BUDGET_OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(budget_payload, f, indent=2)

            print("Saved OFAT registry and budget estimate:")
            print(json.dumps(budget_payload, indent=2))
            return

        if args.mode == "retrieval-only":
            matrix = build_ofat_experiment_matrix(
                alt_embedding_model=args.alt_embedding,
                generator_mode="retrieval_only",
                generator_model="none",
                question_count=606,
                include_dense_for_exp_d=True,
            )
            qids_20 = select_ofat_questions(db, question_count=20, seed=42)
            qids_full = select_ofat_questions(db, question_count=None, seed=42)

            print("Running OFAT Retrieval-Only Sweep on N=20 cohort (seed=42)...")
            res_20 = run_retrieval_only_ofat_sweep(db, matrix, qids_20, cohort_label="pilot_20_seed42")
            print("Running OFAT Retrieval-Only Sweep on Full Corpus (N=606)...")
            res_606 = run_retrieval_only_ofat_sweep(db, matrix, qids_full, cohort_label="full_corpus_606")

            payload = {
                "experiment_matrix": {
                    "baseline_config_id": matrix["baseline_config_id"],
                    "unique_config_count": matrix["unique_config_count"],
                    "groups": matrix["groups"],
                    "unique_configs": [c.model_dump() for c in matrix["unique_configs"]],
                },
                "pilot_20_cohort": res_20,
                "full_corpus_606": res_606,
                "limitations": [
                    "Retrieval-only evaluation scores passage retrieval (Recall@K, Hit@K, MRR) and packed context size; answer EM/F1 and LLM faithfulness require generation.",
                    f"Experiment D alternative embedding ({args.alt_embedding}) is indexed for section_aware chunking in an isolated directory without modifying original FAISS indices.",
                ],
            }
            with open(RETRIEVAL_ONLY_OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            print(f"Saved retrieval-only OFAT results to: {RETRIEVAL_ONLY_OUTPUT_PATH}")
            return

        if args.mode == "extractive":
            qids = select_ofat_questions(db, question_count=q_count, seed=args.seed)
            matrix = build_ofat_experiment_matrix(
                alt_embedding_model=args.alt_embedding,
                generator_mode="extractive_baseline",
                generator_model="lexical_sentence_extractive_v1",
                question_count=len(qids),
                include_dense_for_exp_d=True,
            )
            res = run_ofat_end_to_end_suite(
                db=db,
                matrix=matrix,
                question_ids=qids,
                generator_factory=lambda _entry: ExtractiveBaselineGenerator(),
                output_dir=settings.DATA_PROCESSED_DIR / "ofat_extractive_runs",
                run_real_judge=False,
            )
            out_path = settings.DATA_PROCESSED_DIR / f"ofat_extractive_results_n{len(qids)}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"Saved offline extractive OFAT results to: {out_path}")
            return

        if args.mode == "llm":
            if not args.confirm_api:
                raise RuntimeError("Refusing live LLM OFAT sweep without explicit --confirm-api flag.")
            providers = detect_available_real_providers()
            if not providers["gemini"]["configured"]:
                raise RuntimeError("GEMINI_API_KEY is required for Gemini OFAT sweep.")

            qids = select_ofat_questions(db, question_count=q_count, seed=args.seed)
            matrix = build_ofat_experiment_matrix(
                alt_embedding_model=args.alt_embedding,
                generator_mode="llm_rag",
                generator_model=args.llm_model,
                question_count=len(qids),
                include_dense_for_exp_d=True,
            )
            budget = estimate_ofat_api_budget(
                db, matrix, qids, judge_samples_per_config=args.judge_samples_per_config
            )
            if budget["pending_generation_api_calls"] > args.max_api_calls:
                raise RuntimeError(
                    f"Estimated {budget['pending_generation_api_calls']} generation calls exceeds "
                    f"--max-api-calls={args.max_api_calls}. Increase cap after budget approval."
                )

            def _make_llm(entry):
                return LLMGenerator(
                    config=LLMGenerationConfig(
                        provider="gemini",
                        model=entry.generator_model,
                        temperature=entry.temperature,
                        max_output_tokens=1024,
                        min_request_interval_seconds=args.interval,
                        backoff_base_seconds=5.0,
                        max_retries=3,
                    )
                )

            res = run_ofat_end_to_end_suite(
                db=db,
                matrix=matrix,
                question_ids=qids,
                generator_factory=_make_llm,
                output_dir=settings.DATA_PROCESSED_DIR / "ofat_llm_runs",
                run_real_judge=False,
            )
            out_path = settings.DATA_PROCESSED_DIR / f"ofat_llm_results_n{len(qids)}.json"
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(res, f, indent=2)
            print(f"Saved LLM OFAT results to: {out_path}")
            return

        if args.mode == "export-human-sample":
            candidates = _load_real_generated_records_for_human_sample()
            if not candidates:
                raise RuntimeError("No generated answers found in DB to export human validation sample.")
            blind = select_stratified_validation_samples(
                candidates=candidates,
                sample_size=args.human_sample_size,
                seed=args.seed,
            )
            export_human_annotation_template(
                blind_samples=blind,
                json_output_path=HUMAN_SAMPLE_JSON_PATH,
                csv_output_path=HUMAN_SAMPLE_CSV_PATH,
                seed=args.seed,
            )
            print(f"Exported {len(blind)} blind human-validation samples to:")
            print(" -", HUMAN_SAMPLE_JSON_PATH)
            print(" -", HUMAN_SAMPLE_CSV_PATH)
    finally:
        db.close()


if __name__ == "__main__":
    main()
