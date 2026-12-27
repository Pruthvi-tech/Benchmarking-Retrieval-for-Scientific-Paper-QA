"""CLI evaluation runner for Step 4.3: LLM-as-a-Judge Faithfulness & Human Validation.

Modes:
  --mode check-status          Inspects DB for generated RAG answers and checks LLM credentials (no API calls).
  --mode dry-run               Executes synthetic pipeline verification using MockJudgeAdapter (tagged mock).
  --mode evaluate-real         Runs real LLM-as-a-Judge evaluation on RAG-generated answers (with cost cap).
  --mode export-human-template Exports strictly blind human validation JSON & CSV worksheets.
  --mode compute-agreement     Computes Cohen's Kappa, confusion matrix, and disagreement report.

Never substitutes QASPER reference answers as RAG-generated outputs.
All frozen Step 4.1 / Step 4.2 artifacts remain strictly untouched.
"""

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings
from app.core.evaluation.faithfulness_metrics import (
    EvidencePassage,
    FaithfulnessEvalRequest,
    FaithfulnessEvalResult,
    aggregate_faithfulness_results,
)
from app.core.evaluation.human_validation import (
    compute_human_llm_agreement,
    export_human_annotation_template,
    load_human_annotations,
    save_human_validation_records_to_db,
    select_stratified_validation_samples,
)
from app.core.evaluation.llm_judge import (
    FileJudgeCache,
    JUDGE_PROMPT_VERSION,
    JudgeConfig,
    LLMJudgeEvaluator,
    MockJudgeAdapter,
    create_judge_adapter,
    detect_available_real_providers,
)
from app.db.database import SessionLocal
from app.db.models import Chunk, Experiment, ExperimentResult, HumanValidationSample, Question

STATUS_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "faithfulness_evaluation_status.json"
DRY_RUN_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "faithfulness_dry_run_matrix.json"
REAL_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "faithfulness_benchmark_matrix.json"
TEMPLATE_JSON_PATH = settings.DATA_PROCESSED_DIR / "human_validation_template.json"
TEMPLATE_CSV_PATH = settings.DATA_PROCESSED_DIR / "human_validation_template.csv"
AGREEMENT_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "human_llm_agreement_report.json"


def check_system_status() -> Dict[str, Any]:
    """Checks database for generated RAG answers and verifies LLM judge provider credentials."""
    db = SessionLocal()
    try:
        exp_count = db.query(Experiment).count()
        res_with_answers = (
            db.query(ExperimentResult)
            .filter(ExperimentResult.generated_answer.isnot(None))
            .count()
        )
        human_val_count = db.query(HumanValidationSample).count()
    finally:
        db.close()

    providers = detect_available_real_providers()
    blockers: List[str] = []
    if res_with_answers == 0:
        blockers.append(
            "No RAG-generated answers found in database table 'experiment_results' (Step 4.4 prerequisite)."
        )
    if not providers["any_real_provider_ready"]:
        blockers.append(
            "No real LLM API key or local endpoint configured "
            "(set GEMINI_API_KEY, GROQ_API_KEY, or OPENAI_API_KEY/JUDGE_BASE_URL)."
        )

    status = {
        "step": "Step 4.3 — LLM-as-a-Judge Faithfulness & Human Validation",
        "prompt_version": JUDGE_PROMPT_VERSION,
        "database_state": {
            "experiments_count": exp_count,
            "experiment_results_with_generated_answers": res_with_answers,
            "human_validation_samples_count": human_val_count,
        },
        "llm_providers": providers,
        "ready_for_real_judge_execution": (res_with_answers > 0 and providers["any_real_provider_ready"]),
        "blockers": blockers,
    }

    STATUS_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(STATUS_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(status, f, indent=2)

    return status


def load_candidates_from_db(experiment_id: Optional[str] = None) -> List[Dict[str, Any]]:
    """Loads actual RAG-generated ExperimentResult records from SQLite (never reference answers)."""
    db = SessionLocal()
    try:
        query = db.query(ExperimentResult).filter(ExperimentResult.generated_answer.isnot(None))
        if experiment_id:
            query = query.filter(ExperimentResult.experiment_id == experiment_id)
        rows = query.all()
        if not rows:
            return []

        q_map = {q.question_id: q for q in db.query(Question).all()}
        exp_map = {e.experiment_id: e for e in db.query(Experiment).all()}
        chunk_map = {c.chunk_id: c for c in db.query(Chunk).all()}

        records: List[Dict[str, Any]] = []
        for row in rows:
            q_obj = q_map.get(row.question_id)
            exp_obj = exp_map.get(row.experiment_id)
            chunk_ids = json.loads(row.retrieved_chunk_ids_json) if row.retrieved_chunk_ids_json else []
            passages = []
            for rank, cid in enumerate(chunk_ids, start=1):
                c_obj = chunk_map.get(cid)
                if c_obj is not None:
                    passages.append({
                        "chunk_id": c_obj.chunk_id,
                        "paper_id": c_obj.paper_id,
                        "content": c_obj.content,
                        "section_title": c_obj.section_title,
                        "rank": rank,
                    })

            records.append({
                "result_id": row.result_id,
                "experiment_id": row.experiment_id,
                "question_id": row.question_id,
                "paper_id": q_obj.paper_id if q_obj else None,
                "question_type": q_obj.question_type if q_obj else "unknown",
                "question_text": q_obj.question_text if q_obj else "",
                "generated_answer": row.generated_answer,
                "chunk_ids": chunk_ids,
                "retrieved_passages": passages,
                "chunking_strategy": exp_obj.chunking_strategy if exp_obj else "unknown",
                "retrieval_method": exp_obj.retrieval_method if exp_obj else "unknown",
                "retrieval_config": {
                    "experiment_id": row.experiment_id,
                    "chunking_strategy": exp_obj.chunking_strategy if exp_obj else "unknown",
                    "retrieval_method": exp_obj.retrieval_method if exp_obj else "unknown",
                    "top_k": exp_obj.top_k if exp_obj else len(chunk_ids),
                    "generator_model": exp_obj.generator_model if exp_obj else "unknown",
                },
            })
        return records
    finally:
        db.close()


def load_candidates_from_file(input_path: Path) -> List[Dict[str, Any]]:
    """Loads RAG-generated answers from a JSON file, guarding against reference answers."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data["records"] if isinstance(data, dict) and "records" in data else data
    if not isinstance(items, list):
        raise ValueError("Input JSON must contain a list of records or {'records': [...]}.")
    for item in items:
        if item.get("is_reference_answer") or item.get("source_type") == "qasper_reference":
            raise ValueError(
                "Refusing evaluation: QASPER reference answers cannot be substituted for RAG outputs."
            )
    return items


def build_eval_request(record: Dict[str, Any]) -> FaithfulnessEvalRequest:
    passages = [
        p if isinstance(p, EvidencePassage) else EvidencePassage(**p)
        for p in record.get("retrieved_passages", [])
    ]
    return FaithfulnessEvalRequest(
        question_id=record["question_id"],
        question_text=record["question_text"],
        generated_answer=record.get("generated_answer"),
        retrieved_passages=passages,
        paper_id=record.get("paper_id"),
        chunk_ids=record.get("chunk_ids", [p.chunk_id for p in passages]),
        retrieval_config=record.get("retrieval_config", {}),
    )


def run_dry_run() -> Dict[str, Any]:
    """Runs an offline mock dry-run on explicit synthetic fixtures (tagged mode='mock')."""
    synthetic_cases = [
        {
            "question_id": "synthetic_faithful_01",
            "paper_id": "synthetic_paper_1",
            "question_text": "What optimizer and learning rate were used to train the model?",
            "generated_answer": "The model was trained with AdamW using a learning rate of 2e-5.",
            "retrieved_passages": [
                {
                    "chunk_id": "syn_c1",
                    "paper_id": "synthetic_paper_1",
                    "section_title": "Training Setup",
                    "content": "We optimize all parameters with AdamW and a fixed learning rate of 2e-5.",
                    "rank": 1,
                }
            ],
            "retrieval_config": {"chunking_strategy": "section_aware", "retrieval_method": "hybrid"},
        },
        {
            "question_id": "synthetic_empty_02",
            "paper_id": "synthetic_paper_1",
            "question_text": "How many epochs were used?",
            "generated_answer": "   ",
            "retrieved_passages": [
                {
                    "chunk_id": "syn_c2",
                    "paper_id": "synthetic_paper_1",
                    "section_title": "Training Setup",
                    "content": "Training ran for 10 epochs on 4 GPUs.",
                    "rank": 1,
                }
            ],
            "retrieval_config": {"chunking_strategy": "fixed", "retrieval_method": "bm25"},
        },
        {
            "question_id": "synthetic_abstention_03",
            "paper_id": "synthetic_paper_1",
            "question_text": "What hardware vendor manufactured the cluster?",
            "generated_answer": "The question cannot be answered from the provided evidence.",
            "retrieved_passages": [],
            "retrieval_config": {"chunking_strategy": "semantic", "retrieval_method": "dense"},
        },
    ]

    def _mock_responder(_sys: str, user_prompt: str, _cfg: JudgeConfig) -> str:
        if "AdamW" in user_prompt:
            return json.dumps({
                "faithfulness_verdict": "FAITHFUL",
                "relevance_score": 1.0,
                "supported_claims": ["Model trained with AdamW", "Learning rate 2e-5"],
                "unsupported_claims": [],
                "supporting_evidence_ids": ["syn_c1"],
                "brief_justification": "Directly supported by passage syn_c1.",
            })
        return json.dumps({
            "faithfulness_verdict": "UNFAITHFUL",
            "relevance_score": 0.0,
            "supported_claims": [],
            "unsupported_claims": ["Unverified mock input"],
            "supporting_evidence_ids": [],
            "brief_justification": "Mock fallback output.",
        })

    config = JudgeConfig(provider="mock", model="mock-dry-run-judge", use_cache=False, min_request_interval_seconds=0.0)
    evaluator = LLMJudgeEvaluator(adapter=MockJudgeAdapter(_mock_responder), config=config, cache=None)
    results = [evaluator.evaluate(build_eval_request(c)) for c in synthetic_cases]
    summary = aggregate_faithfulness_results(results, allow_mixed_modes=True)

    payload = {
        "warning": "SYNTHETIC DRY-RUN ONLY. Contains mock and deterministic edge-rule results; NOT real RAG or LLM benchmark data.",
        "config": config.model_dump(),
        "summary": summary,
        "results": [r.model_dump() for r in results],
    }
    DRY_RUN_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(DRY_RUN_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def run_real_evaluation(
    provider: str,
    model: Optional[str],
    input_file: Optional[Path],
    experiment_id: Optional[str],
    max_samples: int,
    confirm_full: bool,
) -> Dict[str, Any]:
    """Runs real LLM-as-a-Judge evaluation on generated RAG answers with explicit cost guards."""
    if provider == "mock":
        raise ValueError("Real evaluation mode requires a real provider ('gemini', 'groq', or 'openai_compatible').")

    adapter = create_judge_adapter(provider)
    if hasattr(adapter, "is_configured") and not adapter.is_configured():
        raise RuntimeError(f"Provider '{provider}' does not have required API credentials configured.")

    records = (
        load_candidates_from_file(input_file)
        if input_file is not None
        else load_candidates_from_db(experiment_id=experiment_id)
    )
    if not records:
        raise RuntimeError(
            "No RAG-generated answers found to evaluate. Complete Step 4.4 (RAG generation) "
            "or supply --input-file with generated answers."
        )

    if len(records) > max_samples and not confirm_full:
        print(
            f"[COST GUARD] Found {len(records)} samples, capping run to --max-samples={max_samples}. "
            f"Pass --confirm-full to evaluate all {len(records)} samples."
        )
        records = records[:max_samples]

    resolved_model = model or getattr(adapter, "DEFAULT_MODEL", "default")
    config = JudgeConfig(provider=provider, model=resolved_model, use_cache=True)
    cache = FileJudgeCache()
    evaluator = LLMJudgeEvaluator(adapter=adapter, config=config, cache=cache)

    requests_list = [build_eval_request(r) for r in records]
    uncached_est = sum(
        1 for req in requests_list
        if req.non_empty_passages()
        and (req.generated_answer or "").strip() != ""
        and cache.get(cache.build_cache_key(req, config)) is None
    )
    print(f"Estimated live API calls (after cache check): {uncached_est} / {len(requests_list)} samples.")

    results = [evaluator.evaluate(req) for req in requests_list]
    summary = aggregate_faithfulness_results(results, allow_mixed_modes=True)

    payload = {
        "step": "Step 4.3 — Real LLM Faithfulness Evaluation",
        "config": config.model_dump(),
        "estimated_uncached_api_calls": uncached_est,
        "summary": summary,
        "results": [r.model_dump() for r in results],
    }
    REAL_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(REAL_OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4.3 Faithfulness & Human Validation Runner")
    parser.add_argument(
        "--mode",
        choices=["check-status", "dry-run", "evaluate-real", "export-human-template", "compute-agreement"],
        default="check-status",
    )
    parser.add_argument("--provider", default="gemini", help="gemini | groq | openai_compatible")
    parser.add_argument("--model", default=None, help="Judge model name override")
    parser.add_argument("--input-file", type=Path, default=None, help="JSON file of generated RAG records")
    parser.add_argument("--experiment-id", default=None, help="Specific DB experiment_id to evaluate")
    parser.add_argument("--max-samples", type=int, default=20, help="Safety cap for real API calls")
    parser.add_argument("--confirm-full", action="store_true", help="Allow evaluating beyond --max-samples")
    parser.add_argument("--sample-size", type=int, default=30, help="Human validation sample count")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for validation sampling")
    parser.add_argument("--human-file", type=Path, default=None, help="Completed human annotation JSON/CSV")
    parser.add_argument("--llm-file", type=Path, default=REAL_OUTPUT_PATH, help="Real LLM judge output JSON")
    parser.add_argument("--sync-db", action="store_true", help="Persist human-LLM pairs to HumanValidationSample")
    args = parser.parse_args()

    if args.mode == "check-status":
        status = check_system_status()
        print(json.dumps(status, indent=2))
        return

    if args.mode == "dry-run":
        payload = run_dry_run()
        print(json.dumps(payload["summary"], indent=2))
        print(f"Dry-run artifact written to: {DRY_RUN_OUTPUT_PATH}")
        return

    if args.mode == "evaluate-real":
        payload = run_real_evaluation(
            provider=args.provider,
            model=args.model,
            input_file=args.input_file,
            experiment_id=args.experiment_id,
            max_samples=args.max_samples,
            confirm_full=args.confirm_full,
        )
        print(json.dumps(payload["summary"], indent=2))
        print(f"Real judge matrix written to: {REAL_OUTPUT_PATH}")
        return

    if args.mode == "export-human-template":
        records = (
            load_candidates_from_file(args.input_file)
            if args.input_file is not None
            else load_candidates_from_db(experiment_id=args.experiment_id)
        )
        if not records:
            raise RuntimeError(
                "No RAG-generated answers available to sample. Complete Step 4.4 or pass --input-file."
            )
        blind_samples = select_stratified_validation_samples(
            candidates=records,
            sample_size=args.sample_size,
            seed=args.seed,
        )
        export_human_annotation_template(
            blind_samples=blind_samples,
            json_output_path=TEMPLATE_JSON_PATH,
            csv_output_path=TEMPLATE_CSV_PATH,
            seed=args.seed,
        )
        print(f"Exported {len(blind_samples)} blind human validation samples to {TEMPLATE_JSON_PATH} and {TEMPLATE_CSV_PATH}")
        return

    if args.mode == "compute-agreement":
        if args.human_file is None:
            raise ValueError("--human-file is required for compute-agreement mode.")
        if not args.llm_file.exists():
            raise FileNotFoundError(f"LLM evaluation file not found: {args.llm_file}")

        human_annotations = load_human_annotations(args.human_file)
        with open(args.llm_file, "r", encoding="utf-8") as f:
            llm_raw = json.load(f)
        llm_results = [FaithfulnessEvalResult(**item) for item in llm_raw.get("results", [])]

        agreement = compute_human_llm_agreement(human_annotations, llm_results, require_real_llm=True)
        AGREEMENT_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(AGREEMENT_OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(agreement, f, indent=2, ensure_ascii=False)

        if args.sync_db:
            db = SessionLocal()
            try:
                by_qid = {r.question_id: r for r in llm_results}
                synced = save_human_validation_records_to_db(db, human_annotations, by_qid)
                print(f"Synced {synced} verified human-LLM records to database.")
            finally:
                db.close()

        print(json.dumps(agreement, indent=2))
        print(f"Agreement report written to: {AGREEMENT_OUTPUT_PATH}")


if __name__ == "__main__":
    main()
