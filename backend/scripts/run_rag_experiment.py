"""CLI runner for end-to-end RAG answer generation and controlled experiments (Step 4.4).

Modes:
  --mode extractive-pilot  Runs the 20-question stratified offline extractive baseline pilot,
                           persists Experiment & ExperimentResult rows in SQLite, computes
                           Step 4.1 retrieval and Step 4.2 EM/F1 metrics, and verifies
                           compatibility with the Step 4.3 Faithfulness evaluator.
  --mode run               Runs a configurable controlled experiment keeping corpus, question set,
                           and generator fixed while varying chunking strategy, retrieval method,
                           Top-K, or embedding model.
"""

import argparse
import json
from pathlib import Path
import random
import sys
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from app.config import settings
from app.core.evaluation.faithfulness_metrics import (
    EvidencePassage,
    FaithfulnessEvalRequest,
    evaluate_edge_case,
)
from app.core.evaluation.llm_judge import (
    JUDGE_PROMPT_VERSION,
    build_judge_user_prompt,
    detect_available_real_providers,
)
from app.core.generation.context_builder import ContextBuilder
from app.core.generation.extractive import ExtractiveBaselineGenerator
from app.core.generation.llm_generator import LLMGenerationConfig, LLMGenerator
from app.core.generation.rag_pipeline import (
    RAGExperimentConfig,
    RAGPipeline,
    _get_primary_answer_type,
)
from app.db.database import SessionLocal
from app.db.models import GroundTruth, Question

PILOT_OUTPUT_PATH = settings.DATA_PROCESSED_DIR / "rag_extractive_pilot_20.json"


def select_reproducible_pilot_questions(db, total_count: int = 20, seed: int = 42) -> List[str]:
    """Selects a reproducible, answer-type-diverse sample of questions from SQLite."""
    questions = db.query(Question).order_by(Question.question_id).all()
    gts = db.query(GroundTruth).all()

    ann_by_q: Dict[str, List[Dict[str, Any]]] = {}
    for gt in gts:
        ann_by_q.setdefault(gt.question_id, []).append({
            "answer_type": gt.answer_type or "extractive",
            "is_answerable": bool(gt.is_answerable),
        })

    buckets: Dict[str, List[str]] = {
        "extractive": [],
        "abstractive": [],
        "yes_no": [],
        "unanswerable": [],
    }
    for q in questions:
        ptype = _get_primary_answer_type(ann_by_q.get(q.question_id, []))
        buckets.setdefault(ptype, []).append(q.question_id)

    rng = random.Random(seed)
    for k in buckets:
        buckets[k].sort()
        rng.shuffle(buckets[k])

    # Target representation for 20 questions: 10 extractive, 4 abstractive, 3 yes_no, 3 unanswerable
    if total_count == 20:
        targets = {"extractive": 10, "abstractive": 4, "yes_no": 3, "unanswerable": 3}
    else:
        targets = {
            k: max(1, int(round(total_count * len(v) / len(questions))))
            for k, v in buckets.items()
        }

    selected: List[str] = []
    for k in ["extractive", "abstractive", "yes_no", "unanswerable"]:
        take = min(targets.get(k, 0), len(buckets[k]))
        selected.extend(buckets[k][:take])

    # Top up or trim deterministically if needed
    all_remaining = [
        qid for k in sorted(buckets.keys()) for qid in buckets[k] if qid not in set(selected)
    ]
    while len(selected) < total_count and all_remaining:
        selected.append(all_remaining.pop(0))

    return selected[:total_count]


def verify_step4_3_compatibility(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Verifies that Step 4.4 RAG outputs convert cleanly into Step 4.3 FaithfulnessEvalRequest objects."""
    converted_count = 0
    edge_triggered = 0
    judge_ready_prompts = 0

    for rec in records:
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
            generated_answer=rec.get("generated_answer"),
            retrieved_passages=passages,
            chunk_ids=[ch["chunk_id"] for ch in rec.get("retrieved_evidence_chunks", [])],
            retrieval_config={
                "chunking_strategy": rec["chunking_strategy"],
                "retrieval_method": rec["retrieval_method"],
                "top_k": rec["top_k"],
                "generation_mode": rec["generation_mode"],
            },
        )
        converted_count += 1
        edge = evaluate_edge_case(req, "unconfigured-real-judge", "none", JUDGE_PROMPT_VERSION)
        if edge is not None:
            edge_triggered += 1
        else:
            prompt = build_judge_user_prompt(req)
            if "<UNTRUSTED_EVIDENCE_DATA>" in prompt and "<UNTRUSTED_GENERATED_ANSWER>" in prompt:
                judge_ready_prompts += 1

    providers = detect_available_real_providers()
    return {
        "converted_requests_count": converted_count,
        "deterministic_edge_cases": edge_triggered,
        "llm_judge_prompt_ready_count": judge_ready_prompts,
        "real_judge_provider_configured": providers["any_real_provider_ready"],
        "real_judge_executed": False,
        "note": (
            "All generated records successfully serialize into Step 4.3 FaithfulnessEvalRequest schemas. "
            "Real LLM faithfulness judging remains pending until an API key or local endpoint is configured."
        ),
    }


def run_extractive_pilot(strategy: str = "section_aware", method: str = "hybrid", top_k: int = 5) -> Dict[str, Any]:
    """Executes the 20-question offline extractive baseline pilot."""
    db = SessionLocal()
    try:
        pilot_qids = select_reproducible_pilot_questions(db, total_count=20, seed=42)
        config = RAGExperimentConfig(
            experiment_name="Step 4.4 Offline Extractive Baseline Pilot (N=20)",
            experiment_id="exp_pilot_extractive_20_v1",
            chunking_strategy=strategy,
            retrieval_method=method,
            embedding_model=settings.DEFAULT_EMBEDDING_MODEL,
            top_k=top_k,
            max_context_tokens=1800,
            notes="20-question stratified offline extractive heuristic baseline pilot (seed=42).",
        )
        pipeline = RAGPipeline(
            generator=ExtractiveBaselineGenerator(max_sentences=2, min_score_threshold=0.15),
            context_builder=ContextBuilder(max_context_tokens=config.max_context_tokens),
        )
        artifact = pipeline.run_and_persist_experiment(
            db=db,
            config=config,
            question_ids=pilot_qids,
            retry_failed=True,
            run_real_judge=False,
            output_artifact_path=PILOT_OUTPUT_PATH,
        )

        # Verify Step 4.3 compatibility without fabricating judge calls
        records = artifact.get("records", [])
        compat = verify_step4_3_compatibility(records)
        artifact["step4_3_compatibility"] = compat
        with open(PILOT_OUTPUT_PATH, "w", encoding="utf-8") as f:
            json.dump(artifact, f, indent=2, ensure_ascii=False)

        return artifact
    finally:
        db.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Step 4.4 RAG Experiment Runner")
    parser.add_argument("--mode", choices=["extractive-pilot", "run"], default="extractive-pilot")
    parser.add_argument("--strategy", default="section_aware", choices=["fixed", "section_aware", "semantic"])
    parser.add_argument("--method", default="hybrid", choices=["bm25", "dense", "hybrid"])
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--max-context-tokens", type=int, default=1800)
    parser.add_argument("--embedding-model", default=settings.DEFAULT_EMBEDDING_MODEL)
    parser.add_argument("--generator-mode", choices=["extractive", "llm"], default="extractive")
    parser.add_argument("--provider", default="gemini", choices=["gemini", "groq", "openai_compatible"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--experiment-id", default=None)
    parser.add_argument("--experiment-name", default=None)
    parser.add_argument("--max-questions", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--confirm-api", action="store_true", help="Required before launching live LLM API generation")
    parser.add_argument("--output-file", type=Path, default=None)
    args = parser.parse_args()

    if args.mode == "extractive-pilot":
        artifact = run_extractive_pilot(strategy=args.strategy, method=args.method, top_k=args.top_k)
        print("=" * 70)
        print("STEP 4.4 OFFLINE EXTRACTIVE PILOT SUMMARY (N = 20)")
        print("=" * 70)
        print(json.dumps(artifact["summary"], indent=2))
        print("\nSTEP 4.3 COMPATIBILITY CHECK:")
        print(json.dumps(artifact["step4_3_compatibility"], indent=2))
        print(f"\nPilot output saved to: {PILOT_OUTPUT_PATH}")
        return

    if args.generator_mode == "llm" and not args.confirm_api:
        raise RuntimeError(
            "Refusing to run paid/live LLM generation without explicit --confirm-api authorization."
        )

    db = SessionLocal()
    try:
        qids = select_reproducible_pilot_questions(db, total_count=args.max_questions, seed=args.seed)
        if args.generator_mode == "extractive":
            generator = ExtractiveBaselineGenerator()
        else:
            gen_cfg = LLMGenerationConfig(
                provider=args.provider,
                model=args.model or "gemini-2.5-flash",
            )
            generator = LLMGenerator(config=gen_cfg)

        exp_name = args.experiment_name or f"RAG {args.generator_mode} ({args.strategy}/{args.method}/k={args.top_k})"
        cfg = RAGExperimentConfig(
            experiment_name=exp_name,
            experiment_id=args.experiment_id,
            chunking_strategy=args.strategy,
            retrieval_method=args.method,
            embedding_model=args.embedding_model,
            top_k=args.top_k,
            max_context_tokens=args.max_context_tokens,
        )
        out_path = args.output_file or (
            settings.DATA_PROCESSED_DIR / f"rag_{args.generator_mode}_{args.strategy}_{args.method}_k{args.top_k}.json"
        )
        pipeline = RAGPipeline(
            generator=generator,
            context_builder=ContextBuilder(max_context_tokens=args.max_context_tokens),
        )
        artifact = pipeline.run_and_persist_experiment(
            db=db,
            config=cfg,
            question_ids=qids,
            output_artifact_path=out_path,
        )
        print(json.dumps(artifact["summary"], indent=2))
        print(f"Artifact written to: {out_path}")
    finally:
        db.close()


if __name__ == "__main__":
    main()
