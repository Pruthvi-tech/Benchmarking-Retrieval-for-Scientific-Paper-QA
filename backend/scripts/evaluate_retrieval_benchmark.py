"""Comprehensive retrieval evaluation runner evaluating BM25, Dense FAISS, and Hybrid RRF

Executes across all 3 chunking strategies (Fixed, Section-Aware, Semantic)
using the 175-paper QASPER benchmark (606 questions).
"""

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.evaluation.retrieval_metrics import (
    aggregate_retrieval_metrics,
    compute_single_question_metrics,
)
from app.core.retrieval.manager import retrieval_manager
from app.db.database import SessionLocal
from app.db.models import Chunk, ChunkEvidenceMapping, GroundTruth, Paper, Question

MATRIX_REPORT_PATH = backend_dir / "data" / "processed" / "retrieval_benchmark_matrix.json"


def load_evaluation_dataset(db):
    """Pre-load questions and their gold evidence mapping dictionaries per chunking strategy."""
    print("Loading benchmark questions and evidence annotations from database...")
    questions = (
        db.query(Question.question_id, Question.paper_id, Question.question_text)
        .order_by(Question.paper_id, Question.question_id)
        .all()
    )

    # Pre-load all mappings: mappings_by_strat[strat][question_id] = {strict, broad, partial}
    strategies = ["fixed", "section_aware", "semantic"]
    mappings_by_strat: Dict[str, Dict[str, Dict[str, Set[str]]]] = {
        strat: {q.question_id: {"strict": set(), "broad": set(), "partial": set()} for q in questions}
        for strat in strategies
    }

    all_mappings = (
        db.query(
            Chunk.chunking_strategy,
            GroundTruth.question_id,
            ChunkEvidenceMapping.chunk_id,
            ChunkEvidenceMapping.is_gold_evidence,
            ChunkEvidenceMapping.match_type,
        )
        .join(Chunk, ChunkEvidenceMapping.chunk_id == Chunk.chunk_id)
        .join(GroundTruth, ChunkEvidenceMapping.answer_id == GroundTruth.answer_id)
        .all()
    )

    for strat, qid, cid, is_gold, m_type in all_mappings:
        if strat in mappings_by_strat and qid in mappings_by_strat[strat]:
            if m_type == "exact":
                mappings_by_strat[strat][qid]["strict"].add(cid)
            if is_gold:
                mappings_by_strat[strat][qid]["broad"].add(cid)
            elif m_type == "partial_overlap":
                mappings_by_strat[strat][qid]["partial"].add(cid)

    print(f"Loaded {len(questions)} questions across {len(strategies)} strategies.")
    return questions, mappings_by_strat


def evaluate_configuration(
    db,
    strategy: str,
    method: str,
    questions: list,
    strategy_mappings: dict,
    top_k: int = 10,
) -> Dict[str, Any]:
    """Evaluate one (Strategy, Retrieval Method) pair across all benchmark questions."""
    print(f"\nEvaluating: [{strategy.upper()}] + [{method.upper()}] ...")
    t0 = time.time()

    retriever = retrieval_manager.get_retriever(
        strategy=strategy,
        method=method,
        embedding_model="all-MiniLM-L6-v2",
        db=db,
    )

    question_metrics = []

    for idx, q in enumerate(questions, start=1):
        qid = q.question_id
        pid = q.paper_id
        q_text = q.question_text

        # Retrieve Top-10 candidates (paper-scoped retrieval)
        candidates = retriever.retrieve(query=q_text, top_k=top_k, paper_id=pid)
        retrieved_cids = [c.chunk_id for c in candidates]

        # Gold evidence sets for this question
        gold_info = strategy_mappings.get(qid, {"strict": set(), "broad": set(), "partial": set()})

        # Compute question metrics
        qm = compute_single_question_metrics(
            question_id=qid,
            paper_id=pid,
            retrieved_chunk_ids=retrieved_cids,
            gold_strict=gold_info["strict"],
            gold_broad=gold_info["broad"],
            partial_chunks=gold_info["partial"],
        )
        question_metrics.append(qm)

        if idx % 150 == 0 or idx == len(questions):
            print(f"  Processed {idx}/{len(questions)} questions...")

    elapsed = time.time() - t0
    aggregated = aggregate_retrieval_metrics(question_metrics)
    aggregated["strategy"] = strategy
    aggregated["retrieval_method"] = method
    aggregated["embedding_model"] = "all-MiniLM-L6-v2"
    aggregated["evaluation_time_seconds"] = round(elapsed, 2)

    return aggregated


def main():
    db = SessionLocal()
    try:
        questions, mappings_by_strat = load_evaluation_dataset(db)

        strategies = ["fixed", "section_aware", "semantic"]
        methods = ["bm25", "dense", "hybrid"]

        matrix_results = {}

        print("=" * 70)
        print("RUNNING 3x3 CONTROLLED RETRIEVAL BENCHMARK MATRIX")
        print("=" * 70)

        for strat in strategies:
            strat_maps = mappings_by_strat[strat]
            for method in methods:
                config_key = f"{strat}_{method}"
                res = evaluate_configuration(
                    db=db,
                    strategy=strat,
                    method=method,
                    questions=questions,
                    strategy_mappings=strat_maps,
                    top_k=10,
                )
                matrix_results[config_key] = res

        # Save complete matrix report
        output = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_benchmark_questions": len(questions),
            "configurations": matrix_results,
        }

        with open(MATRIX_REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2)

        print("\n" + "=" * 80)
        print("BENCHMARK MATRIX RESULTS: TIER 2 (BROAD EVIDENCE RELEVANCE >= 50%)")
        print("=" * 80)
        print(f"{'Configuration':<25} | {'R@1':<7} | {'R@3':<7} | {'R@5':<7} | {'R@10':<7} | {'MRR':<7} | {'Time':<6}")
        print("-" * 80)

        for cfg, data in matrix_results.items():
            b = data["tier2_broad_evidence_matches"]
            t = data["evaluation_time_seconds"]
            print(
                f"{cfg:<25} | {b['mean_recall_at_1']:<7.4f} | {b['mean_recall_at_3']:<7.4f} | "
                f"{b['mean_recall_at_5']:<7.4f} | {b['mean_recall_at_10']:<7.4f} | {b['mrr']:<7.4f} | {t:<6.1f}s"
            )

        print("=" * 80)
        print("\nBENCHMARK MATRIX RESULTS: TIER 1 (STRICT EXACT MATCHES ONLY)")
        print("=" * 80)
        print(f"{'Configuration':<25} | {'R@1':<7} | {'R@3':<7} | {'R@5':<7} | {'R@10':<7} | {'MRR':<7}")
        print("-" * 80)

        for cfg, data in matrix_results.items():
            s = data["tier1_strict_exact_matches"]
            print(
                f"{cfg:<25} | {s['mean_recall_at_1']:<7.4f} | {s['mean_recall_at_3']:<7.4f} | "
                f"{s['mean_recall_at_5']:<7.4f} | {s['mean_recall_at_10']:<7.4f} | {s['mrr']:<7.4f}"
            )

        print("=" * 80)
        print(f"Matrix results successfully saved to: {MATRIX_REPORT_PATH}")

    finally:
        db.close()


if __name__ == "__main__":
    main()
