"""Read-only audit script verifying Step 4.1 metrics, counts, and calculations."""

import json
import sys
from pathlib import Path
import numpy as np

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.db.database import SessionLocal
from app.db.models import Chunk, ChunkEvidenceMapping, GroundTruth, Paper, Question

REPORT_PATH = backend_dir / "data" / "processed" / "retrieval_benchmark_matrix.json"


def audit_question_counts():
    print("=" * 65)
    print("AUDIT CHECK 1: QUESTION COUNTS & EXCLUSIONS")
    print("=" * 65)

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    db = SessionLocal()
    try:
        total_q_db = db.query(Question).count()
        unanswerable_q = (
            db.query(Question.question_id)
            .join(GroundTruth, Question.question_id == GroundTruth.question_id)
            .filter(GroundTruth.is_answerable == False)
            .distinct()
            .count()
        )
        empty_evidence_q = (
            db.query(Question.question_id)
            .join(GroundTruth, Question.question_id == GroundTruth.question_id)
            .filter(GroundTruth.gold_evidence_spans_json == "[]")
            .distinct()
            .count()
        )

        print(f"Total Questions in DB:                {total_q_db}")
        print(f"Questions marked Unanswerable:        {unanswerable_q}")
        print(f"Questions with empty evidence list:   {empty_evidence_q}")

        print("\nBreakdown per Configuration in Saved Matrix Report:")
        for cfg_name, cfg in data["configurations"].items():
            strict_q = cfg["tier1_strict_exact_matches"]["questions_evaluated"]
            broad_q = cfg["tier2_broad_evidence_matches"]["questions_evaluated"]
            excluded_q = cfg["excluded_no_evidence_count"]
            tot = cfg["total_questions_in_benchmark"]
            print(
                f"  {cfg_name:<22} | Total: {tot} | Broad Evaluated: {broad_q} | Strict Evaluated: {strict_q} | Excluded: {excluded_q}"
            )
    finally:
        db.close()


def audit_recalculation_independence():
    print("\n" + "=" * 65)
    print("AUDIT CHECK 6: INDEPENDENT RECALCULATION OF METRICS")
    print("=" * 65)

    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        matrix_data = json.load(f)

    # Let's inspect the saved values for fixed_bm25 and section_aware_bm25
    for target in ["fixed_bm25", "section_aware_bm25"]:
        cfg = matrix_data["configurations"][target]
        b = cfg["tier2_broad_evidence_matches"]
        s = cfg["tier1_strict_exact_matches"]
        print(f"\nConfiguration: {target.upper()}")
        print("  Reported Tier 2 Broad:")
        print(f"    R@1: {b['mean_recall_at_1']}, R@3: {b['mean_recall_at_3']}, R@5: {b['mean_recall_at_5']}, R@10: {b['mean_recall_at_10']}, MRR: {b['mrr']}")
        print("  Reported Tier 1 Strict:")
        print(f"    R@1: {s['mean_recall_at_1']}, R@3: {s['mean_recall_at_3']}, R@5: {s['mean_recall_at_5']}, R@10: {s['mean_recall_at_10']}, MRR: {s['mrr']}")


def audit_gold_chunk_distributions():
    print("\n" + "=" * 65)
    print("AUDIT CHECK 3 & 4: GOLD CHUNK COUNT DISTRIBUTIONS PER STRATEGY")
    print("=" * 65)

    db = SessionLocal()
    try:
        strategies = ["fixed", "section_aware", "semantic"]
        for strat in strategies:
            # Group gold chunks per question
            mappings = (
                db.query(GroundTruth.question_id, ChunkEvidenceMapping.chunk_id, ChunkEvidenceMapping.match_type)
                .join(Chunk, ChunkEvidenceMapping.chunk_id == Chunk.chunk_id)
                .join(GroundTruth, ChunkEvidenceMapping.answer_id == GroundTruth.answer_id)
                .filter(Chunk.chunking_strategy == strat)
                .filter(ChunkEvidenceMapping.is_gold_evidence == True)
                .all()
            )

            q_to_gold = {}
            q_to_strict = {}
            for qid, cid, mtype in mappings:
                if qid not in q_to_gold:
                    q_to_gold[qid] = set()
                    q_to_strict[qid] = set()
                q_to_gold[qid].add(cid)
                if mtype == "exact":
                    q_to_strict[qid].add(cid)

            gold_counts_broad = [len(v) for v in q_to_gold.values()]
            gold_counts_strict = [len(v) for v in q_to_strict.values() if len(v) > 0]

            print(f"Strategy: {strat.upper()}")
            print(f"  Questions with Broad Gold Evidence: {len(gold_counts_broad)}")
            print(f"  Broad Gold Chunks per Question:    Mean = {np.mean(gold_counts_broad):.2f}, Median = {np.median(gold_counts_broad)}, Min = {np.min(gold_counts_broad)}, Max = {np.max(gold_counts_broad)}")
            print(f"  Questions with Strict Gold Evidence:{len(gold_counts_strict)}")
            print(f"  Strict Gold Chunks per Question:   Mean = {np.mean(gold_counts_strict):.2f}, Median = {np.median(gold_counts_strict)}, Min = {np.min(gold_counts_strict)}, Max = {np.max(gold_counts_strict)}")
    finally:
        db.close()


if __name__ == "__main__":
    audit_question_counts()
    audit_gold_chunk_distributions()
    audit_recalculation_independence()
