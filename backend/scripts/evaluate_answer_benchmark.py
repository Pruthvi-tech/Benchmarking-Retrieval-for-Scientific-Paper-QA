"""Extractive Answer Evaluation Benchmark Runner.

This script executes Step 4.2 answer evaluation across the frozen QASPER benchmark:
1. Loads all 606 questions and 1,061 annotator ground truths from SQLite in READ-ONLY mode.
2. Implements Max-Over-Annotators aggregation for multi-annotator questions.
3. Evaluates:
   - Human Inter-Annotator Agreement (Human Performance Ceiling on 446 multi-annotator questions).
   - Extractive Oracle Reader Ceiling (Upper bound using gold answer spans).
   - Heuristic Baselines: Always-Unanswerable, Always-Yes, and Always-No.
4. Reports breakdowns across all four QASPER answer categories:
   - Extractive (381 questions)
   - Abstractive (112 questions)
   - Yes/No (74 questions)
   - Unanswerable (39 questions)
5. Saves all results to backend/data/processed/answer_benchmark_matrix.json.

ALL database operations are strictly READ-ONLY.
Step 4.1 files and benchmark assets remain 100% frozen and untouched.
"""

import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Path setup
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import text
from app.db.database import SessionLocal
from app.core.evaluation.answer_metrics import (
    aggregate_answer_metrics,
    compute_exact_match,
    compute_token_f1,
    evaluate_answer_multi_annotator,
    normalize_answer,
)

OUTPUT_MATRIX_PATH = BACKEND_ROOT / "data" / "processed" / "answer_benchmark_matrix.json"


def get_primary_answer_type(ann_list: List[Dict[str, Any]]) -> str:
    """Assigns the primary category for a question based on its annotator types.
    
    Priority: extractive > abstractive > yes_no > unanswerable
    """
    types = [gt["answer_type"] for gt in ann_list]
    if "extractive" in types:
        return "extractive"
    if "abstractive" in types:
        return "abstractive"
    if "yes_no" in types:
        return "yes_no"
    return "unanswerable"


def load_qa_dataset(db) -> Dict[str, Any]:
    """Loads all 606 questions and 1,061 ground-truth annotations from SQLite."""
    print("Loading benchmark questions and annotations from database (READ-ONLY)...")
    q_rows = db.execute(text("SELECT question_id, paper_id, question_text FROM questions")).fetchall()
    all_questions = {r[0]: {"paper_id": r[1], "question_text": r[2]} for r in q_rows}

    gt_rows = db.execute(text("""
        SELECT question_id, answer_id, reference_answer, answer_type, is_answerable
        FROM ground_truths
    """)).fetchall()

    annotations_by_q: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for qid, aid, ref_ans, atype, is_ans in gt_rows:
        annotations_by_q[qid].append({
            "answer_id": aid,
            "reference_answer": ref_ans or "",
            "answer_type": atype or "extractive",
            "is_answerable": bool(is_ans),
        })

    primary_type_by_q = {
        qid: get_primary_answer_type(ann_list)
        for qid, ann_list in annotations_by_q.items()
    }

    type_counts = Counter(primary_type_by_q.values())

    print(f"Loaded {len(all_questions)} questions and {len(gt_rows)} total annotations.")
    print(f"Primary answer type breakdown:")
    for t_name, cnt in sorted(type_counts.items(), key=lambda x: -x[1]):
        pct = cnt / len(all_questions) * 100
        print(f"  • {t_name:<14}: {cnt:3d} ({pct:5.2f}%)")

    return {
        "questions": all_questions,
        "annotations_by_q": annotations_by_q,
        "primary_type_by_q": primary_type_by_q,
        "type_counts": dict(type_counts),
    }


def evaluate_human_inter_annotator_agreement(
    annotations_by_q: Dict[str, List[Dict[str, Any]]],
    primary_type_by_q: Dict[str, str],
) -> Dict[str, Any]:
    """Evaluates human inter-annotator agreement on all multi-annotator questions (N = 446).
    
    Leave-one-out evaluation:
    - Annotator 0 is treated as the human prediction.
    - Annotator 1 (and 2 if present) are treated as human reference answers.
    - Evaluated using Max-Over-Annotators against the remaining references.
    """
    evaluations = []
    per_question_log = []

    for qid, ann_list in sorted(annotations_by_q.items()):
        if len(ann_list) < 2:
            continue

        human_pred = ann_list[0]["reference_answer"]
        human_refs = ann_list[1:]
        ptype = primary_type_by_q[qid]

        eval_res = evaluate_answer_multi_annotator(human_pred, human_refs)
        eval_res["question_id"] = qid
        eval_res["primary_answer_type"] = ptype

        evaluations.append(eval_res)
        per_question_log.append({
            "question_id": qid,
            "primary_answer_type": ptype,
            "human_prediction": human_pred,
            "human_references": [r["reference_answer"] for r in human_refs],
            "exact_match": eval_res["exact_match"],
            "f1": eval_res["f1"],
            "precision": eval_res["precision"],
            "recall": eval_res["recall"],
            "best_annotator_index": eval_res["best_annotator_index"],
        })

    summary = aggregate_answer_metrics(evaluations)
    summary["per_question_log"] = per_question_log
    return summary


def evaluate_oracle_extractive_reader(
    annotations_by_q: Dict[str, List[Dict[str, Any]]],
    primary_type_by_q: Dict[str, str],
) -> Dict[str, Any]:
    """Evaluates an Oracle Extractive Reader across all answerable questions.
    
    The Oracle uses the first annotator's exact extractive span as the prediction,
    and evaluates against all annotators via Max-Over-Annotators.
    """
    evaluations = []
    per_question_log = []

    for qid, ann_list in sorted(annotations_by_q.items()):
        ptype = primary_type_by_q[qid]
        # Oracle prediction is annotator 0's answer
        oracle_pred = ann_list[0]["reference_answer"]

        eval_res = evaluate_answer_multi_annotator(oracle_pred, ann_list)
        eval_res["question_id"] = qid
        eval_res["primary_answer_type"] = ptype

        evaluations.append(eval_res)
        per_question_log.append({
            "question_id": qid,
            "primary_answer_type": ptype,
            "oracle_prediction": oracle_pred,
            "exact_match": eval_res["exact_match"],
            "f1": eval_res["f1"],
        })

    summary = aggregate_answer_metrics(evaluations)
    summary["per_question_log"] = per_question_log
    return summary


def evaluate_heuristic_baselines(
    annotations_by_q: Dict[str, List[Dict[str, Any]]],
    primary_type_by_q: Dict[str, str],
) -> Dict[str, Any]:
    """Evaluates heuristic baselines (Always-Unanswerable, Always-Yes, Always-No)."""
    # 1. Always-Unanswerable Baseline across all 606 questions
    unans_evals = []
    for qid, ann_list in sorted(annotations_by_q.items()):
        ptype = primary_type_by_q[qid]
        res = evaluate_answer_multi_annotator("Unanswerable", ann_list)
        res["primary_answer_type"] = ptype
        unans_evals.append(res)
    unans_summary = aggregate_answer_metrics(unans_evals)

    # 2. Always-Yes Baseline across 74 Yes/No questions
    yes_evals = []
    no_evals = []
    for qid, ann_list in sorted(annotations_by_q.items()):
        if primary_type_by_q[qid] != "yes_no":
            continue
        res_yes = evaluate_answer_multi_annotator("Yes", ann_list)
        res_yes["primary_answer_type"] = "yes_no"
        yes_evals.append(res_yes)

        res_no = evaluate_answer_multi_annotator("No", ann_list)
        res_no["primary_answer_type"] = "yes_no"
        no_evals.append(res_no)

    yes_summary = aggregate_answer_metrics(yes_evals)
    no_summary = aggregate_answer_metrics(no_evals)

    return {
        "always_unanswerable": unans_summary,
        "always_yes_on_yes_no": yes_summary,
        "always_no_on_yes_no": no_summary,
    }


def main():
    print("=" * 70)
    print("STEP 4.2 — EXTRACTIVE ANSWER EVALUATION BENCHMARK")
    print("Benchmarking Answer Accuracy & Human Agreement across QASPER 175")
    print("=" * 70)

    db = SessionLocal()
    try:
        data = load_qa_dataset(db)
        annotations_by_q = data["annotations_by_q"]
        primary_type_by_q = data["primary_type_by_q"]
        type_counts = data["type_counts"]

        # ---------------------------------------------------------------------
        # BENCHMARK 1: Human Inter-Annotator Agreement Ceiling (N = 446)
        # ---------------------------------------------------------------------
        print("\n" + "=" * 70)
        print("RUNNING BENCHMARK 1: Human Inter-Annotator Agreement Ceiling (N = 446)")
        print("=" * 70)
        human_agreement = evaluate_human_inter_annotator_agreement(
            annotations_by_q=annotations_by_q,
            primary_type_by_q=primary_type_by_q,
        )

        # ---------------------------------------------------------------------
        # BENCHMARK 2: Extractive Oracle Reader Upper Bound (N = 606)
        # ---------------------------------------------------------------------
        print("\n" + "=" * 70)
        print("RUNNING BENCHMARK 2: Oracle Reader Upper Bound (N = 606)")
        print("=" * 70)
        oracle_eval = evaluate_oracle_extractive_reader(
            annotations_by_q=annotations_by_q,
            primary_type_by_q=primary_type_by_q,
        )

        # ---------------------------------------------------------------------
        # BENCHMARK 3: Heuristic & Majority-Class Baselines
        # ---------------------------------------------------------------------
        print("\n" + "=" * 70)
        print("RUNNING BENCHMARK 3: Heuristic Baselines")
        print("=" * 70)
        baselines = evaluate_heuristic_baselines(
            annotations_by_q=annotations_by_q,
            primary_type_by_q=primary_type_by_q,
        )

        # ---------------------------------------------------------------------
        # SAVE STRUCTURED ARTIFACT
        # ---------------------------------------------------------------------
        output_payload = {
            "metadata": {
                "step": "Step 4.2 — Extractive Answer Evaluation",
                "dataset": "QASPER 175-Paper Frozen Benchmark",
                "normalization": "Standard QASPER/SQuAD (lowercase, strip punctuation, remove articles a/an/the, collapse whitespace)",
                "multi_annotator_aggregation": "Max-Over-Annotators (evaluates independently per annotator, selects maximum F1)",
                "unanswerable_policy": "Hit (1.0 EM/F1) if both prediction and reference signal unanswerable; 0.0 otherwise",
                "yes_no_policy": "Normalized to 'yes' or 'no', matching polarities yield 1.0 EM/F1; mismatches yield 0.0",
                "total_questions": len(data["questions"]),
                "total_annotations": sum(len(ann) for ann in annotations_by_q.values()),
                "multi_annotator_questions_count": human_agreement["total_questions"],
                "question_counts_by_primary_type": type_counts,
            },
            "benchmarks": {
                "human_inter_annotator_agreement": {
                    "description": "Human ceiling performance: evaluates Annotator 0 against Annotators 1..N on multi-annotator questions",
                    "overall": human_agreement["overall"],
                    "by_answer_type": human_agreement["by_answer_type"],
                    "per_question_log": human_agreement["per_question_log"],
                },
                "oracle_reader_upper_bound": {
                    "description": "Theoretical ceiling: evaluates first annotator's exact gold span against all annotators",
                    "overall": oracle_eval["overall"],
                    "by_answer_type": oracle_eval["by_answer_type"],
                },
                "heuristic_baselines": {
                    "always_unanswerable": baselines["always_unanswerable"]["overall"],
                    "always_yes_on_yes_no": baselines["always_yes_on_yes_no"]["overall"],
                    "always_no_on_yes_no": baselines["always_no_on_yes_no"]["overall"],
                },
            },
        }

        with open(OUTPUT_MATRIX_PATH, "w", encoding="utf-8") as f:
            json.dump(output_payload, f, indent=2, ensure_ascii=False)

        print("\n" + "=" * 70)
        print(f"[SUCCESS] Answer evaluation benchmark matrix saved to:\n  {OUTPUT_MATRIX_PATH}")
        print("=" * 70)

        # ---------------------------------------------------------------------
        # PRINT CONSOLIDATED ACADEMIC TABLES
        # ---------------------------------------------------------------------
        print("\n" + "=" * 85)
        print("TABLE 1: HUMAN INTER-ANNOTATOR AGREEMENT (HUMAN CEILING BENCHMARK, N = 446)")
        print("Leave-One-Out Evaluation (Annotator 0 vs. Annotator 1+) | Max-Over-Annotators")
        print("=" * 85)
        print(f"{'Answer Category':<16} | {'Count':>6} | {'% of Total':>10} | {'Mean EM':>9} | {'Mean F1':>9} | {'Precision':>9} | {'Recall':>9}")
        print("-" * 85)
        for atype, stats in human_agreement["by_answer_type"].items():
            cnt = stats["question_count"]
            pct = stats["percentage_of_total"]
            em = stats["mean_em"]
            f1 = stats["mean_f1"]
            pr = stats["mean_precision"]
            rc = stats["mean_recall"]
            print(f"{atype:<16} | {cnt:>6d} | {pct:>9.2f}% | {em:>9.4f} | {f1:>9.4f} | {pr:>9.4f} | {rc:>9.4f}")
        print("-" * 85)
        ov = human_agreement["overall"]
        print(f"{'OVERALL CEILING':<16} | {human_agreement['total_questions']:>6d} | {'100.00%':>10} | {ov['mean_em']:>9.4f} | {ov['mean_f1']:>9.4f} | {ov['mean_precision']:>9.4f} | {ov['mean_recall']:>9.4f}")
        print("=" * 85)

        print("\n" + "=" * 85)
        print("TABLE 2: HEURISTIC BASELINES COMPARISON ACROSS QASPER BENCHMARK")
        print("=" * 85)
        print(f"{'Baseline Model':<28} | {'Evaluated Cohort':<18} | {'Count':>6} | {'Mean EM':>9} | {'Mean F1':>9}")
        print("-" * 85)
        print(f"{'Always-Unanswerable':<28} | {'All Questions':<18} | {606:>6d} | {baselines['always_unanswerable']['overall']['mean_em']:>9.4f} | {baselines['always_unanswerable']['overall']['mean_f1']:>9.4f}")
        print(f"{'Always-Yes':<28} | {'Yes/No Questions':<18} | {74:>6d} | {baselines['always_yes_on_yes_no']['overall']['mean_em']:>9.4f} | {baselines['always_yes_on_yes_no']['overall']['mean_f1']:>9.4f}")
        print(f"{'Always-No':<28} | {'Yes/No Questions':<18} | {74:>6d} | {baselines['always_no_on_yes_no']['overall']['mean_em']:>9.4f} | {baselines['always_no_on_yes_no']['overall']['mean_f1']:>9.4f}")
        print(f"{'Extractive Oracle Reader':<28} | {'All Questions':<18} | {606:>6d} | {oracle_eval['overall']['mean_em']:>9.4f} | {oracle_eval['overall']['mean_f1']:>9.4f}")
        print("=" * 85)

    finally:
        db.close()


if __name__ == "__main__":
    main()
