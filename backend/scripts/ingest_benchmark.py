"""Idempotent ingestion script to parse and insert the 175-paper QASPER benchmark into SQLite."""

import json
import sys
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from sqlalchemy import text
from app.config import settings
from app.core.dataset.evidence_mapper import align_gold_evidence_span
from app.core.dataset.preprocessor import clean_text, extract_paper_paragraphs, parse_paper_sections
from app.db.database import Base, SessionLocal, engine, init_db
from app.db.models import GroundTruth, Paper, Question

BENCHMARK_PATH = backend_dir / "data" / "processed" / "qasper_benchmark_175.json"


def derive_reference_answer(ans_dict: dict) -> tuple[str, str, bool]:
    """Extract a canonical reference answer string and determine answer type.

    Returns:
        (reference_answer_text, answer_type, is_answerable)
    """
    if ans_dict.get("unanswerable"):
        return "Unanswerable", "unanswerable", False

    extractive_spans = ans_dict.get("extractive_spans", [])
    if extractive_spans and any(s.strip() for s in extractive_spans):
        clean_spans = [s.strip() for s in extractive_spans if s.strip()]
        return "; ".join(clean_spans), "extractive", True

    free_form = (ans_dict.get("free_form_answer") or "").strip()
    if free_form:
        return free_form, "abstractive", True

    yes_no = ans_dict.get("yes_no")
    if yes_no is not None:
        return "Yes" if yes_no else "No", "yes_no", True

    # Fallback if no text provided
    return "No answer provided", "unknown", False


def determine_question_type(answers: list) -> str:
    """Determine majority question type from its annotator answer sets."""
    types = []
    for a in answers:
        ans = a.get("answer", {})
        if ans.get("unanswerable"):
            types.append("unanswerable")
        elif ans.get("extractive_spans"):
            types.append("extractive")
        elif ans.get("free_form_answer"):
            types.append("abstractive")
        elif ans.get("yes_no") is not None:
            types.append("yes_no")
        else:
            types.append("extractive")

    if not types:
        return "extractive"
    # Majority vote
    return max(set(types), key=types.count)


def ingest_benchmark():
    print("=" * 65)
    print("QASPER BENCHMARK DATABASE INGESTION")
    print("=" * 65)
    print(f"Loading benchmark from: {BENCHMARK_PATH}")

    if not BENCHMARK_PATH.exists():
        raise FileNotFoundError(f"Benchmark file not found: {BENCHMARK_PATH}")

    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        benchmark_data = json.load(f)

    print(f"Total papers to ingest: {len(benchmark_data)}")

    # Ensure schema is up to date with any newly added model columns
    init_db(drop_existing=True)

    db = SessionLocal()
    try:
        # Enable foreign key enforcement for SQLite
        db.execute(text("PRAGMA foreign_keys = ON;"))

        # Idempotent cleanup: clear existing benchmark records in reverse FK order
        print("\n[Step 1] Preparing database (idempotent purge of existing records)...")
        db.query(GroundTruth).delete()
        db.query(Question).delete()
        db.query(Paper).delete()
        db.commit()
        print("  Database cleared cleanly for fresh ingestion.")

        print("\n[Step 2] Ingesting papers, questions, answers, and aligning gold evidence...")
        papers_count = 0
        questions_count = 0
        answers_count = 0
        total_evidence_spans = 0

        alignment_counts = {
            "exact": 0,
            "substring": 0,
            "float_caption": 0,
            "partial_jaccard": 0,
            "unmatched": 0,
        }

        unmatched_details = []

        for paper_id, paper_raw in benchmark_data.items():
            title = clean_text(paper_raw.get("title", ""))
            abstract = clean_text(paper_raw.get("abstract", ""))
            parsed_sections = parse_paper_sections(paper_raw)
            flat_paragraphs = extract_paper_paragraphs(paper_raw)
            figures_and_tables = paper_raw.get("figures_and_tables", [])

            # 1. Insert Paper
            paper_obj = Paper(
                paper_id=paper_id,
                title=title,
                abstract=abstract,
                full_sections_json=json.dumps(parsed_sections, ensure_ascii=False),
                metadata_json=json.dumps({
                    "total_sections": len(parsed_sections),
                    "total_paragraphs": len(flat_paragraphs),
                    "figures_and_tables_count": len(figures_and_tables)
                }),
                split="dev"
            )
            db.add(paper_obj)
            papers_count += 1

            # 2. Insert Questions and Ground Truths
            for qa_idx, qa in enumerate(paper_raw.get("qas", [])):
                question_id = qa.get("question_id") or f"{paper_id}_q_{qa_idx}"
                question_text = clean_text(qa.get("question", ""))
                q_type = determine_question_type(qa.get("answers", []))

                q_obj = Question(
                    question_id=question_id,
                    paper_id=paper_id,
                    question_text=question_text,
                    question_type=q_type
                )
                db.add(q_obj)
                questions_count += 1

                # 3. Insert Annotator Answers & Align Gold Evidence
                for ans_idx, ans_wrapper in enumerate(qa.get("answers", [])):
                    ans_dict = ans_wrapper.get("answer", {})
                    answer_id = f"{question_id}_a_{ans_idx}"
                    ref_text, ans_type, is_ans = derive_reference_answer(ans_dict)

                    raw_evidence_list = ans_dict.get("evidence", [])
                    aligned_evidence_list = []

                    for ev_text in raw_evidence_list:
                        total_evidence_spans += 1
                        aligned = align_gold_evidence_span(
                            evidence_text=ev_text,
                            flat_paragraphs=flat_paragraphs,
                            figures_and_tables=figures_and_tables
                        )
                        aligned_evidence_list.append(aligned)
                        status = aligned["alignment_status"]
                        alignment_counts[status] = alignment_counts.get(status, 0) + 1

                        if status == "unmatched":
                            unmatched_details.append({
                                "paper_id": paper_id,
                                "question_id": question_id,
                                "evidence_snippet": ev_text[:80],
                                "notes": aligned["notes"]
                            })

                    gt_obj = GroundTruth(
                        answer_id=answer_id,
                        question_id=question_id,
                        reference_answer=ref_text,
                        answer_type=ans_type,
                        gold_evidence_spans_json=json.dumps(aligned_evidence_list, ensure_ascii=False),
                        raw_annotation_json=json.dumps(ans_dict, ensure_ascii=False),
                        is_answerable=is_ans
                    )
                    db.add(gt_obj)
                    answers_count += 1

        print("\n[Step 3] Committing transaction to database...")
        db.commit()
        print("  Transaction committed successfully.")

        # Step 4: Verification of counts
        print("\n[Step 4] Verifying database counts...")
        db_papers = db.query(Paper).count()
        db_questions = db.query(Question).count()
        db_answers = db.query(GroundTruth).count()

        print(f"  Papers in DB:        {db_papers} (Expected: {papers_count})")
        print(f"  Questions in DB:     {db_questions} (Expected: {questions_count})")
        print(f"  GroundTruths in DB:  {db_answers} (Expected: {answers_count})")

        assert db_papers == 175, f"Mismatch in papers: {db_papers}"
        assert db_questions == 606, f"Mismatch in questions: {db_questions}"
        assert db_answers == 1061, f"Mismatch in answers: {db_answers}"

        print("\n--- EVIDENCE ALIGNMENT SUMMARY ---")
        print(f"Total evidence spans processed: {total_evidence_spans}")
        print(f"  - Exact Paragraph Matches:    {alignment_counts['exact']} ({(alignment_counts['exact']/total_evidence_spans)*100:.1f}%)")
        print(f"  - Substring Paragraph Matches:{alignment_counts['substring']} ({(alignment_counts['substring']/total_evidence_spans)*100:.1f}%)")
        print(f"  - Float (Table/Figure) Matches:{alignment_counts['float_caption']} ({(alignment_counts['float_caption']/total_evidence_spans)*100:.1f}%)")
        print(f"  - High Jaccard Overlap Matches:{alignment_counts['partial_jaccard']} ({(alignment_counts['partial_jaccard']/total_evidence_spans)*100:.1f}%)")
        print(f"  - Unmatched Spans:            {alignment_counts['unmatched']} ({(alignment_counts['unmatched']/total_evidence_spans)*100:.1f}%)")
        print("=" * 65)

        # Save an unmatched evidence audit report
        audit_file = backend_dir / "data" / "processed" / "unmatched_evidence_audit.json"
        with open(audit_file, "w", encoding="utf-8") as f:
            json.dump({
                "total_evidence_spans": total_evidence_spans,
                "alignment_breakdown": alignment_counts,
                "unmatched_count": len(unmatched_details),
                "unmatched_records": unmatched_details
            }, f, indent=2)
        print(f"Unmatched evidence audit saved to: {audit_file}")

    except Exception as e:
        db.rollback()
        print(f"\n[ERROR] Ingestion failed: {e}")
        raise
    finally:
        db.close()


if __name__ == "__main__":
    ingest_benchmark()
