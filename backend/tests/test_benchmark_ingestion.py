"""Automated unit and integrity tests for QASPER benchmark ingestion and evidence alignment."""

import json
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from sqlalchemy import func
from app.db.database import SessionLocal
from app.db.models import GroundTruth, Paper, Question

AUDIT_PATH = backend_dir / "data" / "processed" / "unmatched_evidence_audit.json"


def test_database_record_counts():
    """Verify that all 175 papers, 606 questions, and 1,061 ground truths are present in SQLite."""
    db = SessionLocal()
    try:
        paper_count = db.query(Paper).count()
        question_count = db.query(Question).count()
        gt_count = db.query(GroundTruth).count()

        assert paper_count == 175, f"Expected 175 papers in DB, found {paper_count}"
        assert question_count == 606, f"Expected 606 questions in DB, found {question_count}"
        assert gt_count == 1061, f"Expected 1,061 ground truths in DB, found {gt_count}"
    finally:
        db.close()


def test_foreign_key_referential_integrity():
    """Ensure every question links to a valid paper, and every answer links to a valid question."""
    db = SessionLocal()
    try:
        # Check questions without valid papers (orphans)
        orphaned_questions = (
            db.query(Question)
            .outerjoin(Paper, Question.paper_id == Paper.paper_id)
            .filter(Paper.paper_id.is_(None))
            .count()
        )
        assert orphaned_questions == 0, f"Found {orphaned_questions} orphaned questions!"

        # Check ground truths without valid questions (orphans)
        orphaned_answers = (
            db.query(GroundTruth)
            .outerjoin(Question, GroundTruth.question_id == Question.question_id)
            .filter(Question.question_id.is_(None))
            .count()
        )
        assert orphaned_answers == 0, f"Found {orphaned_answers} orphaned answers!"
    finally:
        db.close()


def test_gold_evidence_alignment_integrity():
    """Verify that all evidence spans have structured alignment metadata."""
    db = SessionLocal()
    try:
        ground_truths = db.query(GroundTruth).all()
        total_spans = 0
        aligned_spans = 0
        valid_statuses = {"exact", "substring", "float_caption", "partial_jaccard", "unmatched"}

        for gt in ground_truths:
            evidence_list = json.loads(gt.gold_evidence_spans_json)
            for ev in evidence_list:
                total_spans += 1
                status = ev.get("alignment_status")
                assert status in valid_statuses, f"Invalid alignment status: {status}"
                if status != "unmatched":
                    aligned_spans += 1
                    assert ev.get("matched_section") is not None, "Aligned span missing matched_section"

        assert total_spans == 1560, f"Expected 1,560 total spans, found {total_spans}"
        assert aligned_spans == 1519, f"Expected 1,519 aligned spans, found {aligned_spans}"
    finally:
        db.close()


def test_unmatched_evidence_audit():
    """Verify that the unmatched evidence audit report exists and matches DB numbers."""
    assert AUDIT_PATH.exists(), f"Audit file missing: {AUDIT_PATH}"
    with open(AUDIT_PATH, "r", encoding="utf-8") as f:
        audit = json.load(f)

    assert audit["total_evidence_spans"] == 1560
    assert audit["unmatched_count"] == 41
    assert len(audit["unmatched_records"]) == 41

    # Verify every unmatched record has documented notes
    for rec in audit["unmatched_records"]:
        assert len(rec["evidence_snippet"]) > 0
        assert len(rec["notes"]) > 0


def test_paper_structure_deserialization():
    """Verify paper section and paragraph structure is valid JSON and preserves structure."""
    db = SessionLocal()
    try:
        sample_paper = db.query(Paper).first()
        assert sample_paper is not None
        assert len(sample_paper.title) > 0
        assert len(sample_paper.abstract) > 0

        sections = json.loads(sample_paper.full_sections_json)
        assert isinstance(sections, list)
        assert len(sections) > 0
        assert "section_name" in sections[0]
        assert "paragraphs" in sections[0]
    finally:
        db.close()


if __name__ == "__main__":
    test_database_record_counts()
    test_foreign_key_referential_integrity()
    test_gold_evidence_alignment_integrity()
    test_unmatched_evidence_audit()
    test_paper_structure_deserialization()
    print("All benchmark ingestion and integrity tests passed successfully! [OK]")
