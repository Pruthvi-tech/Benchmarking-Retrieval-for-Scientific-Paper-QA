"""Unit tests for database schema, models, and connection."""

import sys
from pathlib import Path
from sqlalchemy import inspect

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.db.database import SessionLocal, engine, init_db
from app.db.models import (
    Paper,
    Question,
    GroundTruth,
    Chunk,
    ChunkEvidenceMapping,
    Experiment,
    ExperimentResult,
    HumanValidationSample,
)
from app.db.schemas import PaperBase, QuestionResponse, ExperimentConfigCreate


def test_database_tables_exist():
    """Verify that all 8 core benchmarking tables exist in the SQLite database."""
    init_db()
    inspector = inspect(engine)
    tables = inspector.get_table_names()

    expected = [
        "papers",
        "questions",
        "ground_truths",
        "chunks",
        "chunk_evidence_mappings",
        "experiments",
        "experiment_results",
        "human_validation_samples",
    ]
    for table_name in expected:
        assert table_name in tables, f"Expected table '{table_name}' was not found in database."


def test_database_session_crud():
    """Test standard transactional CRUD operations with rollback/cleanup."""
    db = SessionLocal()
    try:
        # Create
        sample_paper = Paper(
            paper_id="UNIT-TEST-001",
            title="Unit Test Scientific Paper",
            abstract="Abstract for unit testing purposes.",
            full_sections_json="[]",
            metadata_json="{}",
            split="test",
        )
        db.add(sample_paper)
        db.commit()

        # Read
        retrieved = db.query(Paper).filter_by(paper_id="UNIT-TEST-001").first()
        assert retrieved is not None
        assert retrieved.title == "Unit Test Scientific Paper"

        # Update
        retrieved.title = "Updated Unit Test Scientific Paper"
        db.commit()
        updated = db.query(Paper).filter_by(paper_id="UNIT-TEST-001").first()
        assert updated.title == "Updated Unit Test Scientific Paper"

        # Delete
        db.delete(updated)
        db.commit()
        deleted = db.query(Paper).filter_by(paper_id="UNIT-TEST-001").first()
        assert deleted is None
    finally:
        db.close()


def test_pydantic_schema_validation():
    """Verify Pydantic schemas validate correctly."""
    paper = PaperBase(
        paper_id="P-001",
        title="Test Scientific Paper Title",
        abstract="Test Abstract Text",
        split="dev"
    )
    assert paper.paper_id == "P-001"
    assert paper.split == "dev"

    exp_config = ExperimentConfigCreate(
        experiment_name="Exp-A-Chunking-Baseline",
        chunking_strategy="section_aware",
        retrieval_method="hybrid",
        top_k=5
    )
    assert exp_config.top_k == 5
    assert exp_config.retrieval_method == "hybrid"
