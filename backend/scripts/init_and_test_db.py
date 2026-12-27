"""Script to initialize SQLite database, verify table creation, and test connection."""

import os
import sys
from pathlib import Path

# Add backend directory to sys.path so app modules can be imported
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from sqlalchemy import inspect, text
from app.config import settings
from app.db.database import Base, SessionLocal, engine, init_db
import app.db.models  # Registers all ORM models with Base.metadata


def test_database():
    print("=" * 60)
    print("SCIENTIFIC QA BENCHMARK: DATABASE INITIALIZATION & TEST")
    print("=" * 60)
    print(f"Target Database URL: {settings.DATABASE_URL}")

    # Ensure parent directory exists
    db_file = backend_dir / "data" / "scientific_qa.db"
    db_file.parent.mkdir(parents=True, exist_ok=True)

    # 1. Initialize all tables
    print("\n[Step 1] Initializing tables via SQLAlchemy...")
    init_db()
    print("Tables initialized successfully.")

    # 2. Inspect created tables
    print("\n[Step 2] Inspecting created database schema...")
    inspector = inspect(engine)
    existing_tables = inspector.get_table_names()
    print(f"Found {len(existing_tables)} tables in database:")

    expected_tables = [
        "papers",
        "questions",
        "ground_truths",
        "chunks",
        "chunk_evidence_mappings",
        "experiments",
        "experiment_results",
        "human_validation_samples",
    ]

    all_found = True
    for expected in expected_tables:
        if expected in existing_tables:
            columns = [col["name"] for col in inspector.get_columns(expected)]
            print(f"  [OK] Table '{expected}' ({len(columns)} columns: {', '.join(columns[:4])}...)")
        else:
            print(f"  [MISSING] Table '{expected}' NOT FOUND!")
            all_found = False

    if not all_found:
        print("\n[ERROR] Not all expected tables were created!")
        sys.exit(1)

    # 3. Test active read/write connection
    print("\n[Step 3] Testing database connection and transaction handling...")
    db = SessionLocal()
    try:
        # Check raw query
        result = db.execute(text("SELECT sqlite_version();")).fetchone()
        print(f"  [OK] SQLite Version: {result[0]}")

        # Test inserting and reading a test paper
        test_paper = app.db.models.Paper(
            paper_id="TEST-0001",
            title="Benchmarking Retrieval for Scientific-Paper QA Test Paper",
            abstract="This is an automated test abstract to verify database read/write integrity.",
            full_sections_json="[]",
            metadata_json="{}",
            split="dev"
        )
        db.add(test_paper)
        db.commit()

        # Query it back
        queried = db.query(app.db.models.Paper).filter_by(paper_id="TEST-0001").first()
        assert queried is not None, "Failed to retrieve inserted test paper"
        assert queried.title == test_paper.title, "Title mismatch in queried test paper"
        print(f"  [OK] Insert & Query test succeeded for Paper ID: {queried.paper_id}")

        # Clean up test record to keep database pristine
        db.delete(queried)
        db.commit()
        print("  [OK] Test record cleanup completed (database is pristine).")

    except Exception as e:
        db.rollback()
        print(f"\n[ERROR] Database connection/transaction failed: {e}")
        sys.exit(1)
    finally:
        db.close()

    print("\n" + "=" * 60)
    print("DATABASE INITIALIZATION & VERIFICATION: ALL CHECKS PASSED [OK]")
    print("=" * 60)


if __name__ == "__main__":
    test_database()
