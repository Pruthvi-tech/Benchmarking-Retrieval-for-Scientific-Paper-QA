"""Migration script to ensure match_type column exists on chunk_evidence_mappings."""

import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from sqlalchemy import inspect, text
from app.db.database import engine

inspector = inspect(engine)
cols = [c["name"] for c in inspector.get_columns("chunk_evidence_mappings")]

if "match_type" not in cols:
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE chunk_evidence_mappings ADD COLUMN match_type VARCHAR(32) DEFAULT 'none';"))
    print("Column match_type added successfully to chunk_evidence_mappings.")
else:
    print("Column match_type already present.")
