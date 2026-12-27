"""Pre-build and persist FAISS dense vector indices for all chunking strategies."""

import json
import os
import sys
import time
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.config import settings
from app.core.retrieval.dense import DenseRetriever
from app.db.database import SessionLocal
from app.db.models import Chunk


def build_all_faiss_indices(model_name: str = "all-MiniLM-L6-v2"):
    print("=" * 65)
    print("PRE-BUILDING FAISS DENSE VECTOR INDICES")
    print("=" * 65)
    print(f"Model: {model_name}")
    print(f"Destination: {settings.FAISS_INDICES_DIR}")

    db = SessionLocal()
    try:
        strategies = ["fixed", "section_aware", "semantic"]
        retriever = DenseRetriever(model_name=model_name)

        summary = {}

        for strategy in strategies:
            print(f"\n[Indexing Strategy: {strategy.upper()}]")
            chunks = (
                db.query(Chunk)
                .filter_by(chunking_strategy=strategy)
                .order_by(Chunk.chunk_index)
                .all()
            )
            print(f"  Loaded {len(chunks)} chunks from database.")

            t0 = time.time()
            retriever.index_chunks(chunks, strategy=strategy, force_rebuild=True)
            elapsed = time.time() - t0

            index_file, meta_file = retriever._get_cache_paths(strategy)
            size_mb = index_file.stat().st_size / (1024 * 1024) if index_file.exists() else 0.0

            print(f"  FAISS Index built in {elapsed:.2f}s (Index file: {size_mb:.2f} MB)")
            print(f"  Saved to: {index_file.name}")

            summary[strategy] = {
                "chunks": len(chunks),
                "dimension": retriever.dimension,
                "build_seconds": round(elapsed, 2),
                "file_size_mb": round(size_mb, 2),
            }

        print("\n" + "=" * 65)
        print("FAISS VECTOR INDICES SUMMARY")
        print("=" * 65)
        for strat, data in summary.items():
            print(f"  {strat.upper():<15} | Chunks: {data['chunks']:<6} | Dim: {data['dimension']} | Size: {data['file_size_mb']} MB | Time: {data['build_seconds']}s")
        print("=" * 65)

    finally:
        db.close()


if __name__ == "__main__":
    build_all_faiss_indices()
