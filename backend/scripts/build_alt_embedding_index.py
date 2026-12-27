"""Builds an isolated FAISS index for an alternative lightweight embedding model.

Stores the index inside a separate directory (`backend/data/faiss_indices_alt/<model>/`)
without overwriting or touching the original `backend/data/faiss_indices/` files.
"""

import argparse
import json
import os
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
BACKEND_ROOT = PROJECT_ROOT / "backend"
sys.path.insert(0, str(BACKEND_ROOT))

# Explicitly allow HuggingFace Hub access when downloading a new embedding model
os.environ["HF_HUB_OFFLINE"] = "0"
os.environ["TRANSFORMERS_OFFLINE"] = "0"

from app.config import settings
from app.core.retrieval.dense import DenseRetriever
from app.db.database import SessionLocal
from app.db.models import Chunk


def build_alternative_index(
    model_name: str = "BAAI/bge-small-en-v1.5",
    strategies: list[str] | None = None,
) -> dict:
    strategies = strategies or ["section_aware"]
    clean_model = model_name.replace("/", "_").replace("\\", "_")
    alt_dir = settings.FAISS_INDICES_DIR.parent / "faiss_indices_alt" / clean_model
    alt_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 65)
    print("BUILDING ISOLATED ALTERNATIVE EMBEDDING FAISS INDEX")
    print("=" * 65)
    print(f"Model:       {model_name}")
    print(f"Strategies:  {strategies}")
    print(f"Target dir:  {alt_dir}")

    db = SessionLocal()
    try:
        retriever = DenseRetriever(
            model_name=model_name,
            index_dir=alt_dir,
            local_files_only=False,
        )
        summary = {}
        for strategy in strategies:
            chunks = (
                db.query(Chunk)
                .filter_by(chunking_strategy=strategy)
                .order_by(Chunk.chunk_index)
                .all()
            )
            t0 = time.time()
            retriever.index_chunks(chunks, strategy=strategy, force_rebuild=True)
            elapsed = time.time() - t0
            idx_path, _ = retriever._get_cache_paths(strategy)
            size_mb = idx_path.stat().st_size / (1024 * 1024) if idx_path.exists() else 0.0
            summary[strategy] = {
                "model_name": model_name,
                "chunks_indexed": len(chunks),
                "dimension": retriever.dimension,
                "normalization": "L2_normalized_IndexFlatIP_cosine",
                "build_seconds": round(elapsed, 2),
                "index_file": str(idx_path),
                "file_size_mb": round(size_mb, 2),
            }
            print(f"  [{strategy}] {len(chunks)} chunks | dim={retriever.dimension} | {size_mb:.2f} MB | {elapsed:.2f}s")

        manifest_path = alt_dir / "index_manifest.json"
        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)
        return summary
    finally:
        db.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build isolated alternative embedding FAISS index")
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--strategies", nargs="+", default=["section_aware"])
    args = parser.parse_args()
    build_alternative_index(model_name=args.model, strategies=args.strategies)
