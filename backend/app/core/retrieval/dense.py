"""Dense retrieval engine using Sentence Transformers and FAISS vector indices."""

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import faiss
import numpy as np

# Default offline operation unless overridden for initial model caching
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from app.config import settings
from app.core.retrieval.base import BaseRetriever, RetrievalCandidate


class DenseRetriever(BaseRetriever):
    """Dense embedding retriever using FAISS IndexFlatIP (cosine similarity)."""

    _model_cache = {}

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        index_dir: Optional[Path] = None,
        local_files_only: bool = True,
    ):
        self.model_name = model_name
        self.index_dir = index_dir or settings.FAISS_INDICES_DIR
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self.local_files_only = local_files_only

        self.index: Optional[faiss.IndexFlatIP] = None
        self.chunks: List[Any] = []
        self.chunk_ids: List[str] = []
        self.paper_ids: List[str] = []
        self.dimension: int = 384
        self.strategy_name: str = "unknown"

    @property
    def method_name(self) -> str:
        return "dense"

    def _get_embedding_model(self):
        """Lazy load and cache SentenceTransformer on CPU."""
        if self.model_name not in self._model_cache:
            from sentence_transformers import SentenceTransformer
            self._model_cache[self.model_name] = SentenceTransformer(
                self.model_name,
                device="cpu",
                model_kwargs={"local_files_only": self.local_files_only},
            )
        return self._model_cache[self.model_name]

    def _get_cache_paths(self, strategy: str) -> tuple[Path, Path]:
        clean_model = self.model_name.replace("/", "_").replace("\\", "_")
        index_file = self.index_dir / f"{strategy}_{clean_model}.faiss"
        meta_file = self.index_dir / f"{strategy}_{clean_model}_meta.json"
        return index_file, meta_file

    def index_chunks(self, chunks: List[Any], strategy: str = "unknown", force_rebuild: bool = False) -> None:
        """Build or load a cached FAISS vector index for the chunk collection."""
        self.chunks = chunks
        self.strategy_name = strategy
        self.chunk_ids = [c.chunk_id if hasattr(c, "chunk_id") else c["chunk_id"] for c in chunks]
        self.paper_ids = [c.paper_id if hasattr(c, "paper_id") else c["paper_id"] for c in chunks]
        self._paper_to_indices: Dict[str, List[int]] = {}
        for idx, pid in enumerate(self.paper_ids):
            self._paper_to_indices.setdefault(pid, []).append(idx)

        if not chunks:
            self.index = None
            return

        index_file, meta_file = self._get_cache_paths(strategy)

        # Check if pre-built index cache exists and matches chunk count
        if not force_rebuild and index_file.exists() and meta_file.exists():
            try:
                with open(meta_file, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                if meta.get("chunk_count") == len(chunks) and meta.get("model_name") == self.model_name:
                    self.index = faiss.read_index(str(index_file))
                    self.dimension = self.index.d
                    return
            except Exception:
                pass

        # Compute embeddings for all chunks in batch
        model = self._get_embedding_model()
        contents = [c.content if hasattr(c, "content") else c["content"] for c in chunks]

        embeddings = model.encode(
            contents,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True,  # Normalizing enables cosine similarity via dot product
        )
        embeddings = np.asarray(embeddings, dtype=np.float32)

        self.dimension = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(self.dimension)
        self.index.add(embeddings)

        # Cache FAISS index and metadata to disk
        try:
            faiss.write_index(self.index, str(index_file))
            with open(meta_file, "w", encoding="utf-8") as f:
                json.dump({
                    "strategy": strategy,
                    "model_name": self.model_name,
                    "chunk_count": len(chunks),
                    "dimension": self.dimension,
                }, f, indent=2)
        except Exception:
            pass

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Retrieve top-K matching chunks using cosine dense vector search."""
        if not self.index or not self.chunks or not query.strip():
            return []

        model = self._get_embedding_model()
        q_emb = model.encode([query.strip()], normalize_embeddings=True)
        q_emb = np.asarray(q_emb, dtype=np.float32)

        if paper_id:
            valid_indices = getattr(self, "_paper_to_indices", {}).get(paper_id, [])
            if not valid_indices:
                return []
            k_target = min(top_k, len(valid_indices))
            selector = faiss.IDSelectorArray(valid_indices)
            params = faiss.SearchParameters(sel=selector)
            scores, indices = self.index.search(q_emb, k_target, params=params)
        else:
            search_k = min(len(self.chunks), top_k)
            scores, indices = self.index.search(q_emb, search_k)
        scores = scores[0]
        indices = indices[0]

        candidates = []
        rank = 1

        for score, idx in zip(scores, indices):
            if idx < 0 or idx >= len(self.chunks):
                continue

            chunk = self.chunks[idx]
            pid = chunk.paper_id if hasattr(chunk, "paper_id") else chunk["paper_id"]

            if paper_id and pid != paper_id:
                continue

            cid = chunk.chunk_id if hasattr(chunk, "chunk_id") else chunk["chunk_id"]
            sec = chunk.section_title if hasattr(chunk, "section_title") else chunk.get("section_title")
            content = chunk.content if hasattr(chunk, "content") else chunk["content"]

            candidates.append(
                RetrievalCandidate(
                    chunk_id=cid,
                    paper_id=pid,
                    content=content,
                    section_title=sec,
                    score=round(float(score), 4),
                    rank=rank,
                    metadata={"method": "dense", "model": self.model_name, "dim": self.dimension},
                )
            )
            rank += 1
            if len(candidates) >= top_k:
                break

        return candidates
