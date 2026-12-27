"""Sparse retrieval engine based on BM25Okapi."""

from typing import Any, Dict, List, Optional
import numpy as np
from rank_bm25 import BM25Okapi
from app.core.retrieval.base import BaseRetriever, RetrievalCandidate, tokenize_query


class BM25Retriever(BaseRetriever):
    """BM25Okapi sparse lexical retriever for scientific literature."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.bm25: Optional[BM25Okapi] = None
        self.chunks: List[Any] = []
        self.chunk_ids: List[str] = []
        self.paper_ids: List[str] = []
        self.tokenized_corpus: List[List[str]] = []

    @property
    def method_name(self) -> str:
        return "bm25"

    def index_chunks(self, chunks: List[Any]) -> None:
        """Tokenize and build BM25 inverted index from chunk records."""
        self.chunks = chunks
        self.chunk_ids = [c.chunk_id if hasattr(c, "chunk_id") else c["chunk_id"] for c in chunks]
        self.paper_ids = [c.paper_id if hasattr(c, "paper_id") else c["paper_id"] for c in chunks]

        # Extract content
        contents = [c.content if hasattr(c, "content") else c["content"] for c in chunks]
        self.tokenized_corpus = [tokenize_query(text) for text in contents]

        if self.tokenized_corpus:
            self.bm25 = BM25Okapi(self.tokenized_corpus, k1=self.k1, b=self.b)
        else:
            self.bm25 = None

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Retrieve top-K matching chunks using BM25 scoring."""
        if not self.bm25 or not self.chunks:
            return []

        tokenized_q = tokenize_query(query)
        if not tokenized_q:
            return []

        scores = self.bm25.get_scores(tokenized_q)
        scores = np.asarray(scores, dtype=np.float32)

        # Apply paper_id mask if paper-scoped retrieval is requested
        candidate_indices = np.arange(len(self.chunks))
        if paper_id:
            paper_mask = np.array([pid == paper_id for pid in self.paper_ids], dtype=bool)
            if not np.any(paper_mask):
                return []
            candidate_indices = candidate_indices[paper_mask]
            sub_scores = scores[paper_mask]
        else:
            sub_scores = scores

        # Sort top-K indices descending
        if len(sub_scores) == 0:
            return []

        effective_k = min(top_k, len(sub_scores))
        top_sub_idx = np.argsort(sub_scores)[::-1][:effective_k]
        top_indices = candidate_indices[top_sub_idx]

        candidates = []
        for rank, idx in enumerate(top_indices, start=1):
            chunk = self.chunks[idx]
            cid = chunk.chunk_id if hasattr(chunk, "chunk_id") else chunk["chunk_id"]
            pid = chunk.paper_id if hasattr(chunk, "paper_id") else chunk["paper_id"]
            sec = chunk.section_title if hasattr(chunk, "section_title") else chunk.get("section_title")
            content = chunk.content if hasattr(chunk, "content") else chunk["content"]
            score = float(scores[idx])

            candidates.append(
                RetrievalCandidate(
                    chunk_id=cid,
                    paper_id=pid,
                    content=content,
                    section_title=sec,
                    score=round(score, 4),
                    rank=rank,
                    metadata={"method": "bm25", "k1": self.k1, "b": self.b},
                )
            )

        return candidates
