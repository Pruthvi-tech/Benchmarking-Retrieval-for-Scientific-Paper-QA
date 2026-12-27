"""Hybrid retrieval engine combining BM25 and Dense search via Reciprocal Rank Fusion."""

from typing import Any, Dict, List, Optional
from app.core.retrieval.base import BaseRetriever, RetrievalCandidate
from app.core.retrieval.bm25 import BM25Retriever
from app.core.retrieval.dense import DenseRetriever


class HybridRetriever(BaseRetriever):
    """Hybrid search combining sparse lexical matching and dense semantic vectors.

    Supports Reciprocal Rank Fusion (RRF) and convex score combination.
    """

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        dense_retriever: DenseRetriever,
        fusion_method: str = "rrf",  # 'rrf' or 'convex'
        rrf_k: int = 60,
        alpha: float = 0.5,
    ):
        self.bm25_retriever = bm25_retriever
        self.dense_retriever = dense_retriever
        self.fusion_method = fusion_method
        self.rrf_k = rrf_k
        self.alpha = alpha

    @property
    def method_name(self) -> str:
        return "hybrid"

    def index_chunks(self, chunks: List[Any], strategy: str = "unknown") -> None:
        """Index chunks across both sparse and dense retrieval engines."""
        self.bm25_retriever.index_chunks(chunks)
        self.dense_retriever.index_chunks(chunks, strategy=strategy)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        paper_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Execute hybrid search using Reciprocal Rank Fusion (RRF)."""
        candidate_pool_size = max(top_k * 4, 30)

        # Retrieve candidates from both sparse and dense engines
        sparse_candidates = self.bm25_retriever.retrieve(
            query, top_k=candidate_pool_size, paper_id=paper_id
        )
        dense_candidates = self.dense_retriever.retrieve(
            query, top_k=candidate_pool_size, paper_id=paper_id
        )

        if not sparse_candidates and not dense_candidates:
            return []

        # Map candidate details
        candidate_store = {}
        sparse_ranks = {}
        for c in sparse_candidates:
            candidate_store[c.chunk_id] = c
            sparse_ranks[c.chunk_id] = c.rank

        dense_ranks = {}
        for c in dense_candidates:
            candidate_store[c.chunk_id] = c
            dense_ranks[c.chunk_id] = c.rank

        all_cids = list(candidate_store.keys())

        if self.fusion_method == "rrf":
            # Reciprocal Rank Fusion
            # Score(d) = 1 / (k + rank_sparse) + 1 / (k + rank_dense)
            fused_scores = {}
            for cid in all_cids:
                s_rank = sparse_ranks.get(cid, candidate_pool_size + 10)
                d_rank = dense_ranks.get(cid, candidate_pool_size + 10)
                score = (1.0 / (self.rrf_k + s_rank)) + (1.0 / (self.rrf_k + d_rank))
                fused_scores[cid] = score
        else:
            # Normalized Convex Combination: alpha * dense + (1 - alpha) * bm25
            bm25_scores = {c.chunk_id: c.score for c in sparse_candidates}
            dense_scores = {c.chunk_id: c.score for c in dense_candidates}

            max_b = max(bm25_scores.values()) if bm25_scores else 1.0
            min_b = min(bm25_scores.values()) if bm25_scores else 0.0
            range_b = max_b - min_b if max_b > min_b else 1.0

            fused_scores = {}
            for cid in all_cids:
                norm_b = (bm25_scores.get(cid, min_b) - min_b) / range_b
                norm_d = dense_scores.get(cid, 0.0)  # Dense cosine is already [-1, 1] / [0, 1]
                norm_d = max(0.0, norm_d)
                fused_scores[cid] = (self.alpha * norm_d) + ((1.0 - self.alpha) * norm_b)

        # Sort descending by fused score
        sorted_cids = sorted(all_cids, key=lambda x: fused_scores[x], reverse=True)[:top_k]

        final_candidates = []
        for rank, cid in enumerate(sorted_cids, start=1):
            original = candidate_store[cid]
            final_candidates.append(
                RetrievalCandidate(
                    chunk_id=original.chunk_id,
                    paper_id=original.paper_id,
                    content=original.content,
                    section_title=original.section_title,
                    score=round(float(fused_scores[cid]), 5),
                    rank=rank,
                    metadata={
                        "method": "hybrid",
                        "fusion": self.fusion_method,
                        "sparse_rank": sparse_ranks.get(cid),
                        "dense_rank": dense_ranks.get(cid),
                    },
                )
            )

        return final_candidates
