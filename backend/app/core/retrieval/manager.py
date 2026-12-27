"""Unified retrieval manager orchestrating chunk loading, index caching, and search execution."""

from typing import Any, Dict, List, Optional
from app.core.retrieval.base import BaseRetriever, RetrievalCandidate
from app.core.retrieval.bm25 import BM25Retriever
from app.core.retrieval.dense import DenseRetriever
from app.core.retrieval.hybrid import HybridRetriever
from app.db.database import SessionLocal
from app.db.models import Chunk, ChunkEvidenceMapping, GroundTruth


class RetrievalManager:
    """Manages active retrieval engines across chunking strategies and retrieval methods."""

    def __init__(self):
        # Cache structured as: _retrievers[(strategy, method, model_name)]
        self._retrievers: Dict[tuple, BaseRetriever] = {}
        self._loaded_chunks: Dict[str, List[Chunk]] = {}
        # Pre-loaded gold mapping lookup: (chunk_id, question_id) -> (is_gold, match_type)
        self._gold_lookup: Optional[Dict[tuple, tuple[bool, str]]] = None

    def _get_gold_lookup(self, db) -> Dict[tuple, tuple[bool, str]]:
        """Lazy load and cache mapping between (chunk_id, question_id) and gold evidence status."""
        if self._gold_lookup is None:
            mappings = (
                db.query(
                    ChunkEvidenceMapping.chunk_id,
                    GroundTruth.question_id,
                    ChunkEvidenceMapping.is_gold_evidence,
                    ChunkEvidenceMapping.match_type,
                )
                .join(GroundTruth, ChunkEvidenceMapping.answer_id == GroundTruth.answer_id)
                .all()
            )
            self._gold_lookup = {}
            for cid, qid, is_gold, m_type in mappings:
                # If multiple annotations exist, true gold takes precedence
                key = (cid, qid)
                if key not in self._gold_lookup or is_gold:
                    self._gold_lookup[key] = (bool(is_gold), m_type or "none")
        return self._gold_lookup

    def _load_chunks(self, db, strategy: str) -> List[Chunk]:
        """Load and cache chunks for a specific strategy from database."""
        if strategy not in self._loaded_chunks:
            chunks = (
                db.query(Chunk)
                .filter_by(chunking_strategy=strategy)
                .order_by(Chunk.paper_id, Chunk.chunk_index)
                .all()
            )
            self._loaded_chunks[strategy] = chunks
        return self._loaded_chunks[strategy]

    def get_retriever(
        self,
        strategy: str = "section_aware",
        method: str = "hybrid",
        embedding_model: str = "all-MiniLM-L6-v2",
        db=None,
        index_dir: Optional[Any] = None,
    ) -> BaseRetriever:
        """Obtain or initialize a configured retrieval engine."""
        resolved_dir = str(index_dir) if index_dir is not None else "default"
        cache_key = (strategy, method, embedding_model, resolved_dir)
        if cache_key in self._retrievers:
            return self._retrievers[cache_key]

        local_db = db or SessionLocal()
        try:
            chunks = self._load_chunks(local_db, strategy)

            if method == "bm25":
                retriever = BM25Retriever()
                retriever.index_chunks(chunks)
            elif method == "dense":
                retriever = DenseRetriever(model_name=embedding_model, index_dir=index_dir)
                retriever.index_chunks(chunks, strategy=strategy)
            elif method == "hybrid":
                bm25 = BM25Retriever()
                dense = DenseRetriever(model_name=embedding_model, index_dir=index_dir)
                retriever = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense, fusion_method="rrf")
                retriever.index_chunks(chunks, strategy=strategy)
            else:
                raise ValueError(f"Unsupported retrieval method: '{method}'. Choose 'bm25', 'dense', or 'hybrid'.")

            self._retrievers[cache_key] = retriever
            return retriever
        finally:
            if db is None:
                local_db.close()

    def search(
        self,
        query: str,
        strategy: str = "section_aware",
        method: str = "hybrid",
        embedding_model: str = "all-MiniLM-L6-v2",
        top_k: int = 5,
        paper_id: Optional[str] = None,
        question_id: Optional[str] = None,
    ) -> List[RetrievalCandidate]:
        """Execute search and annotate candidates with ground-truth evidence status."""
        db = SessionLocal()
        try:
            retriever = self.get_retriever(
                strategy=strategy,
                method=method,
                embedding_model=embedding_model,
                db=db,
            )
            candidates = retriever.retrieve(query=query, top_k=top_k, paper_id=paper_id)

            # If question_id is provided, annotate whether each chunk is true gold evidence
            if question_id:
                lookup = self._get_gold_lookup(db)
                for c in candidates:
                    key = (c.chunk_id, question_id)
                    if key in lookup:
                        is_gold, m_type = lookup[key]
                        c.is_gold_evidence = is_gold
                        c.match_type = m_type

            return candidates
        finally:
            db.close()


# Global singleton instance
retrieval_manager = RetrievalManager()
