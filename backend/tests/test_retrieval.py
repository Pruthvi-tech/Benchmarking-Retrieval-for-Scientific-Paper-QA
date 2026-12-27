"""Automated unit and integration tests for BM25, Dense, and Hybrid retrieval engines."""

import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.retrieval.base import RetrievalCandidate
from app.core.retrieval.bm25 import BM25Retriever
from app.core.retrieval.dense import DenseRetriever
from app.core.retrieval.hybrid import HybridRetriever
from app.core.retrieval.manager import retrieval_manager
from app.db.database import SessionLocal
from app.db.models import Chunk, GroundTruth, Question


def test_bm25_retriever():
    """Verify BM25 sparse lexical search on controlled documents."""
    retriever = BM25Retriever()
    sample_chunks = [
        {"chunk_id": "c1", "paper_id": "p1", "section_title": "Intro", "content": "Machine translation with attention models and transformers."},
        {"chunk_id": "c2", "paper_id": "p1", "section_title": "Methods", "content": "The Adam optimizer with learning rate 0.001 was used for training."},
        {"chunk_id": "c3", "paper_id": "p2", "section_title": "Results", "content": "BLEU scores for zero-shot translation improved significantly."},
    ]
    retriever.index_chunks(sample_chunks)

    # Query for optimizer
    results = retriever.retrieve("learning rate optimizer", top_k=2)
    assert len(results) > 0
    assert results[0].chunk_id == "c2"
    assert results[0].rank == 1
    assert results[0].score > 0

    # Query with paper_id filter
    p2_results = retriever.retrieve("translation", top_k=2, paper_id="p2")
    assert len(p2_results) == 1
    assert p2_results[0].chunk_id == "c3"


def test_dense_retriever():
    """Verify FAISS vector search retrieves semantic nearest neighbors."""
    retriever = DenseRetriever(model_name="all-MiniLM-L6-v2")
    sample_chunks = [
        {"chunk_id": "d1", "paper_id": "p1", "section_title": "Architecture", "content": "We propose a neural deep learning network for natural language processing."},
        {"chunk_id": "d2", "paper_id": "p1", "section_title": "Dataset", "content": "The corpus consists of news articles and annotated sentiment labels."},
    ]
    retriever.index_chunks(sample_chunks, strategy="unit_test", force_rebuild=True)

    results = retriever.retrieve("AI models for NLP text analysis", top_k=1)
    assert len(results) == 1
    assert results[0].chunk_id == "d1"
    assert results[0].score > 0.0


def test_hybrid_retriever_rrf():
    """Verify Reciprocal Rank Fusion combines sparse and dense candidate lists."""
    bm25 = BM25Retriever()
    dense = DenseRetriever(model_name="all-MiniLM-L6-v2")
    hybrid = HybridRetriever(bm25_retriever=bm25, dense_retriever=dense, fusion_method="rrf")

    sample_chunks = [
        {"chunk_id": "h1", "paper_id": "p1", "section_title": "Evaluation", "content": "BLEU score calculation on European parliament text translation."},
        {"chunk_id": "h2", "paper_id": "p1", "section_title": "Baseline", "content": "Baseline pivot translation compared with multilingual NMT."},
    ]
    hybrid.index_chunks(sample_chunks, strategy="unit_test")

    results = hybrid.retrieve("multilingual NMT evaluation", top_k=2)
    assert len(results) == 2
    assert results[0].rank == 1
    assert results[1].rank == 2
    assert results[0].score > 0.0


def test_retrieval_manager_live_search():
    """Test full integration query against the actual populated benchmark database."""
    db = SessionLocal()
    try:
        # Pick a question from DB that has verified gold evidence
        q = (
            db.query(Question)
            .join(GroundTruth, Question.question_id == GroundTruth.question_id)
            .filter(GroundTruth.gold_evidence_spans_json != "[]")
            .first()
        )
        assert q is not None, "No testable question found in DB!"

        print(f"\nTesting live retrieval for Question: '{q.question_text}' (Paper: {q.paper_id})")

        # Test BM25
        bm25_candidates = retrieval_manager.search(
            query=q.question_text,
            strategy="section_aware",
            method="bm25",
            top_k=5,
            paper_id=q.paper_id,
            question_id=q.question_id,
        )
        assert len(bm25_candidates) > 0
        assert len(bm25_candidates) <= 5

        # Test Hybrid
        hybrid_candidates = retrieval_manager.search(
            query=q.question_text,
            strategy="section_aware",
            method="hybrid",
            top_k=5,
            paper_id=q.paper_id,
            question_id=q.question_id,
        )
        assert len(hybrid_candidates) > 0
        assert len(hybrid_candidates) <= 5

        for c in hybrid_candidates:
            assert c.rank >= 1
            assert c.paper_id == q.paper_id
            assert len(c.content) > 0

        print(f"BM25 returned {len(bm25_candidates)} candidates.")
        print(f"Hybrid returned {len(hybrid_candidates)} candidates.")
        has_gold = any(c.is_gold_evidence for c in hybrid_candidates)
        print(f"Hybrid Top-5 contains gold evidence: {has_gold}")

    finally:
        db.close()


if __name__ == "__main__":
    test_bm25_retriever()
    test_dense_retriever()
    test_hybrid_retriever_rrf()
    test_retrieval_manager_live_search()
    print("\nAll retrieval engine tests passed successfully! [OK]")
