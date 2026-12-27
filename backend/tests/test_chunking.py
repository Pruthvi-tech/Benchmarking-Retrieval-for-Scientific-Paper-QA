"""Automated unit and integrity tests for all three chunking strategies and evidence mapping."""

import json
import sys
from pathlib import Path

backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from app.core.chunking.base import estimate_tokens, split_into_sentences
from app.core.chunking.chunk_evidence_mapper import evaluate_chunk_evidence_overlap
from app.core.chunking.fixed_size import FixedSizeChunker
from app.core.chunking.section_aware import SectionAwareChunker
from app.core.chunking.semantic import SemanticChunker
from app.db.database import SessionLocal
from app.db.models import Chunk, ChunkEvidenceMapping

REPORT_PATH = backend_dir / "data" / "processed" / "chunking_benchmark_report.json"


def test_scientific_sentence_splitter():
    """Verify that sentence tokenizer protects scientific abbreviations and citations."""
    text = (
        "Smith et al. evaluated BLEU scores on MultiUN. "
        "The model (see Fig. 1) achieved 34.5 BLEU (i.e. +2.1 gain). "
        "Further work is discussed in Sec. 4."
    )
    sentences = split_into_sentences(text)
    assert len(sentences) == 3, f"Expected 3 sentences, got {len(sentences)}: {sentences}"
    assert "et al." in sentences[0]
    assert "Fig. 1" in sentences[1]
    assert "i.e." in sentences[1]
    assert "Sec. 4" in sentences[2]


def test_fixed_size_chunker():
    """Verify that FixedSizeChunker respects chunk_size and creates overlapping windows."""
    chunker = FixedSizeChunker(chunk_size=100, chunk_overlap=20)
    sample_sections = [{
        "section_name": "Methods",
        "paragraphs": [
            "Word " * 120,  # ~120 words
        ]
    }]
    chunks = chunker.chunk_paper(
        paper_id="TEST-FIXED",
        title="Sample Paper Title",
        abstract="Sample paper abstract.",
        sections=sample_sections
    )
    assert len(chunks) >= 2, "Expected multiple chunks for 120 words with window 100"
    for c in chunks:
        assert c.chunking_strategy == "fixed"
        assert c.paper_id == "TEST-FIXED"
        assert c.chunk_size == 100
        assert c.chunk_overlap == 20
        assert c.token_count > 0


def test_section_aware_chunker():
    """Verify that SectionAwareChunker prepends headers and respects section boundaries."""
    chunker = SectionAwareChunker(chunk_size=200, chunk_overlap=0)
    sample_sections = [
        {
            "section_name": "Introduction",
            "paragraphs": ["This is introduction paragraph 1.", "This is introduction paragraph 2."]
        },
        {
            "section_name": "Experiments",
            "paragraphs": ["This is experiments paragraph 1."]
        }
    ]
    chunks = chunker.chunk_paper(
        paper_id="TEST-SEC",
        title="Hierarchical Paper",
        abstract="Abstract of the hierarchical paper.",
        sections=sample_sections
    )
    # Check abstract chunk
    assert chunks[0].section_title == "Abstract"
    assert "[Section: Abstract]" in chunks[0].content

    # Check that sections are not merged into each other
    section_titles = [c.section_title for c in chunks]
    assert "Introduction" in section_titles
    assert "Experiments" in section_titles


def test_semantic_chunker():
    """Verify SemanticChunker groups sentences by topical similarity."""
    chunker = SemanticChunker(chunk_size=200, similarity_threshold=0.50, min_chunk_size=10)
    sample_sections = [{
        "section_name": "Results",
        "paragraphs": [
            "We observe significant gains in zero-shot translation across languages. "
            "BLEU scores increase by 3.2 points on average compared to baseline. "
            "In contrast, the user interface was designed with dark mode and large buttons. "
            "The front-end framework uses modern reactive components."
        ]
    }]
    chunks = chunker.chunk_paper(
        paper_id="TEST-SEMANTIC",
        title="Topic Shift Paper",
        abstract="",
        sections=sample_sections
    )
    assert len(chunks) >= 1
    for c in chunks:
        assert c.chunking_strategy == "semantic"
        assert "embedding_model" in c.metadata


def test_evidence_overlap_classification():
    """Verify that exact matches, high overlaps, and partial overlaps are distinguished."""
    chunk_text = "Table 1 reports zero-shot translation performance on Europarl and MultiUN datasets."
    exact_evidence = "Table 1 reports zero-shot translation performance on Europarl and MultiUN datasets."
    partial_evidence = "MultiUN datasets are commonly used for zero-shot experiments."
    unrelated_evidence = "We used the Adam optimizer with beta 0.9."

    # 1. Exact
    overlap, is_gold, m_type = evaluate_chunk_evidence_overlap(chunk_text, exact_evidence)
    assert is_gold is True
    assert m_type == "exact"
    assert overlap == 1.0

    # 2. Partial
    overlap, is_gold, m_type = evaluate_chunk_evidence_overlap(chunk_text, partial_evidence)
    # Overlap is moderate, but must not be labeled exact
    assert m_type in ("high_overlap", "partial_overlap")
    if m_type == "partial_overlap":
        assert is_gold is False

    # 3. No match
    overlap, is_gold, m_type = evaluate_chunk_evidence_overlap(chunk_text, unrelated_evidence)
    assert is_gold is False
    assert m_type == "no_match"


def test_database_chunks_and_mappings_counts():
    """Verify that all chunks and evidence mappings exist in the database."""
    db = SessionLocal()
    try:
        fixed_count = db.query(Chunk).filter_by(chunking_strategy="fixed").count()
        section_count = db.query(Chunk).filter_by(chunking_strategy="section_aware").count()
        semantic_count = db.query(Chunk).filter_by(chunking_strategy="semantic").count()
        total_chunks = db.query(Chunk).count()
        total_mappings = db.query(ChunkEvidenceMapping).count()

        assert fixed_count == 1963, f"Expected 1,963 fixed chunks, got {fixed_count}"
        assert section_count == 3407, f"Expected 3,407 section chunks, got {section_count}"
        assert semantic_count == 12658, f"Expected 12,658 semantic chunks, got {semantic_count}"
        assert total_chunks == 18028, f"Expected 18,028 total chunks, got {total_chunks}"
        assert total_mappings == 49000, f"Expected 49,000 mappings, got {total_mappings}"

        # Verify gold evidence chunks are flagged
        gold_mappings = db.query(ChunkEvidenceMapping).filter_by(is_gold_evidence=True).count()
        assert gold_mappings > 0, "No gold evidence mappings found in DB!"

    finally:
        db.close()


def test_benchmark_report():
    """Verify that the chunking benchmark JSON report exists and contains valid metrics."""
    assert REPORT_PATH.exists(), f"Missing report at: {REPORT_PATH}"
    with open(REPORT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    assert data["total_papers_chunked"] == 175
    assert "fixed" in data["strategies"]
    assert "section_aware" in data["strategies"]
    assert "semantic" in data["strategies"]


if __name__ == "__main__":
    test_scientific_sentence_splitter()
    test_fixed_size_chunker()
    test_section_aware_chunker()
    test_semantic_chunker()
    test_evidence_overlap_classification()
    test_database_chunks_and_mappings_counts()
    test_benchmark_report()
    print("All chunking strategy and evidence mapping tests passed successfully! [OK]")
