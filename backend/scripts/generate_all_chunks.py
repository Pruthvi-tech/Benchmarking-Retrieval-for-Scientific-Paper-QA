"""Script to execute, benchmark, and store all three chunking strategies in SQLite."""

import json
import sys
import time
from pathlib import Path

# Add backend directory to sys.path
backend_dir = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(backend_dir))

from sqlalchemy import func
from app.core.chunking.chunk_evidence_mapper import map_chunks_to_ground_truths
from app.core.chunking.fixed_size import FixedSizeChunker
from app.core.chunking.section_aware import SectionAwareChunker
from app.core.chunking.semantic import SemanticChunker
from app.db.database import SessionLocal
from app.db.models import Chunk, ChunkEvidenceMapping, GroundTruth, Paper, Question

REPORT_PATH = backend_dir / "data" / "processed" / "chunking_benchmark_report.json"


def load_papers_and_ground_truths(db):
    """Load all papers and their associated ground truths from database."""
    print("Loading papers and ground truth evidence from database...")
    papers = db.query(Paper).all()

    # Pre-load ground truths indexed by paper_id
    paper_gts = {}
    for p in papers:
        paper_gts[p.paper_id] = []

    questions = db.query(Question).all()
    q_to_paper = {q.question_id: q.paper_id for q in questions}

    gts = db.query(GroundTruth).all()
    for gt in gts:
        pid = q_to_paper.get(gt.question_id)
        if pid:
            ev_list = json.loads(gt.gold_evidence_spans_json) if gt.gold_evidence_spans_json else []
            paper_gts[pid].append({
                "answer_id": gt.answer_id,
                "question_id": gt.question_id,
                "evidence_spans": ev_list,
                "is_answerable": gt.is_answerable,
            })

    print(f"Loaded {len(papers)} papers and ground truths for {len(gts)} answers.")
    return papers, paper_gts


def run_chunking_strategy(db, chunker, papers, paper_gts, batch_size=50):
    """Run a specific chunking strategy across all papers and persist chunks and evidence mappings."""
    strategy_name = chunker.strategy_name
    print(f"\n{'=' * 65}")
    print(f"EXECUTING STRATEGY: {strategy_name.upper()}")
    print(f"{'=' * 65}")
    print(f"Parameters: chunk_size={chunker.chunk_size}, chunk_overlap={chunker.chunk_overlap}")

    start_time = time.time()

    # Idempotent cleanup: remove existing chunks for this strategy
    db.query(ChunkEvidenceMapping).filter(
        ChunkEvidenceMapping.chunk_id.in_(
            db.query(Chunk.chunk_id).filter_by(chunking_strategy=strategy_name)
        )
    ).delete(synchronize_session=False)

    db.query(Chunk).filter_by(chunking_strategy=strategy_name).delete(synchronize_session=False)
    db.commit()

    all_chunks = []
    all_mappings = []

    total_papers = len(papers)
    for idx, p in enumerate(papers, start=1):
        sections = json.loads(p.full_sections_json) if p.full_sections_json else []
        paper_chunks = chunker.chunk_paper(
            paper_id=p.paper_id,
            title=p.title,
            abstract=p.abstract,
            sections=sections,
        )
        all_chunks.extend(paper_chunks)

        # Map to gold evidence
        gts = paper_gts.get(p.paper_id, [])
        mappings = map_chunks_to_ground_truths(paper_chunks, gts)
        all_mappings.extend(mappings)

        if idx % 50 == 0 or idx == total_papers:
            print(f"  Processed {idx}/{total_papers} papers ({len(all_chunks)} chunks generated)...")

    duration = time.time() - start_time
    print(f"\nWriting {len(all_chunks)} chunks to database...")

    # Bulk insert chunks
    chunk_records = [
        Chunk(
            chunk_id=c.chunk_id,
            paper_id=c.paper_id,
            chunking_strategy=c.chunking_strategy,
            chunk_size=c.chunk_size,
            chunk_overlap=c.chunk_overlap,
            chunk_index=c.chunk_index,
            section_title=c.section_title,
            content=c.content,
            token_count=c.token_count,
        )
        for c in all_chunks
    ]
    db.bulk_save_objects(chunk_records)
    db.commit()

    print(f"Writing {len(all_mappings)} evidence mappings to database...")
    mapping_records = [
        ChunkEvidenceMapping(
            mapping_id=m["mapping_id"],
            chunk_id=m["chunk_id"],
            answer_id=m["answer_id"],
            overlap_ratio=m["overlap_ratio"],
            is_gold_evidence=m["is_gold_evidence"],
            match_type=m["match_type"],
        )
        for m in all_mappings
    ]
    db.bulk_save_objects(mapping_records)
    db.commit()

    # Statistics
    tokens = [c.token_count for c in all_chunks]
    exact_matches = sum(1 for m in all_mappings if m["match_type"] == "exact")
    high_overlap = sum(1 for m in all_mappings if m["match_type"] == "high_overlap")
    partial_overlap = sum(1 for m in all_mappings if m["match_type"] == "partial_overlap")
    gold_count = sum(1 for m in all_mappings if m["is_gold_evidence"])

    stats = {
        "strategy": strategy_name,
        "chunk_size_setting": chunker.chunk_size,
        "chunk_overlap_setting": chunker.chunk_overlap,
        "total_chunks": len(all_chunks),
        "execution_seconds": round(duration, 2),
        "mean_token_count": round(float(sum(tokens) / len(tokens)), 1) if tokens else 0,
        "min_token_count": min(tokens) if tokens else 0,
        "max_token_count": max(tokens) if tokens else 0,
        "evidence_mappings": {
            "total_mapped_pairs": len(all_mappings),
            "exact_matches": exact_matches,
            "high_overlap_matches": high_overlap,
            "partial_overlap_matches": partial_overlap,
            "total_true_gold_chunks": gold_count,
        },
    }

    print(f"\n--- {strategy_name.upper()} RESULTS ---")
    print(f"Total Chunks:           {stats['total_chunks']}")
    print(f"Mean Token Count:       {stats['mean_token_count']} (Min: {stats['min_token_count']}, Max: {stats['max_token_count']})")
    print(f"Total Evidence Mappings:{stats['evidence_mappings']['total_mapped_pairs']}")
    print(f"  - Exact Matches:      {exact_matches}")
    print(f"  - High Overlap (>=50%):{high_overlap}")
    print(f"  - Partial Overlap:    {partial_overlap}")
    print(f"Total True Gold Chunks: {gold_count}")
    print(f"Execution Time:         {duration:.2f}s")

    return stats


def main():
    db = SessionLocal()
    try:
        papers, paper_gts = load_papers_and_ground_truths(db)

        # 1. Strategy 1: Fixed-Size
        fixed_chunker = FixedSizeChunker(chunk_size=512, chunk_overlap=50)
        fixed_stats = run_chunking_strategy(db, fixed_chunker, papers, paper_gts)

        # 2. Strategy 2: Section-Aware
        section_chunker = SectionAwareChunker(chunk_size=512, chunk_overlap=0)
        section_stats = run_chunking_strategy(db, section_chunker, papers, paper_gts)

        # 3. Strategy 3: Semantic
        semantic_chunker = SemanticChunker(
            chunk_size=512,
            chunk_overlap=0,
            model_name="all-MiniLM-L6-v2",
            similarity_threshold=0.50,
            min_chunk_size=40,
        )
        semantic_stats = run_chunking_strategy(db, semantic_chunker, papers, paper_gts)

        # Save benchmark comparison report
        full_report = {
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "total_papers_chunked": len(papers),
            "strategies": {
                "fixed": fixed_stats,
                "section_aware": section_stats,
                "semantic": semantic_stats,
            },
        }

        with open(REPORT_PATH, "w", encoding="utf-8") as f:
            json.dump(full_report, f, indent=2)

        print(f"\nChunking benchmark report saved to: {REPORT_PATH}")
        print("=" * 65)

    finally:
        db.close()


if __name__ == "__main__":
    main()
