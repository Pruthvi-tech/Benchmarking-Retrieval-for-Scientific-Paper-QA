"""Corpus Explorer API endpoints (statistics, paginated papers, search, sections, benchmark questions)."""
from __future__ import annotations

import json
import math
from typing import Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_
from sqlalchemy.orm import Session, selectinload

from app.db.database import get_db
from app.db.models import Chunk, Experiment, GroundTruth, Paper, Question
from app.schemas.api_schemas import (
    BenchmarkQuestionItem,
    CorpusStatsResponse,
    GroundTruthItem,
    PaginatedPapersResponse,
    PaperDetailResponse,
    PaperQuestionsResponse,
    PaperSummary,
)

router = APIRouter(prefix="/corpus", tags=["Corpus Explorer"])


def _safe_json_loads(raw: Optional[str], fallback):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


@router.get("/stats", response_model=CorpusStatsResponse)
def get_corpus_stats(db: Session = Depends(get_db)) -> CorpusStatsResponse:
    """Returns frozen scientific-paper corpus & benchmark summary statistics."""
    chunks_by_strategy = {
        strat: int(cnt)
        for strat, cnt in db.query(Chunk.chunking_strategy, func.count(Chunk.chunk_id))
        .group_by(Chunk.chunking_strategy)
        .all()
    }
    questions_by_type = {
        qtype: int(cnt)
        for qtype, cnt in db.query(Question.question_type, func.count(Question.question_id))
        .group_by(Question.question_type)
        .all()
    }
    papers_by_split = {
        split: int(cnt)
        for split, cnt in db.query(Paper.split, func.count(Paper.paper_id))
        .group_by(Paper.split)
        .all()
    }

    return CorpusStatsResponse(
        total_papers=db.query(Paper).count(),
        total_questions=db.query(Question).count(),
        total_ground_truths=db.query(GroundTruth).count(),
        total_chunks=db.query(Chunk).count(),
        chunks_by_strategy=chunks_by_strategy,
        questions_by_type=questions_by_type,
        papers_by_split=papers_by_split,
        total_experiments=db.query(Experiment).count(),
        completed_experiments=db.query(Experiment).filter_by(status="completed").count(),
    )


@router.get("/papers", response_model=PaginatedPapersResponse)
def list_papers(
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    search: Optional[str] = Query(default=None, description="Case-insensitive filter against paper title, paper_id, or abstract."),
    split: Optional[str] = Query(default=None, description="Optional dataset split filter (e.g. 'dev', 'test', 'train')."),
    db: Session = Depends(get_db),
) -> PaginatedPapersResponse:
    """Returns a paginated, searchable list of papers from the frozen QASPER corpus."""
    query = db.query(Paper)
    if split:
        query = query.filter(Paper.split == split.strip())
    if search and search.strip():
        term = f"%{search.strip()}%"
        query = query.filter(
            or_(
                Paper.title.ilike(term),
                Paper.paper_id.ilike(term),
                Paper.abstract.ilike(term),
                Paper.metadata_json.ilike(term),
            )
        )

    total = query.count()
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size
    papers = query.order_by(Paper.paper_id).offset(offset).limit(page_size).all()

    q_counts: Dict[str, int] = {}
    if papers:
        pids = [p.paper_id for p in papers]
        q_counts = {
            pid: int(cnt)
            for pid, cnt in db.query(Question.paper_id, func.count(Question.question_id))
            .filter(Question.paper_id.in_(pids))
            .group_by(Question.paper_id)
            .all()
        }

    items: List[PaperSummary] = []
    for p in papers:
        abs_text = p.abstract or ""
        preview = abs_text if len(abs_text) <= 280 else abs_text[:277].rstrip() + "..."
        items.append(
            PaperSummary(
                paper_id=p.paper_id,
                title=p.title,
                abstract_preview=preview,
                split=p.split,
                question_count=q_counts.get(p.paper_id, 0),
                metadata=_safe_json_loads(p.metadata_json, {}),
                created_at=p.created_at,
            )
        )

    return PaginatedPapersResponse(
        total=total,
        page=page,
        page_size=page_size,
        total_pages=total_pages,
        items=items,
    )


@router.get("/papers/{paper_id}", response_model=PaperDetailResponse)
def get_paper_detail(paper_id: str, db: Session = Depends(get_db)) -> PaperDetailResponse:
    """Returns full paper abstract, sections, metadata, and chunk counts by strategy."""
    paper = db.query(Paper).filter_by(paper_id=paper_id).first()
    if paper is None:
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")

    chunk_counts = {
        strat: int(cnt)
        for strat, cnt in db.query(Chunk.chunking_strategy, func.count(Chunk.chunk_id))
        .filter(Chunk.paper_id == paper_id)
        .group_by(Chunk.chunking_strategy)
        .all()
    }
    q_count = db.query(Question).filter(Question.paper_id == paper_id).count()

    return PaperDetailResponse(
        paper_id=paper.paper_id,
        title=paper.title,
        abstract=paper.abstract,
        split=paper.split,
        metadata=_safe_json_loads(paper.metadata_json, {}),
        full_sections=_safe_json_loads(paper.full_sections_json, []),
        question_count=q_count,
        chunk_counts_by_strategy=chunk_counts,
    )


@router.get("/papers/{paper_id}/questions", response_model=PaperQuestionsResponse)
def get_paper_questions(paper_id: str, db: Session = Depends(get_db)) -> PaperQuestionsResponse:
    """Returns frozen benchmark questions and multi-annotator ground truths for a selected paper."""
    paper = db.query(Paper).filter_by(paper_id=paper_id).first()
    if paper is None:
        raise HTTPException(status_code=404, detail=f"Paper '{paper_id}' not found.")

    questions = (
        db.query(Question)
        .options(selectinload(Question.ground_truths))
        .filter(Question.paper_id == paper_id)
        .order_by(Question.question_id)
        .all()
    )

    out_questions: List[BenchmarkQuestionItem] = []
    for q in questions:
        gts = [
            GroundTruthItem(
                answer_id=gt.answer_id,
                reference_answer=gt.reference_answer,
                answer_type=gt.answer_type or "extractive",
                is_answerable=bool(gt.is_answerable),
                gold_evidence_spans=_safe_json_loads(gt.gold_evidence_spans_json, []),
            )
            for gt in q.ground_truths
        ]
        out_questions.append(
            BenchmarkQuestionItem(
                question_id=q.question_id,
                paper_id=q.paper_id,
                question_text=q.question_text,
                question_type=q.question_type,
                ground_truths=gts,
            )
        )

    return PaperQuestionsResponse(
        paper_id=paper.paper_id,
        paper_title=paper.title,
        total_questions=len(out_questions),
        questions=out_questions,
    )
