"""Experiments & Step 5.2 Research Comparison Dashboard endpoints."""
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session, selectinload

from app.db.database import get_db
from app.db.models import Experiment, ExperimentResult, GroundTruth, Question
from app.services.artifact_service import artifact_repository

router = APIRouter(prefix="/experiments", tags=["Experiments & Dashboard"])


def _safe_json(raw: Optional[str], fallback: Any):
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def _serialize_experiment(exp: Experiment) -> Dict[str, Any]:
    return {
        "experiment_id": exp.experiment_id,
        "experiment_name": exp.experiment_name,
        "created_at": exp.created_at,
        "chunking_strategy": exp.chunking_strategy,
        "chunk_size": exp.chunk_size,
        "chunk_overlap": exp.chunk_overlap,
        "retrieval_method": exp.retrieval_method,
        "embedding_model": exp.embedding_model,
        "top_k": exp.top_k,
        "generator_model": exp.generator_model,
        "status": exp.status,
        "notes": exp.notes,
        "metrics_summary": _safe_json(exp.metrics_summary_json, None),
    }


@router.get("")
def list_experiments(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Lists all completed OFAT and historical pilot experiments stored in SQLite."""
    exps = db.query(Experiment).order_by(Experiment.created_at.desc()).all()
    items = [_serialize_experiment(e) for e in exps]
    return {
        "total_experiments": len(items),
        "experiments": items,
    }


@router.get("/analysis/dashboard")
def get_step5_2_dashboard() -> Dict[str, Any]:
    """Serves the saved Step 5.2 research analysis dashboard JSON without regenerating or calling Gemini."""
    return artifact_repository.get_dashboard()


@router.get("/analysis/comparisons")
def get_research_comparisons_and_findings() -> Dict[str, Any]:
    """Exposes OFAT Group A/B/C/D comparisons, cross-dimensional tradeoffs, rankings, findings, and limitations."""
    dashboard = artifact_repository.get_dashboard()
    ofat_report = artifact_repository.get_ofat_comparison_report()
    return {
        "overview": dashboard.get("overview"),
        "groups_comparison": dashboard.get("groups_comparison"),
        "cross_dimensional_relationships": dashboard.get("cross_dimensional_relationships"),
        "rankings": dashboard.get("rankings"),
        "hypothesis_verification": dashboard.get("hypothesis_verification"),
        "research_limitations": dashboard.get("research_limitations"),
        "historical_progression": dashboard.get("historical_progression"),
        "dense_retrieval_bugfix_impact": dashboard.get("dense_retrieval_bugfix_impact"),
        "disclosures": ofat_report.get("disclosures", []),
    }


@router.get("/{experiment_id}")
def get_experiment_detail(experiment_id: str, db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Returns full configuration and aggregate metrics summary for a single saved experiment."""
    exp = db.query(Experiment).filter_by(experiment_id=experiment_id).first()
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")

    result_count = db.query(ExperimentResult).filter_by(experiment_id=experiment_id).count()
    out = _serialize_experiment(exp)
    out["stored_result_count"] = result_count
    return out


@router.get("/{experiment_id}/results")
def get_experiment_results(
    experiment_id: str,
    page: int = Query(default=1, ge=1),
    page_size: int = Query(default=20, ge=1, le=100),
    question_type: Optional[str] = Query(default=None, description="Optional filter: extractive, abstractive, yes_no, unanswerable"),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    """Returns paginated per-question results for an experiment paired with question metadata and reference answers."""
    exp = db.query(Experiment).filter_by(experiment_id=experiment_id).first()
    if exp is None:
        raise HTTPException(status_code=404, detail=f"Experiment '{experiment_id}' not found.")

    q = (
        db.query(ExperimentResult)
        .join(Question, ExperimentResult.question_id == Question.question_id)
        .options(selectinload(ExperimentResult.question).selectinload(Question.ground_truths))
        .filter(ExperimentResult.experiment_id == experiment_id)
    )
    if question_type and question_type.strip():
        q = q.filter(Question.question_type == question_type.strip())

    total = q.count()
    total_pages = max(1, math.ceil(total / page_size)) if total > 0 else 1
    offset = (page - 1) * page_size
    rows = q.order_by(ExperimentResult.result_id).offset(offset).limit(page_size).all()

    items: List[Dict[str, Any]] = []
    for r in rows:
        q_obj = r.question
        refs = [gt.reference_answer for gt in (q_obj.ground_truths if q_obj else [])]
        rat = r.faithfulness_rationale or ""
        execution_meta = None
        if rat.startswith("STATUS:"):
            execution_meta = rat
        items.append({
            "result_id": r.result_id,
            "experiment_id": r.experiment_id,
            "question_id": r.question_id,
            "paper_id": q_obj.paper_id if q_obj else None,
            "question_text": q_obj.question_text if q_obj else None,
            "question_type": q_obj.question_type if q_obj else None,
            "retrieved_chunk_ids": _safe_json(r.retrieved_chunk_ids_json, []),
            "recall_at_1": r.recall_at_1,
            "recall_at_3": r.recall_at_3,
            "recall_at_5": r.recall_at_5,
            "recall_at_10": r.recall_at_10,
            "reciprocal_rank": r.reciprocal_rank,
            "generated_answer": r.generated_answer,
            "reference_answers": refs,
            "exact_match": r.exact_match,
            "token_f1": r.token_f1,
            "faithfulness_score": None if rat.startswith(("STATUS:", "GENERATION_FAILED:", "BUDGET_STOPPED:")) else r.faithfulness_score,
            "faithfulness_rationale": None if rat.startswith(("STATUS:", "GENERATION_FAILED:", "BUDGET_STOPPED:")) else rat,
            "execution_note": execution_meta,
        })

    return {
        "experiment_id": experiment_id,
        "experiment_name": exp.experiment_name,
        "total": total,
        "page": page,
        "page_size": page_size,
        "total_pages": total_pages,
        "items": items,
    }
