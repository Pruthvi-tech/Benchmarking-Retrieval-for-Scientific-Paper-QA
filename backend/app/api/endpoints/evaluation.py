"""Answer Evaluation and Faithfulness Analysis endpoints."""
from __future__ import annotations

from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.core.evaluation.faithfulness_metrics import FaithfulnessEvalResult
from app.db.database import get_db
from app.schemas.api_schemas import (
    EvaluateAnswerRequest,
    EvaluateAnswerResponse,
    FaithfulnessEvaluateRequest,
)
from app.services.artifact_service import artifact_repository
from app.services.rag_service import rag_service

router = APIRouter(tags=["Answer & Faithfulness Evaluation"])


@router.get("/evaluation/answers/benchmarks")
def get_answer_evaluation_benchmarks() -> Dict[str, Any]:
    """Returns saved Step 4.2 extractive oracle matrix plus Step 5.1/5.2 OFAT EM/F1/Precision/Recall metrics."""
    dashboard = artifact_repository.get_dashboard()
    ans_matrix = artifact_repository.get_answer_benchmark_matrix()
    return {
        "step4_2_answer_benchmark_matrix": ans_matrix,
        "historical_progression": dashboard.get("historical_progression"),
        "ofat_answer_evaluation_by_config": [
            {
                "config_id": c["config_id"],
                "experiment_id": c["experiment_id"],
                "chunking_strategy": c["chunking_strategy"],
                "retrieval_method": c["retrieval_method"],
                "embedding_model": c["embedding_model"],
                "top_k": c["top_k"],
                "execution_counts": c["execution_counts"],
                "answer_evaluation": c["answer_evaluation"],
            }
            for c in dashboard.get("configurations", [])
        ],
    }


@router.post("/evaluation/answers/score", response_model=EvaluateAnswerResponse)
def evaluate_answer_against_ground_truth(
    req: EvaluateAnswerRequest,
    db: Session = Depends(get_db),
) -> EvaluateAnswerResponse:
    """Computes EM, F1, Precision, and Recall when ground truth exists, distinguishing custom questions without ground truth."""
    return rag_service.score_answer(db=db, req=req)


@router.get("/faithfulness/saved")
def get_saved_faithfulness_results(experiment_id: Optional[str] = None) -> Dict[str, Any]:
    """Returns saved Step 4.3/5.1 LLM-as-a-Judge faithfulness evaluations without making API calls."""
    summaries = artifact_repository.get_saved_faithfulness_summaries()
    if experiment_id:
        summaries = [s for s in summaries if s["experiment_id"] == experiment_id]
    return {
        "total_experiments_with_faithfulness": len(summaries),
        "experiments": summaries,
    }


@router.post("/faithfulness/evaluate", response_model=FaithfulnessEvalResult)
def evaluate_faithfulness_on_demand(
    req: FaithfulnessEvaluateRequest,
) -> FaithfulnessEvalResult:
    """Explicitly runs faithfulness evaluation for a generated answer against supplied evidence (never called automatically)."""
    return rag_service.evaluate_faithfulness_explicit(req=req)
