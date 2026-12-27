"""Retrieval Analysis endpoints (retrieval-only search, saved 606q benchmarks, strategy comparisons)."""
from __future__ import annotations

from typing import Any, Dict
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.api_schemas import RetrieveEvidenceRequest, RetrieveEvidenceResponse
from app.services.artifact_service import artifact_repository
from app.services.rag_service import rag_service

router = APIRouter(prefix="/retrieval", tags=["Retrieval Analysis"])


@router.post("/search", response_model=RetrieveEvidenceResponse)
def retrieve_evidence_without_llm(
    req: RetrieveEvidenceRequest,
    db: Session = Depends(get_db),
) -> RetrieveEvidenceResponse:
    """Retrieves ranked scientific-paper chunks without invoking Gemini or any answer generator."""
    return rag_service.retrieve_only(db=db, req=req)


@router.get("/benchmarks")
def get_saved_retrieval_benchmarks() -> Dict[str, Any]:
    """Returns frozen Step 4.1 606-question retrieval benchmarks, multi-chunk diagnostic, and OFAT retrieval results."""
    return {
        "frozen_step4_1_matrix": artifact_repository.get_retrieval_matrix(),
        "supplementary_multichunk_diagnostic": artifact_repository.get_multichunk_matrix(),
        "ofat_corrected_retrieval": artifact_repository.get_ofat_retrieval_corrected(),
    }


@router.get("/comparisons")
def get_retrieval_strategy_comparisons() -> Dict[str, Any]:
    """Returns OFAT retrieval comparisons across Group A/B/C/D and before/after dense IDSelectorArray fix."""
    dashboard = artifact_repository.get_dashboard()
    corrected = artifact_repository.get_ofat_retrieval_corrected()
    return {
        "cohort_summary": {
            "full_corpus_questions": dashboard.get("overview", {}).get("full_retrieval_corpus_size"),
            "common_single_chunk_broad_606": dashboard.get("overview", {}).get("common_single_chunk_broad_cohort_606"),
            "pilot_20_questions": dashboard.get("overview", {}).get("generation_cohort_size"),
            "common_single_chunk_broad_20": dashboard.get("overview", {}).get("common_single_chunk_broad_cohort_20"),
            "supplementary_semantic_fragmented": dashboard.get("overview", {}).get("supplementary_semantic_fragmented_cohort"),
        },
        "groups_comparison": dashboard.get("groups_comparison"),
        "full_606_tables_by_group": (corrected.get("full_corpus_606") or {}).get("tables_by_group"),
        "pilot_20_tables_by_group": (corrected.get("pilot_20_cohort") or {}).get("tables_by_group"),
        "dense_retrieval_bugfix_impact": dashboard.get("dense_retrieval_bugfix_impact"),
    }
