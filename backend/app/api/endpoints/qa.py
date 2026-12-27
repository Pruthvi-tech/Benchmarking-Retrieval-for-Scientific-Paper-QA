"""Single-question Research QA endpoint using the existing RAG pipeline."""
from __future__ import annotations

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.schemas.api_schemas import RAGQuestionRequest, RAGQuestionResponse
from app.services.rag_service import rag_service

router = APIRouter(prefix="/qa", tags=["Research Question Answering"])


@router.post("/ask", response_model=RAGQuestionResponse)
def ask_scientific_question(
    req: RAGQuestionRequest,
    db: Session = Depends(get_db),
) -> RAGQuestionResponse:
    """Runs single-question retrieval + grounded answer generation (extractive offline or Gemini).

    Requires at most one generation API call when generation_mode='gemini' and never
    invokes LLM faithfulness judging automatically.
    """
    return rag_service.ask_question(db=db, req=req)
