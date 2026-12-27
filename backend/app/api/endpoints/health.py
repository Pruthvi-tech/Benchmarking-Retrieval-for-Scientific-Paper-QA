"""System health and safe configuration metadata endpoints."""
from __future__ import annotations

import os
from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import settings
from app.db.database import get_db
from app.db.models import Chunk, Experiment, Paper, Question
from app.schemas.api_schemas import (
    ConfigMetadataResponse,
    EmbeddingModelReadiness,
    HealthStatusResponse,
)
from app.services.safeguards import (
    DEFAULT_GEMINI_MIN_INTERVAL_SECONDS,
    DEFAULT_GEMINI_MODEL,
    EMBEDDING_CHUNKING_MATRIX,
    SUPPORTED_CHUNKING_STRATEGIES,
    SUPPORTED_EMBEDDING_MODELS,
    SUPPORTED_GENERATION_MODES,
    SUPPORTED_RETRIEVAL_METHODS,
    get_faiss_readiness_summary,
)

router = APIRouter(tags=["System & Health"])


def _has_secret(value: str | None, env_name: str) -> bool:
    raw = value or os.environ.get(env_name)
    return bool(raw and str(raw).strip())


@router.get("/health", response_model=HealthStatusResponse)
def health_check(db: Session = Depends(get_db)) -> HealthStatusResponse:
    """Reports backend health, SQLite readiness, FAISS index availability, and provider availability without secrets."""
    db_ok = True
    counts = {"papers": 0, "questions": 0, "chunks": 0, "experiments": 0}
    try:
        db.execute(text("SELECT 1"))
        counts = {
            "papers": db.query(Paper).count(),
            "questions": db.query(Question).count(),
            "chunks": db.query(Chunk).count(),
            "experiments": db.query(Experiment).count(),
        }
    except Exception:
        db_ok = False

    faiss_rows = [
        EmbeddingModelReadiness(**row) for row in get_faiss_readiness_summary()
    ]
    gemini_ready = _has_secret(settings.GEMINI_API_KEY, "GEMINI_API_KEY")
    groq_ready = _has_secret(settings.GROQ_API_KEY, "GROQ_API_KEY")

    return HealthStatusResponse(
        status="ok" if db_ok else "degraded",
        environment=settings.ENVIRONMENT,
        database_available=db_ok,
        database_counts=counts,
        embeddings_and_indices=faiss_rows,
        generator_providers={
            "configured_provider": settings.GENERATOR_PROVIDER,
            "extractive_offline": {"available": True},
            "gemini": {
                "available": gemini_ready,
                "default_model": DEFAULT_GEMINI_MODEL,
                "min_interval_seconds": DEFAULT_GEMINI_MIN_INTERVAL_SECONDS,
            },
            "groq": {"available": groq_ready},
        },
        gemini_rate_limit_min_interval_seconds=DEFAULT_GEMINI_MIN_INTERVAL_SECONDS,
        bulk_experiments_auto_start=False,
    )


@router.get("/config", response_model=ConfigMetadataResponse)
def get_config_metadata() -> ConfigMetadataResponse:
    """Returns supported backend capabilities and safe settings metadata (never exposes API keys)."""
    return ConfigMetadataResponse(
        environment=settings.ENVIRONMENT,
        supported_chunking_strategies=sorted(SUPPORTED_CHUNKING_STRATEGIES),
        supported_retrieval_methods=sorted(SUPPORTED_RETRIEVAL_METHODS),
        supported_embedding_models=list(SUPPORTED_EMBEDDING_MODELS),
        embedding_chunking_matrix=EMBEDDING_CHUNKING_MATRIX,
        supported_generation_modes=list(SUPPORTED_GENERATION_MODES),
        default_embedding_model=settings.DEFAULT_EMBEDDING_MODEL,
        default_generation_mode="extractive",
        default_gemini_model=DEFAULT_GEMINI_MODEL,
        gemini_configured=_has_secret(settings.GEMINI_API_KEY, "GEMINI_API_KEY"),
        groq_configured=_has_secret(settings.GROQ_API_KEY, "GROQ_API_KEY"),
        gemini_min_interval_seconds=DEFAULT_GEMINI_MIN_INTERVAL_SECONDS,
        default_top_k=5,
        max_top_k=20,
        default_max_context_tokens=1800,
        bulk_experiments_auto_start=False,
    )
