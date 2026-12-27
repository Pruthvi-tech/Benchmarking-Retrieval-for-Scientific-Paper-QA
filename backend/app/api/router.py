"""Main API v1 router aggregating all modular endpoint routers."""
from __future__ import annotations

from fastapi import APIRouter

from app.api.endpoints import (
    corpus,
    evaluation,
    experiments,
    health,
    human_validation,
    qa,
    retrieval,
)

api_router = APIRouter(prefix="/api/v1")

api_router.include_router(health.router)
api_router.include_router(corpus.router)
api_router.include_router(qa.router)
api_router.include_router(retrieval.router)
api_router.include_router(evaluation.router)
api_router.include_router(experiments.router)
api_router.include_router(human_validation.router)
