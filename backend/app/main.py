"""FastAPI Backend Application Entrypoint for Benchmarking Retrieval for Scientific-Paper QA."""
from __future__ import annotations

from contextlib import asynccontextmanager
import os
from typing import Dict, List
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import text

from app.api.router import api_router
from app.config import settings
from app.db.database import engine, init_db


def _get_cors_origins() -> List[str]:
    env_origins = os.environ.get("CORS_ORIGINS")
    if env_origins and env_origins.strip():
        return [o.strip() for o in env_origins.split(",") if o.strip()]
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8080",
        "http://127.0.0.1:8080",
    ]


@asynccontextmanager
async def lifespan(_: FastAPI):
    """Lightweight startup hook: ensures SQLite schema exists without running any Gemini or bulk jobs."""
    init_db(drop_existing=False)
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    yield


def create_app() -> FastAPI:
    """Creates and configures the modular FastAPI application."""
    app = FastAPI(
        title="Scientific-Paper QA RAG Benchmarking API",
        version="1.0.0",
        description=(
            "Production-oriented REST API exposing the QASPER scientific corpus, retrieval engines "
            "(BM25, Dense FAISS, Hybrid RRF), extractive and Gemini QA pipelines, saved Step 4.1-5.2 "
            "evaluation benchmarks, and blind human validation studio. Bulk experiments never run at startup."
        ),
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=_get_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router)

    @app.get("/", tags=["System & Health"])
    def root() -> Dict[str, object]:
        return {
            "service": "Scientific-Paper QA RAG Benchmarking API",
            "version": "1.0.0",
            "environment": settings.ENVIRONMENT,
            "docs_url": "/docs",
            "openapi_url": "/openapi.json",
            "health_url": "/api/v1/health",
            "bulk_experiments_auto_start": False,
        }

    return app


app = create_app()
