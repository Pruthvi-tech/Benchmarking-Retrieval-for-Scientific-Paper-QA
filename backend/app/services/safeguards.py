"""Validation, credential redaction, and global Gemini API rate-limit safeguards."""
from __future__ import annotations

import threading
import time
from typing import Callable, Dict, List, Optional, Tuple
from fastapi import HTTPException

from app.config import settings
from app.core.evaluation.llm_judge import (
    BaseLLMJudgeAdapter,
    JudgeConfig,
)
from app.core.generation.rag_pipeline import (
    SUPPORTED_CHUNKING_STRATEGIES,
    SUPPORTED_RETRIEVAL_METHODS,
    check_embedding_index_readiness,
)

DEFAULT_GEMINI_MIN_INTERVAL_SECONDS = 6.05
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

# Strictly enumerate built embedding models & supported chunking strategies
EMBEDDING_CHUNKING_MATRIX: Dict[str, List[str]] = {
    "all-MiniLM-L6-v2": ["fixed", "section_aware", "semantic"],
    "BAAI/bge-small-en-v1.5": ["section_aware"],
}
SUPPORTED_EMBEDDING_MODELS: Tuple[str, ...] = tuple(EMBEDDING_CHUNKING_MATRIX.keys())
SUPPORTED_GENERATION_MODES: Tuple[str, ...] = ("extractive", "gemini")


def validate_retrieval_configuration(
    chunking_strategy: str,
    retrieval_method: str,
    embedding_model: str,
    top_k: int = 5,
) -> None:
    """Strictly validates retrieval configuration and rejects unsupported combinations without fallback."""
    if chunking_strategy not in SUPPORTED_CHUNKING_STRATEGIES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported chunking_strategy '{chunking_strategy}'. "
                f"Allowed values: {sorted(SUPPORTED_CHUNKING_STRATEGIES)}."
            ),
        )
    if retrieval_method not in SUPPORTED_RETRIEVAL_METHODS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported retrieval_method '{retrieval_method}'. "
                f"Allowed values: {sorted(SUPPORTED_RETRIEVAL_METHODS)}."
            ),
        )
    if embedding_model not in EMBEDDING_CHUNKING_MATRIX:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Unsupported embedding_model '{embedding_model}'. "
                f"Supported models: {list(SUPPORTED_EMBEDDING_MODELS)}."
            ),
        )
    if top_k < 1 or top_k > 20:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid top_k={top_k}. Must be between 1 and 20.",
        )

    if retrieval_method in ("dense", "hybrid"):
        allowed_for_emb = EMBEDDING_CHUNKING_MATRIX[embedding_model]
        if chunking_strategy not in allowed_for_emb:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported combination: embedding_model='{embedding_model}' does not have a pre-built "
                    f"FAISS index for chunking_strategy='{chunking_strategy}'. "
                    f"Supported chunking strategies for '{embedding_model}': {allowed_for_emb}."
                ),
            )
        try:
            check_embedding_index_readiness(chunking_strategy, retrieval_method, embedding_model)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc


def validate_generation_mode(generation_mode: str) -> str:
    """Normalizes and validates requested generation mode without silent substitution."""
    raw = (generation_mode or "").strip().lower()
    alias_map = {
        "extractive": "extractive",
        "extractive_baseline": "extractive",
        "offline": "extractive",
        "gemini": "gemini",
        "llm": "gemini",
        "llm_rag": "gemini",
    }
    if raw not in alias_map:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported generation_mode '{generation_mode}'. Choose 'extractive' or 'gemini'.",
        )
    return alias_map[raw]


def redact_sensitive_text(message: Optional[str]) -> str:
    """Defensively redacts configured API keys from any surfaced message."""
    txt = str(message or "")
    for secret in (settings.GEMINI_API_KEY, settings.GROQ_API_KEY):
        if secret and len(secret.strip()) >= 6:
            txt = txt.replace(secret.strip(), "[REDACTED]")
    return txt


class GlobalGeminiRateLimiter:
    """Thread-safe shared safeguard enforcing >= 6.05s between Gemini request starts."""

    def __init__(
        self,
        min_interval_seconds: float = DEFAULT_GEMINI_MIN_INTERVAL_SECONDS,
        monotonic_fn: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ):
        self.min_interval_seconds = float(min_interval_seconds)
        self._monotonic = monotonic_fn
        self._sleep = sleep_fn
        self._lock = threading.Lock()
        self._last_request_start_ts: Optional[float] = None
        self.total_requests_started: int = 0

    def wait_for_slot(self) -> float:
        """Waits until the minimum interval has elapsed since the previous Gemini request start."""
        with self._lock:
            slept = 0.0
            now = self._monotonic()
            if self._last_request_start_ts is not None:
                elapsed = now - self._last_request_start_ts
                remaining = self.min_interval_seconds - elapsed
                if remaining > 0:
                    self._sleep(remaining)
                    slept = remaining
            self._last_request_start_ts = self._monotonic()
            self.total_requests_started += 1
            return slept

    def reset_for_tests(self) -> None:
        with self._lock:
            self._last_request_start_ts = None
            self.total_requests_started = 0


global_gemini_rate_limiter = GlobalGeminiRateLimiter(
    min_interval_seconds=DEFAULT_GEMINI_MIN_INTERVAL_SECONDS
)


class PacedLLMAdapter(BaseLLMJudgeAdapter):
    """Wraps a real or mock adapter with global Gemini rate-limit spacing."""

    def __init__(
        self,
        inner: BaseLLMJudgeAdapter,
        rate_limiter: Optional[GlobalGeminiRateLimiter] = None,
    ):
        self._inner = inner
        self._rate_limiter = rate_limiter or global_gemini_rate_limiter
        self.last_usage_metadata = None

    @property
    def provider_name(self) -> str:
        return self._inner.provider_name

    @property
    def evaluation_mode(self) -> str:
        return self._inner.evaluation_mode

    def is_configured(self) -> bool:
        return self._inner.is_configured()

    def invoke_raw(self, system_prompt: str, user_prompt: str, config: JudgeConfig) -> str:
        if self._inner.evaluation_mode == "real" and self._inner.provider_name == "gemini":
            self._rate_limiter.wait_for_slot()
        raw = self._inner.invoke_raw(system_prompt=system_prompt, user_prompt=user_prompt, config=config)
        self.last_usage_metadata = getattr(self._inner, "last_usage_metadata", None)
        return raw


def get_faiss_readiness_summary() -> List[Dict[str, object]]:
    """Checks pre-built FAISS index availability on disk cleanly without loading models."""
    rows: List[Dict[str, object]] = []
    for emb, allowed_strategies in EMBEDDING_CHUNKING_MATRIX.items():
        clean = emb.replace("/", "_").replace("\\", "_")
        built: Dict[str, bool] = {}
        for strat in sorted(SUPPORTED_CHUNKING_STRATEGIES):
            if emb == settings.DEFAULT_EMBEDDING_MODEL:
                idx_path = settings.FAISS_INDICES_DIR / f"{strat}_{clean}.faiss"
            else:
                idx_path = settings.FAISS_INDICES_DIR.parent / "faiss_indices_alt" / clean / f"{strat}_{clean}.faiss"
            built[strat] = idx_path.exists()
        rows.append({
            "embedding_model": emb,
            "supported_chunking_strategies": allowed_strategies,
            "built_indices": built,
        })
    return rows
