"""Configuration module for the scientific QA benchmarking platform."""

from pathlib import Path
from typing import Optional
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env file."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Environment
    ENVIRONMENT: str = "development"

    # Database
    DATABASE_URL: str = f"sqlite:///{BACKEND_DIR.as_posix()}/data/scientific_qa.db"

    # Storage Paths
    DATA_RAW_DIR: Path = BACKEND_DIR / "data" / "raw"
    DATA_PROCESSED_DIR: Path = BACKEND_DIR / "data" / "processed"
    FAISS_INDICES_DIR: Path = BACKEND_DIR / "data" / "faiss_indices"

    # Embeddings
    DEFAULT_EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Generation & Judge
    GENERATOR_PROVIDER: str = "mock"
    GEMINI_API_KEY: Optional[str] = None
    GROQ_API_KEY: Optional[str] = None

    # Server
    HOST: str = "127.0.0.1"
    PORT: int = 8000
    LOG_LEVEL: str = "INFO"

    @field_validator("DATABASE_URL", mode="before")
    @classmethod
    def resolve_sqlite_url(cls, v: str) -> str:
        if isinstance(v, str) and v.startswith("sqlite:///"):
            path_part = v[len("sqlite:///"):]
            # If path does not contain a Windows drive colon or leading root slash, it's relative
            if ":" not in path_part and not path_part.startswith("/") and not path_part.startswith("\\"):
                clean_rel = path_part.lstrip("./")
                abs_path = (BACKEND_DIR / clean_rel).resolve().as_posix()
                return f"sqlite:///{abs_path}"
        return v

    @field_validator("DATA_RAW_DIR", "DATA_PROCESSED_DIR", "FAISS_INDICES_DIR", mode="before")
    @classmethod
    def resolve_paths(cls, v) -> Path:
        if isinstance(v, (str, Path)):
            p = Path(v)
            if not p.is_absolute():
                clean = str(v).lstrip("./")
                return (BACKEND_DIR / clean).resolve()
            return p.resolve()
        return v


settings = Settings()
