"""Central configuration.

Secrets (the Gemini API key) are read from environment variables or Streamlit
secrets only - never from source code. Copy ``.env.example`` to ``.env`` for
local development.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _get(name: str, default: str | None = None) -> str | None:
    """Read a setting from the environment, then from Streamlit secrets."""
    value = os.getenv(name)
    if value:
        return value
    try:  # Streamlit Community Cloud secrets (only when running under Streamlit)
        import streamlit as st

        if name in st.secrets:
            return str(st.secrets[name])
    except Exception:
        pass
    return default


def _as_int(name: str, default: int) -> int:
    try:
        return int(_get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _as_float(name: str, default: float) -> float:
    try:
        return float(_get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _as_bool(name: str, default: bool) -> bool:
    return str(_get(name, str(default))).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # LLM
    google_api_key: str | None
    gemini_model: str
    gemini_temperature: float | None
    # Embeddings / RAG
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_relevance: float
    history_turns: int
    # Storage
    data_dir: Path
    db_path: Path
    chroma_dir: Path
    sample_docs_dir: Path
    log_file: Path
    max_upload_mb: int
    # App
    company_name: str
    auto_ingest_samples: bool
    show_demo_credentials: bool
    onboarding_web_fallback: bool = False


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    data_dir = Path(_get("HR_DATA_DIR") or BASE_DIR / "data")
    temperature = _get("GEMINI_TEMPERATURE")
    return Settings(
        google_api_key=_get("GOOGLE_API_KEY") or _get("GEMINI_API_KEY"),
        gemini_model=_get("GEMINI_MODEL", "gemini-3.5-flash"),
        gemini_temperature=float(temperature) if temperature else None,
        embedding_model=_get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"),
        chunk_size=_as_int("CHUNK_SIZE", 800),
        chunk_overlap=_as_int("CHUNK_OVERLAP", 120),
        top_k=_as_int("RETRIEVAL_TOP_K", 4),
        min_relevance=_as_float("MIN_RELEVANCE", 0.25),
        history_turns=_as_int("HISTORY_TURNS", 6),
        data_dir=data_dir,
        db_path=data_dir / "hr_copilot.db",
        chroma_dir=data_dir / "chroma",
        sample_docs_dir=BASE_DIR / "data" / "sample_docs",
        log_file=data_dir / "logs" / "app.log",
        max_upload_mb=_as_int("MAX_UPLOAD_MB", 10),
        company_name=_get("COMPANY_NAME", "Acme Tech Pvt Ltd (Sample Company)"),
        auto_ingest_samples=_as_bool("AUTO_INGEST_SAMPLES", True),
        show_demo_credentials=_as_bool("SHOW_DEMO_CREDENTIALS", True),
        onboarding_web_fallback=_as_bool("ONBOARDING_WEB_FALLBACK", False),
    )


def reload_settings() -> Settings:
    """Clear the cached settings (used by tests after changing env vars)."""
    get_settings.cache_clear()
    return get_settings()
