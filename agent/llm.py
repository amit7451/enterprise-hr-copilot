"""Gemini chat model factory."""
from __future__ import annotations

from config import Settings


class LLMConfigError(RuntimeError):
    """Raised when the Gemini API key is missing."""


def build_llm(settings: Settings):
    if not settings.google_api_key:
        raise LLMConfigError(
            "GOOGLE_API_KEY is not set. Add it to your .env file (local) or to Streamlit secrets (cloud)."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    kwargs = {
        "model": settings.gemini_model,
        "google_api_key": settings.google_api_key,
        "max_retries": 2,
        "timeout": 60,
    }
    if settings.gemini_temperature is not None:
        kwargs["temperature"] = settings.gemini_temperature
    return ChatGoogleGenerativeAI(**kwargs)
