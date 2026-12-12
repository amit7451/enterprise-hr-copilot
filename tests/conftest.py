"""Shared fixtures. Tests never call Gemini or download an embedding model:
they use a deterministic hashing embedder and a scripted fake LLM."""
from __future__ import annotations

import hashlib
import math
import re
from datetime import date, timedelta
from types import SimpleNamespace

import pytest


@pytest.fixture()
def app_env(tmp_path, monkeypatch):
    """Fresh, seeded SQLite database in a temp directory."""
    monkeypatch.setenv("HR_DATA_DIR", str(tmp_path))
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key")
    monkeypatch.setenv("AUTO_INGEST_SAMPLES", "false")
    monkeypatch.setenv("MIN_RELEVANCE", "0.05")
    import authentication.auth as auth
    import config

    monkeypatch.setattr(auth, "PBKDF2_ITERATIONS", 1000)  # fast hashing in tests
    config.reload_settings()
    from database.seed import init_database

    init_database()
    yield tmp_path
    config.get_settings.cache_clear()


@pytest.fixture()
def users(app_env):
    from database import repository

    return {
        name: repository.public_user(repository.get_user_by_username(name))
        for name in ("hr.admin", "priya.sharma", "rahul.verma", "ananya.iyer")
    }


class HashingEmbedder:
    """Deterministic bag-of-words embedder (test double for Sentence Transformers)."""

    DIM = 8192
    STOP = {"the", "a", "an", "of", "to", "and", "or", "in", "is", "are", "for", "on", "be", "i", "my", "can", "how", "what"}

    def _vec(self, text: str) -> list[float]:
        vec = [0.0] * self.DIM
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            if token in self.STOP:
                continue
            vec[int(hashlib.md5(token.encode()).hexdigest(), 16) % self.DIM] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


@pytest.fixture()
def store(app_env):
    from config import get_settings
    from rag.ingestion import ingest_sample_documents
    from rag.vector_store import PolicyVectorStore

    settings = get_settings()
    vector_store = PolicyVectorStore(app_env / "chroma", HashingEmbedder())
    ingest_sample_documents(vector_store, settings.sample_docs_dir)
    return vector_store


class FakeStructured:
    def __init__(self, llm, schema):
        self.llm, self.schema = llm, schema

    def invoke(self, messages):
        name = self.schema.__name__
        self.llm.calls.append(name)
        handler = self.llm.handlers.get(name)
        if handler is None:
            raise AssertionError(f"Unexpected structured LLM call: {name}")
        return handler(messages) if callable(handler) else handler


class FakeLLM:
    """Scripted stand-in for ChatGoogleGenerativeAI (tests only)."""

    def __init__(self, handlers=None, text="Hello! How can I help with HR today?"):
        self.handlers, self.text, self.calls = handlers or {}, text, []

    def with_structured_output(self, schema, **_):
        return FakeStructured(self, schema)

    def invoke(self, messages):
        self.calls.append("text")
        return SimpleNamespace(content=self.text)


def future_workdays(offset_days: int = 30) -> tuple[str, str]:
    """A Monday and the following Tuesday (2 working days), at least ``offset_days`` ahead."""
    d = date.today() + timedelta(days=offset_days)
    while d.weekday() != 0:
        d += timedelta(days=1)
    return d.isoformat(), (d + timedelta(days=1)).isoformat()
