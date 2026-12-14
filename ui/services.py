"""Builds the long-lived services (vector store, LangGraph agent) once per server process."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import streamlit as st

from agent.graph import HRCopilotAgent
from agent.llm import LLMConfigError, build_llm
from config import Settings, get_settings
from database.seed import init_database
from rag.embeddings import Embedder, SentenceTransformerEmbedder
from rag.ingestion import ingest_missing_sample_documents, ingest_sample_documents
from rag.vector_store import PolicyVectorStore
from utils.logging_config import get_logger, log_event, setup_logging

logger = get_logger("services")


@dataclass
class Services:
    settings: Settings
    store: PolicyVectorStore
    agent: HRCopilotAgent | None
    agent_error: str | None = None   # shown in the chat UI when the agent is unavailable
    kb_error: str | None = None      # shown on the Documents page if sample ingestion failed


def load_sample_documents(store: PolicyVectorStore, settings: Settings) -> int:
    results = ingest_sample_documents(
        store, settings.sample_docs_dir, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )
    return len(results)


def build_services(settings: Settings, embedder: Embedder | None = None, llm=None) -> Services:
    """Create the database, vector store and agent. ``embedder``/``llm`` can be injected (tests)."""
    init_database()
    store = PolicyVectorStore(settings.chroma_dir, embedder or SentenceTransformerEmbedder(settings.embedding_model))

    kb_error = None
    if settings.auto_ingest_samples:
        try:
            if store.is_empty():
                count = load_sample_documents(store, settings)
            else:
                count = len(
                    ingest_missing_sample_documents(
                        store,
                        settings.sample_docs_dir,
                        chunk_size=settings.chunk_size,
                        chunk_overlap=settings.chunk_overlap,
                    )
                )
            if count:
                log_event(logger, "sample_documents_loaded", count=count)
        except Exception as exc:  # e.g. the embedding model could not be downloaded
            kb_error = f"Sample documents could not be indexed ({type(exc).__name__}: {exc})"
            log_event(logger, "sample_ingest_failed", logging.ERROR, error=type(exc).__name__)

    agent, agent_error = None, None
    try:
        agent = HRCopilotAgent(llm or build_llm(settings), store, settings)
    except LLMConfigError as exc:
        agent_error = str(exc)
    except Exception as exc:
        agent_error = f"Could not initialise the Gemini client ({type(exc).__name__})."
        log_event(logger, "llm_init_failed", logging.ERROR, error=type(exc).__name__)
    return Services(settings, store, agent, agent_error, kb_error)


@st.cache_resource(show_spinner="Starting HR Copilot (the first run downloads the embedding model, ~90 MB)...")
def get_services() -> Services:
    setup_logging()
    return build_services(get_settings())
