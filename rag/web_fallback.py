"""Optional external web fallback adapter for onboarding guidance.

This repository does not bundle an external web search provider (such as Tavily).
When no provider is configured, the adapter reports a graceful unavailable
state without fabricating search results. When an optional provider is plugged in,
results are sanitized and kept strictly separated from official company policies.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal, Protocol
from urllib.parse import urlparse

from utils.logging_config import get_logger, log_event
from utils.security import detect_prompt_injection, sanitize_user_text

logger = get_logger("web_fallback")


@dataclass(frozen=True)
class WebSearchResult:
    title: str
    snippet: str
    url: str
    source_name: str = ""


class WebFallbackProvider(Protocol):
    def search(self, query: str, max_results: int = 3) -> list[WebSearchResult | dict]: ...


@dataclass(frozen=True)
class WebFallbackResult:
    status: Literal["used", "unavailable", "error"]
    results: list[WebSearchResult]
    message: str = ""


def _valid_http_url(url: str) -> str | None:
    cleaned = sanitize_user_text(url, max_chars=500)
    if not cleaned:
        return None
    parsed = urlparse(cleaned)
    if parsed.scheme in {"http", "https"} and parsed.netloc:
        return cleaned
    return None


class WebFallbackAdapter:
    """Thin optional wrapper around a ``WebFallbackProvider``."""

    def __init__(self, provider: WebFallbackProvider | None = None, enabled: bool = False):
        self.provider = provider
        self.enabled = enabled

    @property
    def is_available(self) -> bool:
        return self.provider is not None

    def search(
        self,
        query: str,
        max_results: int = 3,
        *,
        force_enable: bool | None = None,
    ) -> WebFallbackResult:
        is_enabled = self.enabled if force_enable is None else force_enable
        if not is_enabled:
            return WebFallbackResult(
                status="unavailable",
                results=[],
                message="External web fallback is disabled.",
            )
        if self.provider is None:
            return WebFallbackResult(
                status="unavailable",
                results=[],
                message="External web fallback is unavailable because no web search provider is configured.",
            )

        clean_query = sanitize_user_text(query, max_chars=300)
        if not clean_query:
            return WebFallbackResult(
                status="unavailable",
                results=[],
                message="No query provided for external web fallback.",
            )

        try:
            raw_results = self.provider.search(clean_query, max_results=max_results) or []
        except Exception as exc:
            log_event(logger, "web_fallback_failed", logging.WARNING, error=type(exc).__name__)
            return WebFallbackResult(
                status="error",
                results=[],
                message="External web fallback could not be reached right now.",
            )

        validated: list[WebSearchResult] = []
        for entry in raw_results[:max_results]:
            if isinstance(entry, WebSearchResult):
                raw_title, raw_snippet, raw_url, raw_source = (
                    entry.title,
                    entry.snippet,
                    entry.url,
                    entry.source_name,
                )
            elif isinstance(entry, dict):
                raw_title = str(entry.get("title") or "")
                raw_snippet = str(entry.get("snippet") or entry.get("content") or "")
                raw_url = str(entry.get("url") or "")
                raw_source = str(entry.get("source_name") or entry.get("source") or "")
            else:
                continue

            url = _valid_http_url(raw_url)
            title = sanitize_user_text(raw_title, max_chars=160)
            snippet = sanitize_user_text(raw_snippet, max_chars=400)
            if not url or not title or not snippet:
                continue
            if detect_prompt_injection(title) or detect_prompt_injection(snippet):
                continue
            source_name = sanitize_user_text(raw_source, max_chars=80) or urlparse(url).netloc
            validated.append(
                WebSearchResult(title=title, snippet=snippet, url=url, source_name=source_name)
            )

        if not validated:
            return WebFallbackResult(
                status="unavailable",
                results=[],
                message="External web fallback did not return usable results.",
            )

        log_event(logger, "web_fallback_used", results=len(validated))
        return WebFallbackResult(status="used", results=validated)
