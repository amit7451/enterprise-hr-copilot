"""State shared by all nodes of the HR Copilot graph."""
from __future__ import annotations

import operator
from typing import Annotated, TypedDict


class HRState(TypedDict, total=False):
    # --- conversation memory (persisted per thread by the LangGraph checkpointer)
    messages: Annotated[list[dict], operator.add]   # [{"role": "user"|"assistant", "content": str}]
    leave_draft: dict | None        # leave details collected over several turns
    pending_action: dict | None     # leave request waiting for the employee's yes/no

    # --- per-turn values (reset by the caller on every turn)
    user: dict                      # authenticated user from the session - never from the LLM
    query: str
    intent: str
    extracted: dict                 # fields pulled out of the message by the classifier
    confirmation: str               # "yes" | "no" | ""
    standalone_query: str
    retrieved: list[dict]
    tool_result: dict | None
    error: str
    response: str
    sources: list[dict]
    trace: list[str]
    onboarding_checklist: dict | None
    web_results: list[dict]
    web_fallback_status: str
