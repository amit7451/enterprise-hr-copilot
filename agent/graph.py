"""LangGraph workflow: one stateful HR Copilot agent with conditional routing."""
from __future__ import annotations

import logging
import time

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import GENERIC_ERROR, HRCopilotNodes
from agent.schemas import TOOL_INTENTS
from agent.state import HRState
from config import Settings
from rag import onboarding
from rag.vector_store import PolicyVectorStore
from rag.web_fallback import WebFallbackAdapter
from utils.logging_config import get_logger, log_event
from utils.security import sanitize_user_text

logger = get_logger("graph")


def route_after_classification(state: HRState) -> str:
    """Conditional routing based on the classified intent."""
    if state.get("response"):  # already answered (blocked or empty input)
        return "generate_response"
    intent = state.get("intent")
    if intent == "policy_question":
        return "policy_retrieval"
    if intent == "onboarding_question":
        return "onboarding_checklist"
    if intent in TOOL_INTENTS:
        return "hr_tools"
    return "generate_response"  # general_hr_query


def build_graph(
    llm,
    store: PolicyVectorStore,
    settings: Settings,
    checkpointer=None,
    web_fallback: WebFallbackAdapter | None = None,
    *,
    nodes: HRCopilotNodes | None = None,
):
    nodes = nodes or HRCopilotNodes(llm, store, settings, web_fallback=web_fallback)
    graph = StateGraph(HRState)
    graph.add_node("classify_intent", nodes.classify_intent)
    graph.add_node("policy_retrieval", nodes.policy_retrieval)
    graph.add_node("onboarding_checklist", nodes.onboarding_checklist)
    graph.add_node("hr_tools", nodes.hr_tools)
    graph.add_node("generate_response", nodes.generate_response)

    graph.add_edge(START, "classify_intent")
    graph.add_conditional_edges(
        "classify_intent",
        route_after_classification,
        {
            "policy_retrieval": "policy_retrieval",
            "onboarding_checklist": "onboarding_checklist",
            "hr_tools": "hr_tools",
            "generate_response": "generate_response",
        },
    )
    graph.add_edge("policy_retrieval", "generate_response")
    graph.add_edge("onboarding_checklist", "generate_response")
    graph.add_edge("hr_tools", "generate_response")
    graph.add_edge("generate_response", END)
    return graph.compile(checkpointer=checkpointer or MemorySaver())


class HRCopilotAgent:
    """Thin wrapper that scopes every conversation to one user + one browser session."""

    def __init__(
        self,
        llm,
        store: PolicyVectorStore,
        settings: Settings,
        web_fallback: WebFallbackAdapter | None = None,
    ):
        self.nodes = HRCopilotNodes(llm, store, settings, web_fallback=web_fallback)
        self.graph = build_graph(llm, store, settings, web_fallback=web_fallback, nodes=self.nodes)

    @staticmethod
    def _thread_id(user: dict, session_id: str) -> str:
        # The user ID is part of the key, so one employee can never read another's memory.
        return f"{user['user_id']}:{session_id}"

    def generate_onboarding_checklist(
        self,
        user: dict,
        query: str,
        *,
        include_web_fallback: bool | None = None,
    ) -> dict:
        """Run the shared onboarding pipeline directly (used by the dedicated Onboarding UI tab)."""
        started = time.perf_counter()
        user_ctx = {
            "user_id": user.get("user_id"),
            "username": user.get("username", ""),
            "role": user.get("role", "employee"),
            "employee_id": user.get("employee_id", ""),
            "full_name": user.get("full_name", ""),
        }
        result, trace, _, _ = self.nodes.run_onboarding_pipeline(
            user_ctx,
            query,
            history=[],
            include_web_fallback=include_web_fallback,
        )
        response_text = onboarding.format_onboarding_response(result)
        log_event(
            logger,
            "onboarding_checklist_generated",
            logging.INFO,
            user=user_ctx["user_id"],
            status=result.status,
            items=len(result.items),
            ms=int((time.perf_counter() - started) * 1000),
        )
        return {
            "response": response_text,
            "sources": result.sources,
            "intent": "onboarding_question",
            "pending_action": None,
            "trace": trace,
            "onboarding_checklist": result.model_dump(),
        }

    def chat(self, user: dict, session_id: str, query: str) -> dict:
        query = sanitize_user_text(query)
        config = {"configurable": {"thread_id": self._thread_id(user, session_id)}}
        payload = {
            "user": {k: user[k] for k in ("user_id", "username", "role", "employee_id", "full_name")},
            "query": query,
            "messages": [{"role": "user", "content": query}],
            # reset per-turn values (messages, leave_draft and pending_action persist)
            "intent": "", "extracted": {}, "confirmation": "", "standalone_query": "",
            "retrieved": [], "tool_result": None, "error": "", "response": "", "sources": [],
            "trace": [], "onboarding_checklist": None, "web_results": [], "web_fallback_status": "",
        }
        started = time.perf_counter()
        try:
            result = self.graph.invoke(payload, config)
        except Exception as exc:
            logger.exception("workflow_crashed error=%s", type(exc).__name__)
            return {
                "response": GENERIC_ERROR,
                "sources": [],
                "intent": "error",
                "pending_action": None,
                "trace": [],
                "onboarding_checklist": None,
            }
        log_event(
            logger, "chat_turn", logging.INFO,
            user=user["user_id"], intent=result.get("intent"), ms=int((time.perf_counter() - started) * 1000),
        )
        return {
            "response": result.get("response", GENERIC_ERROR),
            "sources": result.get("sources", []),
            "intent": result.get("intent", ""),
            "pending_action": result.get("pending_action"),
            "trace": result.get("trace", []),
            "onboarding_checklist": result.get("onboarding_checklist"),
        }
