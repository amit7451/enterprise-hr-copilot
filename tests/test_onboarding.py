"""Mocked unit and integration tests for the Onboarding Checklist workflow and UI."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest

from agent.graph import HRCopilotAgent, route_after_classification
from agent.nodes import keyword_intent
from agent.schemas import IntentResult
from config import get_settings
from database.constants import ACCESS_ALL, ACCESS_HR_ONLY
from rag.ingestion import ingest_document
from rag.onboarding import (
    EMPTY_CHECKLIST_MESSAGE,
    EMPTY_QUERY_MESSAGE,
    INVALID_CITATIONS_MESSAGE,
    LLM_UNAVAILABLE_MESSAGE,
    MALFORMED_OUTPUT_MESSAGE,
    NO_EVIDENCE_MESSAGE,
    RETRIEVAL_UNAVAILABLE_MESSAGE,
    ChecklistGenerationOutput,
    RawChecklistItem,
    RawOnboardingChecklist,
    validate_checklist,
)
from rag.qa import PolicyAnswer
from rag.web_fallback import WebFallbackAdapter, WebSearchResult
from tests.conftest import FakeLLM, HashingEmbedder
from ui import services as services_module

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")

ONBOARDING_DOC_BYTES = (
    b"ACME TECH PVT LTD - NEW JOINER ONBOARDING HANDBOOK (Page 1)\n"
    b"New joiners must submit government ID proof and educational certificates to HR within 7 days of joining.\n"
    b"During the first week, new joiners must complete IT laptop setup, enable company VPN, and read the Code of Conduct.\n"
    b"Dependent details for group health insurance must be submitted within 30 days of joining.\n"
    b"Optional: New joiners may join the weekly welcome coffee session on Friday.\n"
)


class FakeWebProvider:
    def __init__(self, results=None, exc: Exception | None = None):
        self.results = results or []
        self.exc = exc
        self.queries: list[str] = []

    def search(self, query: str, max_results: int = 3):
        self.queries.append(query)
        if self.exc is not None:
            raise self.exc
        return self.results[:max_results]


_UNSET = object()


def _make_agent(
    store,
    *,
    intent_map: dict[str, IntentResult] | None = None,
    checklist_handler=_UNSET,
    policy_answer: PolicyAnswer | None = None,
    text: str = "Hello! Ask me about policies, onboarding, leave or tickets.",
    web_fallback: WebFallbackAdapter | None = None,
):
    intent_map = intent_map or {}

    def classify(messages):
        query = messages[-1][1]
        for key, res in intent_map.items():
            if key.lower() in query.lower():
                return res
        return IntentResult(intent="general_hr_query")

    handlers = {"IntentResult": classify}
    if checklist_handler is not _UNSET:
        handlers["RawOnboardingChecklist"] = checklist_handler
    if policy_answer is not None:
        handlers["PolicyAnswer"] = policy_answer

    llm = FakeLLM(handlers, text=text)
    settings = dataclasses.replace(get_settings(), min_relevance=0.05)
    return HRCopilotAgent(llm, store, settings, web_fallback=web_fallback), llm


# ------------------------------------------------------------------ 1. Normal query
def test_normal_onboarding_query_with_valid_evidence(store, users):
    ingest_document(store, "onboarding_handbook.txt", ONBOARDING_DOC_BYTES, ACCESS_ALL)

    raw_checklist = RawOnboardingChecklist(
        sufficient_evidence=True,
        summary="Here are your first-week onboarding steps from company HR policies.",
        items=[
            RawChecklistItem(
                title="Submit ID proof and educational certificates",
                description="Submit government ID proof and educational certificates to HR.",
                deadline="Within 7 days of joining",
                requirement_type="confirmed_policy",
                excerpt_indices=[1],
            ),
            RawChecklistItem(
                title="Join optional welcome coffee session",
                description="New joiners may join the weekly welcome coffee session on Friday.",
                deadline=None,
                requirement_type="suggested_step",
                excerpt_indices=[1],
            ),
        ],
    )
    agent, _ = _make_agent(
        store,
        intent_map={"first week": IntentResult(intent="onboarding_question")},
        checklist_handler=raw_checklist,
    )

    out = agent.chat(users["priya.sharma"], "ob-1", "What should I complete during my first week?")
    assert out["intent"] == "onboarding_question"
    assert out["trace"] == [
        "classify_intent",
        "onboarding_checklist",
        "retrieve_evidence",
        "generate_checklist",
        "validate_checklist",
        "generate_response",
    ]
    checklist = out["onboarding_checklist"]
    assert checklist["status"] == "success"
    assert len(checklist["items"]) == 2
    first, second = checklist["items"]
    assert first["requirement_type"] == "confirmed_policy"
    assert first["deadline"] == "Within 7 days of joining"
    assert first["status"] == "pending"
    assert first["source"] in {"onboarding_policy.txt", "onboarding_handbook.txt"}
    assert second["requirement_type"] == "suggested_step"
    assert second["deadline"] is None
    assert "**Sources:**" in out["response"]
    assert any(s["source"] in {"onboarding_policy.txt", "onboarding_handbook.txt"} for s in out["sources"])


# ------------------------------------------------------------------ 2. Partial evidence
def test_partial_evidence_returns_supported_items_and_missing_note(store, users):
    raw_checklist = RawOnboardingChecklist(
        sufficient_evidence=False,
        summary="Some new-joiner requirements were found.",
        items=[
            RawChecklistItem(
                title="Submit health insurance dependent details",
                description="New joiners must submit dependent details within 30 days of joining.",
                deadline="Within 30 days of joining",
                requirement_type="confirmed_policy",
                excerpt_indices=[1],
            )
        ],
        missing_info_note="Available documents do not cover laptop pickup, payroll forms, or ID verification.",
    )
    agent, _ = _make_agent(
        store,
        intent_map={"joining": IntentResult(intent="onboarding_question")},
        checklist_handler=raw_checklist,
    )

    out = agent.chat(users["priya.sharma"], "ob-2", "What must new joiners submit after joining?")
    checklist = out["onboarding_checklist"]
    assert checklist["status"] == "partial"
    assert checklist["sufficient_evidence"] is False
    assert len(checklist["items"]) == 1
    assert checklist["items"][0]["source"] in {"benefits_and_learning.txt", "onboarding_policy.txt"}
    assert "laptop pickup" in checklist["missing_info_note"]
    assert "Partial coverage" in out["response"]


# ------------------------------------------------------------------ 3. No relevant evidence
def test_no_relevant_evidence_does_not_fabricate_and_skips_llm(store, users):
    agent, llm = _make_agent(
        store,
        intent_map={"cryptocurrency": IntentResult(intent="onboarding_question")},
        checklist_handler=RawOnboardingChecklist(sufficient_evidence=True, items=[]),
    )

    out = agent.chat(users["priya.sharma"], "ob-3", "cryptocurrency mining rig overclocking")
    checklist = out["onboarding_checklist"]
    assert checklist["status"] == "no_evidence"
    assert checklist["items"] == []
    assert "RawOnboardingChecklist" not in llm.calls
    assert out["trace"] == [
        "classify_intent",
        "onboarding_checklist",
        "retrieve_evidence",
        "generate_response",
    ]
    assert NO_EVIDENCE_MESSAGE in out["response"]
    assert "HR ticket" in out["response"]


# ------------------------------------------------------------------ 4. Malformed LLM output
@pytest.mark.parametrize(
    "bad_payload",
    [
        lambda _m: None,
        "not valid json {",
        '{"items": "wrong-type"}',
        {"items": [{"description": "Missing required title"}]},
        {"sufficient_evidence": "not-a-bool", "items": 123},
    ],
)
def test_malformed_llm_output_returns_controlled_error(store, users, bad_payload):
    ingest_document(store, "onboarding_handbook.txt", ONBOARDING_DOC_BYTES, ACCESS_ALL)
    agent, _ = _make_agent(
        store,
        intent_map={"onboarding": IntentResult(intent="onboarding_question")},
        checklist_handler=bad_payload,
    )

    out = agent.chat(users["priya.sharma"], "ob-4", "How do I complete my onboarding?")
    checklist = out["onboarding_checklist"]
    assert checklist["status"] == "malformed_output"
    assert checklist["error_code"] == "malformed_llm_output"
    assert checklist["items"] == []
    assert out["response"] == MALFORMED_OUTPUT_MESSAGE


# ------------------------------------------------------------------ 5. Invalid citation indices
def test_invalid_citation_indices_are_rejected_or_filtered(store, users):
    ingest_document(store, "onboarding_handbook.txt", ONBOARDING_DOC_BYTES, ACCESS_ALL)

    # All invalid indices -> controlled error, nothing fabricated
    all_bad = RawOnboardingChecklist(
        sufficient_evidence=True,
        items=[
            RawChecklistItem(
                title="Invented step",
                description="Must bring passport in triplicate.",
                excerpt_indices=[0, 99],
            )
        ],
    )
    agent, _ = _make_agent(
        store,
        intent_map={"onboarding": IntentResult(intent="onboarding_question")},
        checklist_handler=all_bad,
    )
    out = agent.chat(users["priya.sharma"], "ob-5a", "How do I complete my onboarding?")
    assert out["onboarding_checklist"]["status"] == "malformed_output"
    assert out["onboarding_checklist"]["error_code"] == "invalid_citations"
    assert out["onboarding_checklist"]["items"] == []
    assert out["response"] == INVALID_CITATIONS_MESSAGE

    # Mixed valid and invalid -> keeps verified item only, marks partial with warning
    mixed = RawOnboardingChecklist(
        sufficient_evidence=True,
        items=[
            RawChecklistItem(
                title="Submit ID proof",
                description="Submit government ID proof within 7 days of joining.",
                deadline="Within 7 days of joining",
                excerpt_indices=[1, 99],
            ),
            RawChecklistItem(
                title="Unverified step",
                description="No valid excerpt.",
                excerpt_indices=[-1],
            ),
        ],
    )
    agent2, _ = _make_agent(
        store,
        intent_map={"onboarding": IntentResult(intent="onboarding_question")},
        checklist_handler=mixed,
    )
    out2 = agent2.chat(users["priya.sharma"], "ob-5b", "How do I complete my onboarding?")
    assert out2["onboarding_checklist"]["status"] == "partial"
    assert len(out2["onboarding_checklist"]["items"]) == 1
    assert out2["onboarding_checklist"]["items"][0]["title"] == "Submit ID proof"
    assert out2["onboarding_checklist"]["validation_warnings"]


# ------------------------------------------------------------------ 6. Empty checklist
def test_empty_checklist_with_sufficient_evidence_flag_returns_controlled_error(store, users):
    ingest_document(store, "onboarding_handbook.txt", ONBOARDING_DOC_BYTES, ACCESS_ALL)
    empty = RawOnboardingChecklist(sufficient_evidence=True, items=[])
    agent, _ = _make_agent(
        store,
        intent_map={"onboarding": IntentResult(intent="onboarding_question")},
        checklist_handler=empty,
    )

    out = agent.chat(users["priya.sharma"], "ob-6", "How do I complete my onboarding?")
    assert out["onboarding_checklist"]["status"] == "malformed_output"
    assert out["onboarding_checklist"]["error_code"] == "empty_checklist"
    assert out["onboarding_checklist"]["items"] == []
    assert out["response"] == EMPTY_CHECKLIST_MESSAGE


# ------------------------------------------------------------------ 7. Gemini failure
def test_gemini_failure_returns_safe_error_without_leaking_secrets(store, users):
    ingest_document(store, "onboarding_handbook.txt", ONBOARDING_DOC_BYTES, ACCESS_ALL)

    def boom(_messages):
        raise RuntimeError("503 Unavailable for api_key=SECRET-GEMINI-KEY-12345")

    agent, _ = _make_agent(
        store,
        intent_map={"onboarding": IntentResult(intent="onboarding_question")},
        checklist_handler=boom,
    )

    out = agent.chat(users["priya.sharma"], "ob-7", "How do I complete my onboarding?")
    assert out["onboarding_checklist"]["status"] == "error"
    assert out["onboarding_checklist"]["error_code"] == "llm_failed"
    assert out["response"] == LLM_UNAVAILABLE_MESSAGE
    assert "SECRET-GEMINI-KEY-12345" not in out["response"]
    assert "Traceback" not in out["response"]
    assert out["trace"] == [
        "classify_intent",
        "onboarding_checklist",
        "retrieve_evidence",
        "generate_checklist",
        "generate_response",
    ]


# ------------------------------------------------------------------ 8. Vector retrieval failure
def test_vector_retrieval_failure_returns_safe_error(store, users, monkeypatch):
    def fail_search(*_args, **_kwargs):
        raise TimeoutError("ChromaDB timeout at internal://secret-host")

    monkeypatch.setattr(store, "search", fail_search)
    agent, llm = _make_agent(
        store,
        intent_map={"documents": IntentResult(intent="onboarding_question")},
        checklist_handler=RawOnboardingChecklist(sufficient_evidence=True, items=[]),
    )

    out = agent.chat(users["priya.sharma"], "ob-8", "What documents do I need to submit?")
    assert out["onboarding_checklist"]["status"] == "error"
    assert out["onboarding_checklist"]["error_code"] == "retrieval_failed"
    assert out["response"] == RETRIEVAL_UNAVAILABLE_MESSAGE
    assert "secret-host" not in out["response"]
    assert "RawOnboardingChecklist" not in llm.calls
    assert out["trace"] == [
        "classify_intent",
        "onboarding_checklist",
        "retrieve_evidence",
        "generate_response",
    ]


# ------------------------------------------------------------------ 9. Optional web fallback success
def test_optional_web_fallback_success_stays_separated_from_company_policy(store, users):
    provider = FakeWebProvider(
        results=[
            WebSearchResult(
                title="Standard Employee Onboarding First Week Guide",
                snippet="General best practice: verify tax forms and complete workplace orientation.",
                url="https://example.org/hr/onboarding-guide",
                source_name="Example HR Guide",
            )
        ]
    )
    adapter = WebFallbackAdapter(provider=provider, enabled=True)
    agent, _ = _make_agent(
        store,
        intent_map={"cryptocurrency": IntentResult(intent="onboarding_question")},
        web_fallback=adapter,
    )

    out = agent.chat(users["priya.sharma"], "ob-9", "cryptocurrency mining rig overclocking")
    checklist = out["onboarding_checklist"]
    assert checklist["status"] == "web_fallback_only"
    assert checklist["items"] == []  # never represented as company policy
    assert checklist["sources"] == []
    assert checklist["web_fallback_status"] == "used"
    assert len(checklist["web_items"]) == 1
    web_item = checklist["web_items"][0]
    assert web_item["origin"] == "web_fallback"
    assert web_item["requirement_type"] == "suggested_step"
    assert web_item["source_url"] == "https://example.org/hr/onboarding-guide"
    assert "Not Official Company Policy" in out["response"]
    assert "https://example.org/hr/onboarding-guide" in out["response"]
    assert out["trace"] == [
        "classify_intent",
        "onboarding_checklist",
        "retrieve_evidence",
        "web_fallback",
        "generate_response",
    ]


# ------------------------------------------------------------------ 10. Optional web fallback unavailable
def test_optional_web_fallback_unavailable_does_not_fabricate(store, users):
    # Case A: No provider configured
    adapter_none = WebFallbackAdapter(provider=None, enabled=True)
    agent_none, _ = _make_agent(
        store,
        intent_map={"cryptocurrency": IntentResult(intent="onboarding_question")},
        web_fallback=adapter_none,
    )
    out_none = agent_none.chat(users["priya.sharma"], "ob-10a", "cryptocurrency mining rig overclocking")
    assert out_none["onboarding_checklist"]["status"] == "no_evidence"
    assert out_none["onboarding_checklist"]["web_fallback_status"] == "unavailable"
    assert out_none["onboarding_checklist"]["web_items"] == []
    assert "unavailable" in out_none["onboarding_checklist"]["web_fallback_message"].lower()

    # Case B: Provider raises an error
    adapter_err = WebFallbackAdapter(provider=FakeWebProvider(exc=ConnectionError("offline")), enabled=True)
    agent_err, _ = _make_agent(
        store,
        intent_map={"cryptocurrency": IntentResult(intent="onboarding_question")},
        web_fallback=adapter_err,
    )
    out_err = agent_err.chat(users["priya.sharma"], "ob-10b", "cryptocurrency mining rig overclocking")
    assert out_err["onboarding_checklist"]["status"] == "no_evidence"
    assert out_err["onboarding_checklist"]["web_fallback_status"] == "error"
    assert out_err["onboarding_checklist"]["web_items"] == []


# ------------------------------------------------------------------ 11. Employee role isolation
def test_employee_role_isolation_on_hr_only_onboarding_docs(store, users):
    hr_only_onboarding = (
        b"HR INTERNAL SOP: HR team must complete third-party criminal background screening "
        b"for executive hires."
    )
    ingest_document(store, "hr_only_onboarding_sop.txt", hr_only_onboarding, ACCESS_HR_ONLY)

    raw_checklist = RawOnboardingChecklist(
        sufficient_evidence=True,
        summary="Internal HR onboarding checklist.",
        items=[
            RawChecklistItem(
                title="Run background screening",
                description="HR must complete third-party criminal background screening.",
                deadline=None,
                excerpt_indices=[1],
            )
        ],
    )
    agent, _ = _make_agent(
        store,
        intent_map={"background screening": IntentResult(intent="onboarding_question")},
        checklist_handler=raw_checklist,
    )

    emp_out = agent.chat(users["priya.sharma"], "ob-11", "third-party criminal background screening sop")
    assert emp_out["onboarding_checklist"]["status"] == "no_evidence"
    assert "hr_only_onboarding_sop.txt" not in {s["source"] for s in emp_out["sources"]}

    admin_out = agent.chat(users["hr.admin"], "ob-11-admin", "third-party criminal background screening sop")
    assert admin_out["onboarding_checklist"]["status"] == "success"
    assert "hr_only_onboarding_sop.txt" in {s["source"] for s in admin_out["sources"]}


# ------------------------------------------------------------------ 12. Boundary cases
def test_boundary_cases_empty_query_and_missing_metadata(store, users):
    agent, llm = _make_agent(store)
    blank = agent.generate_onboarding_checklist(users["priya.sharma"], "   \n\t  ")
    assert blank["onboarding_checklist"]["status"] == "error"
    assert blank["onboarding_checklist"]["error_code"] == "empty_query"
    assert blank["response"] == EMPTY_QUERY_MESSAGE
    assert llm.calls == []

    # Missing/odd chunk metadata & hallucinated deadline without timeframe in excerpt
    chunks_missing_meta = [
        {"text": "New joiners must submit signed confidentiality acknowledgement."}  # no source/page, no deadline cue
    ]
    gen = ChecklistGenerationOutput(
        raw=RawOnboardingChecklist(
            sufficient_evidence=True,
            items=[
                RawChecklistItem(
                    title="Sign confidentiality acknowledgement",
                    description="Submit signed confidentiality acknowledgement.",
                    deadline="Within 24 hours",  # unsupported by chunk text!
                    excerpt_indices=[1],
                )
            ],
        )
    )
    validated = validate_checklist("What documents do I need to submit?", gen, chunks_missing_meta)
    assert validated.status == "success"
    assert validated.items[0].source == "Unknown HR document"
    assert validated.items[0].page == 0
    assert validated.items[0].deadline is None
    assert any("Removed unsupported deadline" in w for w in validated.validation_warnings)


# ------------------------------------------------------------------ 13. Graph, routing & keyword fallback integration
def test_graph_routing_and_regression_across_all_intents(store, users):
    assert route_after_classification({"intent": "onboarding_question"}) == "onboarding_checklist"
    assert keyword_intent("What should I complete during my first week?").intent == "onboarding_question"
    assert keyword_intent("What documents do I need to submit?").intent == "onboarding_question"
    assert keyword_intent("How do I complete my onboarding?").intent == "onboarding_question"
    assert keyword_intent("What are the initial HR formalities?").intent == "onboarding_question"
    assert keyword_intent("What steps are pending in my onboarding?").intent == "onboarding_question"

    ingest_document(store, "onboarding_handbook.txt", ONBOARDING_DOC_BYTES, ACCESS_ALL)
    raw_checklist = RawOnboardingChecklist(
        sufficient_evidence=True,
        summary="Checklist ready.",
        items=[
            RawChecklistItem(
                title="Complete IT laptop setup and VPN",
                description="During the first week, complete IT laptop setup and enable company VPN.",
                deadline="During the first week",
                excerpt_indices=[1],
            )
        ],
    )
    policy_ans = PolicyAnswer(found=True, answer="You can carry forward up to 5 Annual leave days.", used_excerpts=[1, 2, 3, 4])
    agent, _ = _make_agent(
        store,
        intent_map={
            "onboarding": IntentResult(intent="onboarding_question"),
            "carry forward": IntentResult(intent="policy_question"),
            "balance": IntentResult(intent="leave_balance"),
        },
        checklist_handler=raw_checklist,
        policy_answer=policy_ans,
        text="Hello! How can I help you today?",
    )

    # 1. Onboarding works
    ob = agent.chat(users["priya.sharma"], "mix-1", "How do I complete my onboarding?")
    assert ob["intent"] == "onboarding_question"
    assert ob["onboarding_checklist"]["status"] == "success"
    assert ob["trace"][-1] == "generate_response"

    # 2. Policy Q&A still works
    pol = agent.chat(users["priya.sharma"], "mix-2", "How many days can I carry forward?")
    assert pol["intent"] == "policy_question" and "carry forward up to 5" in pol["response"]
    assert pol["trace"] == ["classify_intent", "policy_retrieval", "generate_response"]

    # 3. General greeting still works
    hi = agent.chat(users["priya.sharma"], "mix-3", "hi there")
    assert hi["intent"] == "general_hr_query" and hi["response"].startswith("Hello!")
    assert hi["trace"] == ["classify_intent", "generate_response"]

    # 4. Existing HR tools still work
    bal = agent.chat(users["priya.sharma"], "mix-4", "what is my balance")
    assert bal["intent"] == "leave_balance" and "Leave type" in bal["response"]
    assert bal["trace"] == ["classify_intent", "hr_tools", "generate_response"]


# ------------------------------------------------------------------ 14. Streamlit UI integration (AppTest)
def test_employee_portal_onboarding_tab_and_chat_ui(app_env, users, monkeypatch):
    def classify(messages):
        q = messages[-1][1].lower()
        if "first week" in q or "onboarding" in q:
            return IntentResult(intent="onboarding_question")
        return IntentResult(intent="general_hr_query")

    raw_checklist = RawOnboardingChecklist(
        sufficient_evidence=True,
        summary="New-joiner steps verified from company HR documents.",
        items=[
            RawChecklistItem(
                title="Submit government ID proof",
                description="Submit government ID proof and certificates to HR.",
                deadline="Within 7 days of joining",
                requirement_type="confirmed_policy",
                excerpt_indices=[1],
            ),
            RawChecklistItem(
                title="Enable company VPN",
                description="Enable the company VPN during your first week.",
                deadline=None,
                requirement_type="confirmed_policy",
                excerpt_indices=[1],
            ),
        ],
    )
    settings = dataclasses.replace(get_settings(), auto_ingest_samples=True, min_relevance=0.05)
    llm = FakeLLM({"IntentResult": classify, "RawOnboardingChecklist": raw_checklist})
    built = services_module.build_services(settings, embedder=HashingEmbedder(), llm=llm)
    ingest_document(built.store, "onboarding_handbook.txt", ONBOARDING_DOC_BYTES, ACCESS_ALL)
    monkeypatch.setattr(services_module, "get_services", lambda: built)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["user"] = users["priya.sharma"]
    at.session_state["session_id"] = "ui-ob-1"
    at.run()
    assert not at.exception

    # Switch to dedicated Onboarding Checklist tab
    at.sidebar.radio[0].set_value("Onboarding Checklist").run()
    assert not at.exception
    assert any("Choose a suggested onboarding question" in m.value for m in at.info)

    # Generate checklist from the dedicated tab
    at.button(key="generate_onboarding_btn").click().run()
    assert not at.exception
    md_text = " ".join(m.value for m in at.markdown)
    caption_text = " ".join(c.value for c in at.caption)
    assert "Submit government ID proof and certificates to HR." in md_text
    assert "onboarding_policy.txt" in caption_text or "onboarding_handbook.txt" in caption_text
    assert "Within 7 days of joining" in caption_text
    assert "0 of 2 completed" in caption_text

    # Toggle first checklist item completion checkbox
    uid = users["priya.sharma"]["user_id"]
    at.checkbox(key=f"ob_chk_{uid}_step-1").check().run()
    assert not at.exception
    caption_text_after = " ".join(c.value for c in at.caption)
    assert "1 of 2 completed" in caption_text_after

    # Verify conversational workflow in Assistant tab also runs onboarding_checklist
    at.sidebar.radio[0].set_value("Assistant").run()
    at.chat_input[0].set_value("What should I complete during my first week?").run()
    assert not at.exception
    chat_md = " ".join(m.value for m in at.markdown)
    assert "Submit government ID proof" in chat_md
    assert "onboarding_policy.txt" in chat_md or "onboarding_handbook.txt" in chat_md


def test_onboarding_ui_partial_no_evidence_error_and_web_fallback(app_env, users, monkeypatch):
    # Test partial evidence + unavailable web fallback in UI
    partial_checklist = RawOnboardingChecklist(
        sufficient_evidence=False,
        summary="Only partial onboarding guidance was found.",
        items=[
            RawChecklistItem(
                title="Submit dependent details",
                description="New joiners must submit dependent details within 30 days of joining.",
                deadline="Within 30 days of joining",
                excerpt_indices=[1],
            )
        ],
        missing_info_note="IT setup and payroll documents are not covered in available HR documents.",
    )
    settings = dataclasses.replace(get_settings(), auto_ingest_samples=True, min_relevance=0.05)
    llm = FakeLLM({"RawOnboardingChecklist": partial_checklist})
    built = services_module.build_services(settings, embedder=HashingEmbedder(), llm=llm)
    monkeypatch.setattr(services_module, "get_services", lambda: built)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["user"] = users["priya.sharma"]
    at.session_state["session_id"] = "ui-ob-2"
    at.run()
    at.sidebar.radio[0].set_value("Onboarding Checklist").run()

    uid = users["priya.sharma"]["user_id"]
    at.text_input(key=f"onboarding_query_{uid}").set_value("What must new joiners submit within 30 days of joining?")
    at.checkbox(key=f"onboarding_web_{uid}").check()
    at.button(key="generate_onboarding_btn").click().run()
    assert not at.exception
    assert any("IT setup and payroll documents" in w.value for w in at.warning)
    assert any("unavailable" in c.value.lower() for c in at.caption)

    # Test no-evidence empty state in UI
    at.text_input(key=f"onboarding_query_{uid}").set_value("cryptocurrency mining rig overclocking")
    at.checkbox(key=f"onboarding_web_{uid}").uncheck()
    at.button(key="generate_onboarding_btn").click().run()
    assert not at.exception
    assert any("not found" in i.value.lower() for i in at.info)

    # Test controlled LLM failure state in UI
    llm.handlers["RawOnboardingChecklist"] = lambda _m: (_ for _ in ()).throw(RuntimeError("Gemini 503 key=SECRET"))
    at.text_input(key=f"onboarding_query_{uid}").set_value("What must new joiners submit within 30 days of joining?")
    at.button(key="generate_onboarding_btn").click().run()
    assert not at.exception
    assert any(LLM_UNAVAILABLE_MESSAGE in e.value for e in at.error)
    assert not any("SECRET" in e.value for e in at.error)


def test_onboarding_ui_web_fallback_success_and_user_isolation(app_env, users, monkeypatch):
    provider = FakeWebProvider(
        results=[
            WebSearchResult(
                title="General First-Week Orientation Guide",
                snippet="Review general workplace onboarding tips online.",
                url="https://example.org/onboarding-tips",
                source_name="Example HR",
            )
        ]
    )
    settings = dataclasses.replace(
        get_settings(), auto_ingest_samples=True, min_relevance=0.05, onboarding_web_fallback=True
    )
    llm = FakeLLM({})
    built = services_module.build_services(settings, embedder=HashingEmbedder(), llm=llm)
    built.agent.nodes.web_fallback = WebFallbackAdapter(provider=provider, enabled=True)
    monkeypatch.setattr(services_module, "get_services", lambda: built)

    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.session_state["user"] = users["priya.sharma"]
    at.session_state["session_id"] = "ui-ob-web"
    at.run()
    at.sidebar.radio[0].set_value("Onboarding Checklist").run()

    uid_priya = users["priya.sharma"]["user_id"]
    at.text_input(key=f"onboarding_query_{uid_priya}").set_value("cryptocurrency mining rig overclocking")
    at.button(key="generate_onboarding_btn").click().run()
    assert not at.exception
    md_text = " ".join(m.value for m in at.markdown)
    assert "General First-Week Orientation Guide" in md_text
    assert "https://example.org/onboarding-tips" in md_text
    assert "NOT official company HR policy" in md_text

    # Switching to another user in session state does not leak Priya's generated checklist
    at.session_state["user"] = users["rahul.verma"]
    at.run()
    assert not at.exception
    assert any("Choose a suggested onboarding question" in i.value for i in at.info)


def test_bundled_onboarding_policy_and_missing_sample_sync(app_env, store, users):
    # Bundled onboarding_policy.txt retrieves for all standard onboarding prompt variants
    for query in (
        "What should I complete during my first week?",
        "What documents do I need to submit?",
        "How do I complete my onboarding?",
        "What are the initial HR formalities?",
        "What steps are pending in my onboarding?",
    ):
        hits = store.search(query, role="employee", k=4, min_relevance=0.05)
        assert any(h["source"] == "onboarding_policy.txt" for h in hits), query

    # Existing stores missing onboarding_policy.txt automatically ingest it on startup
    store.delete_document("onboarding_policy.txt")
    assert "onboarding_policy.txt" not in {d["source"] for d in store.list_documents()}
    settings = dataclasses.replace(get_settings(), auto_ingest_samples=True)
    built = services_module.build_services(settings, embedder=HashingEmbedder(), llm=FakeLLM({}))
    assert "onboarding_policy.txt" in {d["source"] for d in built.store.list_documents()}



