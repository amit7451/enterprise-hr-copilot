# Onboarding Checklist Feature — Architecture & Integration Guide

This document explains the **Onboarding Checklist** feature implemented on top of the existing **Enterprise HR Copilot** repository (`https://github.com/amit7451/enterprise-hr-copilot`, extending baseline commit `2f786a0`).

It is designed for new joiners and employees who ask onboarding-related questions such as:
- *"What should I complete during my first week?"*
- *"What documents do I need to submit?"*
- *"How do I complete my onboarding?"*
- *"What are the initial HR formalities?"*
- *"What steps are pending in my onboarding?"*

---

## 1. How It Was Built on Top of the Existing Codebase

Rather than creating a separate agent, duplicating RAG logic, or replacing existing nodes, the feature extends the existing **LangGraph + ChromaDB + Gemini + Streamlit** architecture in place:

| Existing Component | Reused As-Is | Minimal Extension Added |
|---|---|---|
| **LangGraph workflow** (`agent/graph.py`, `agent/nodes.py`) | `classify_intent`, `policy_retrieval`, `hr_tools`, `generate_response`, `MemorySaver` per-user thread isolation (`user_id:session_id`) | Added `"onboarding_question"` routing branch to a dedicated `onboarding_checklist` node and per-turn `trace` tracking across all nodes |
| **State & Intent Schema** (`agent/state.py`, `agent/schemas.py`) | All existing `HRState` fields (`user`, `query`, `messages`, `response`, `sources`, `retrieved`, `pending_action`, etc.) and existing `INTENTS` | Added `"onboarding_question"` to `INTENTS`/`IntentResult` and minimal optional fields (`trace`, `onboarding_checklist`, `web_results`, `web_fallback_status`) |
| **Gemini LLM & Structured Output** (`agent/llm.py`) | `build_llm()` and `.with_structured_output(...)` | Added `RawOnboardingChecklist` / `RawChecklistItem` Pydantic output schema |
| **ChromaDB RAG & Security** (`rag/vector_store.py`, `rag/qa.py`, `utils/security.py`) | `PolicyVectorStore.search()` with `access_level` role filtering (`all` vs `hr_only`), `condense_question`, `format_sources`, `sanitize_user_text`, `detect_prompt_injection`, `escape_for_prompt` | Added `rag/onboarding.py` pipeline (`retrieve_evidence`, `generate_checklist`, `validate_checklist`, `apply_web_fallback`, `format_onboarding_response`) |
| **Web Search Fallback** (none existed originally) | — | Added optional, dependency-free `WebFallbackAdapter` in `rag/web_fallback.py` (disabled by default; graceful unavailable state when no provider is wired) |
| **Employee Streamlit UI** (`ui/employee.py`, `ui/chat.py`, `ui/styles.py`) | Existing **Assistant** (`ui/chat.py`) and **My Leave & Tickets** views unchanged | Added a dedicated **Onboarding Checklist** tab in `ui/employee.py` backed by the same pipeline via `HRCopilotAgent.generate_onboarding_checklist()` |

No new vector database (such as Pinecone) or third-party web search dependency (such as Tavily) was introduced. A bundled sample document `data/sample_docs/onboarding_policy.txt` (with `"onboarding_policy.txt": "all"` in `data/sample_docs/manifest.json`) was added so onboarding questions work immediately out of the box alongside the existing 5 sample documents, and `ui/services.py` automatically indexes any newly added bundled sample document into an existing local ChromaDB store via `ingest_missing_sample_documents()`.

---

## 2. LangGraph Workflow Integration

```mermaid
flowchart TD
    Start([START]) --> Classify[classify_intent]
    Classify -->|policy_question| Policy[policy_retrieval]
    Classify -->|onboarding_question| Onboarding[onboarding_checklist]
    Classify -->|leave_balance / leave_application / hr_ticket / admin_hr_query| Tools[hr_tools]
    Classify -->|general_hr_query / blocked / empty| Resp[generate_response]

    subgraph OnboardingNode["onboarding_checklist node (shared pipeline)"]
        Ret[retrieve_evidence] --> Gen[generate_checklist]
        Gen --> Val[validate_checklist]
        Ret -.->|empty or partial + enabled| Web[web_fallback]
        Val -.->|partial + enabled| Web
    end

    Policy --> Resp
    Onboarding --> Resp
    Tools --> Resp
    Resp --> End([END])
```

### Routing & Fallback Classification
- **LLM Intent Classifier** (`HRCopilotNodes._classify_with_llm` in `agent/nodes.py`): Updated system prompt distinguishes `onboarding_question` (first-week tasks, initial HR formalities, documents to submit on joining, completing onboarding, pending steps) from general `policy_question`.
- **Degraded-Mode Classifier** (`keyword_intent` in `agent/nodes.py`): When the LLM classifier fails, deterministic regex rules classify onboarding queries to `"onboarding_question"` after admin/leave/ticket checks and before the `policy_question` fallback.
- **Conditional Edge** (`route_after_classification` in `agent/graph.py`):
  - Preset response (empty/blocked input) → `generate_response`
  - `"policy_question"` → `policy_retrieval`
  - `"onboarding_question"` → `onboarding_checklist`
  - `TOOL_INTENTS` → `hr_tools`
  - Otherwise → `generate_response`

---

## 3. File-by-File Implementation Summary

### New Files
- **`rag/onboarding.py`**:
  - Pydantic schemas: `RawChecklistItem`, `RawOnboardingChecklist`, `ChecklistItem`, `OnboardingChecklistResult`.
  - Pipeline functions: `retrieve_evidence`, `generate_checklist`, `validate_checklist`, `apply_web_fallback`, `format_onboarding_response`, `run_onboarding_pipeline`.
  - Enforces strict grounding: verifies 1-based `excerpt_indices` against retrieved chunks, drops unverified items, clears unsupported deadlines when cited chunks contain no timeframe cue, normalizes missing chunk metadata (`source`, `page`), and safely catches malformed outputs and API/retrieval failures.
- **`rag/web_fallback.py`**:
  - Protocol `WebFallbackProvider` and adapter `WebFallbackAdapter` returning `WebFallbackResult(status="used" | "unavailable" | "error", results, message)`.
  - Validates `http`/`https` URLs, strips prompt-injection results, never fabricates search output when disabled or unconfigured.
- **`data/sample_docs/onboarding_policy.txt`**:
  - Sample New Joiner Onboarding Policy covering required documents (ID/address proof, education/relieving certificates, bank details, signed acknowledgements within 7 calendar days), Day 1 and Week 1 HR/IT formalities (ID badge, laptop/MFA/VPN within 2 working days, policy review & manager sync within 5 working days), benefits/home-office allowance onboarding deadlines, and optional orientation activities.
- **`tests/test_onboarding.py`**:
  - 21 mocked unit, workflow, and Streamlit `AppTest` integration tests covering all required scenarios, sample onboarding document retrieval, missing-sample sync, and boundary cases without live API calls.

### Modified Files
- **`data/sample_docs/manifest.json`**: Registered `"onboarding_policy.txt": "all"` for all employees.
- **`rag/ingestion.py` & `ui/services.py`**: Added `ingest_missing_sample_documents()` so existing local ChromaDB indexes automatically ingest newly bundled sample policies (like `onboarding_policy.txt`) when `AUTO_INGEST_SAMPLES=true`.
- **`agent/state.py`**: Added `trace`, `onboarding_checklist`, `web_results`, and `web_fallback_status` to `HRState` while keeping all existing fields unchanged.
- **`agent/schemas.py`**: Added `"onboarding_question"` to `INTENTS` and `IntentResult.intent`, and re-exported onboarding Pydantic models.
- **`agent/nodes.py`**: Added `onboarding_checklist`, `run_onboarding_pipeline`, `_onboarding_answer`, `_trace_with`, and onboarding keyword/prompt rules; preserved existing `policy_retrieval`, `hr_tools`, and `_general_answer` logic.
- **`agent/graph.py`**: Registered `onboarding_checklist` node and conditional edge in `build_graph`; added `HRCopilotAgent.generate_onboarding_checklist()` for the dedicated UI tab; updated `HRCopilotAgent.chat()` to reset per-turn fields and return `trace` and `onboarding_checklist`.
- **`config.py` & `.env.example`**: Added optional `ONBOARDING_WEB_FALLBACK` (`Settings.onboarding_web_fallback: bool = False`).
- **`ui/employee.py` & `ui/styles.py`**: Added `"Onboarding Checklist"` to `PAGES`, implemented `_onboarding_page()` with Apple-minimal cards/badges, quick question buttons, custom question input, interactive completion checkboxes, and isolated per-user session state (`onboarding_result_<user_id>`, `onboarding_done_<user_id>`).

---

## 4. State & Payload Contracts

### `HRCopilotAgent.chat()` Return Payload
All pre-existing keys are preserved (`response`, `sources`, `intent`, `pending_action`), alongside two backward-compatible additions:
```json
{
  "response": "...",
  "sources": [{"source": "onboarding_handbook.txt", "page": 0}],
  "intent": "onboarding_question",
  "pending_action": null,
  "trace": [
    "classify_intent",
    "onboarding_checklist",
    "retrieve_evidence",
    "generate_checklist",
    "validate_checklist",
    "generate_response"
  ],
  "onboarding_checklist": {
    "query": "What should I complete during my first week?",
    "status": "success",
    "sufficient_evidence": true,
    "summary": "...",
    "items": [
      {
        "id": "step-1",
        "title": "Submit government ID proof",
        "description": "Submit government ID proof to HR.",
        "deadline": "Within 7 days of joining",
        "status": "pending",
        "requirement_type": "confirmed_policy",
        "source": "onboarding_handbook.txt",
        "page": 0,
        "origin": "company_policy",
        "source_url": null,
        "citations": [{"source": "onboarding_handbook.txt", "page": 0}]
      }
    ],
    "web_items": [],
    "sources": [{"source": "onboarding_handbook.txt", "page": 0}],
    "web_sources": [],
    "missing_info_note": null,
    "web_fallback_status": "not_needed",
    "web_fallback_message": null,
    "error_code": null,
    "error_message": null,
    "validation_warnings": []
  }
}
```

---

## 5. Scenario Handling & Observed Traces

Every entry in `trace` is appended only when that stage actually executes:

| Scenario | `onboarding_checklist.status` | Actual Execution `trace` | Behavior |
|---|---|---|---|
| **Valid policy evidence** | `"success"` | `classify_intent → onboarding_checklist → retrieve_evidence → generate_checklist → validate_checklist → generate_response` | Grounded checklist items with `confirmed_policy` / `suggested_step`, deadlines only when stated, exact citations |
| **Weak / partial evidence** | `"partial"` | `classify_intent → onboarding_checklist → retrieve_evidence → generate_checklist → validate_checklist → generate_response` | Returns only supported items + explicit `missing_info_note`; does not fill gaps with assumptions |
| **No relevant evidence** | `"no_evidence"` | `classify_intent → onboarding_checklist → retrieve_evidence → generate_response` | Skips LLM checklist generation; explains onboarding requirements were not found and offers HR ticket support |
| **Optional web fallback used** | `"web_fallback_only"` or `"partial"` | `classify_intent → onboarding_checklist → retrieve_evidence → [generate_checklist → validate_checklist →] web_fallback → generate_response` | Keeps web guidance separated in `web_items`/`web_sources` with URLs; never labeled company policy |
| **Malformed LLM output / empty checklist / bad citations** | `"malformed_output"` | `classify_intent → onboarding_checklist → retrieve_evidence → generate_checklist → validate_checklist → generate_response` | Rejects ungrounded/invalid items (`invalid_citations`, `empty_checklist`, `malformed_llm_output`) and returns controlled safe message |
| **Vector DB / embedding failure** | `"error"` (`retrieval_failed`) | `classify_intent → onboarding_checklist → retrieve_evidence → generate_response` | Skips LLM call; shows friendly retrieval error without leaking stack trace or hosts |
| **Gemini API failure** | `"error"` (`llm_failed`) | `classify_intent → onboarding_checklist → retrieve_evidence → generate_checklist → generate_response` | Shows friendly LLM unavailable message without leaking API keys or tracebacks |

---

## 6. Employee Portal UI Design

Both the conversational **Assistant** tab and the dedicated **Onboarding Checklist** tab invoke `HRCopilotNodes.run_onboarding_pipeline()` (via `graph.invoke` or `HRCopilotAgent.generate_onboarding_checklist()`):
- **Quick Prompts & Custom Query**: 5 onboarding starter buttons plus a custom question input and optional web-fallback toggle.
- **Interactive Tracking**: Each policy checklist card includes a checkbox to toggle `Pending` ↔ `Completed` (stored per `user_id` in `st.session_state`), a `Confirmed policy` / `Suggested` badge, source/page citation, and conditional deadline display.
- **Role & Session Isolation**:
  - Vector retrieval filters documents by `user["role"]`, keeping `hr_only` documents hidden from employees.
  - UI session keys (`onboarding_result_<user_id>`, `onboarding_done_<user_id>`) prevent cross-user state leakage, and `sign_out()` clears `st.session_state`.

---

## 7. Verification & Commands

All verification tests use mocked doubles (`FakeLLM`, `HashingEmbedder`, temporary SQLite/ChromaDB, and `FakeWebProvider`) with zero live API calls:

```powershell
# Run full automated test suite (existing + new onboarding tests)
.venv\Scripts\python.exe -m pytest -v

# Start the Streamlit application (requires GOOGLE_API_KEY in .env)
.venv\Scripts\streamlit.exe run app.py
```

Latest verified test run: **118 passed** (97 existing tests + 21 new onboarding unit, graph integration, and Streamlit `AppTest` UI tests).

---

## 8. Design Trade-offs & Known Limitations

1. **Session-Only Checkbox Persistence**: Checklist completion toggles are stored in Streamlit `st.session_state` per `user_id` rather than adding new SQLite checklist tables, keeping the existing database schema untouched; completion ticks reset on sign-out or session restart.
2. **Optional External Web Provider**: Because the project does not include Tavily or an external search SDK, enabling the web-fallback checkbox without wiring a custom `WebFallbackProvider` reports a graceful unavailable message rather than synthesizing web links.
3. **Mocked Offline Test Suite**: Automated tests validate workflow routing, schema validation, citation filtering, role isolation, error paths, and UI rendering with `FakeLLM` and `HashingEmbedder`; live Gemini output quality should be checked interactively with a configured `GOOGLE_API_KEY`.
