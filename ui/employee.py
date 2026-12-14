"""Employee interface: chat, onboarding checklist, leave balance, request and ticket status."""
from __future__ import annotations

import streamlit as st

from tools import hr_tools
from ui.chat import render_chat
from ui.components import pretty_status_rows, reset_conversation, sign_out
from ui.services import Services
from ui.styles import render_balance_cards, render_logo, render_profile_card, status_badge

PAGES = ("Assistant", "Onboarding Checklist", "My Leave & Tickets")

ONBOARDING_EXAMPLES = (
    "What should I complete during my first week?",
    "What documents do I need to submit?",
    "How do I complete my onboarding?",
    "What are the initial HR formalities?",
    "What steps are pending in my onboarding?",
)


def _sidebar(user: dict) -> str:
    with st.sidebar:
        render_logo(width=116, centered=False)
        render_profile_card(user["full_name"], "Employee", user["employee_id"])

        page = st.radio("Navigate", PAGES, label_visibility="collapsed")

        st.markdown("**Leave balance**")
        data = hr_tools.get_leave_balance(user, user["employee_id"])
        render_balance_cards(data["balances"])
        st.caption("Available = total − used − pending.")

        st.divider()
        if st.button("New conversation"):
            reset_conversation()
            st.rerun()
        if st.button("Sign out"):
            sign_out()
    return page


def _onboarding_page(services: Services, user: dict) -> None:
    st.markdown(
        '<div class="apple-section-head">'
        '<div class="apple-section-title">Onboarding checklist</div>'
        '<div class="apple-section-desc">Structured new-joiner steps grounded in approved company HR policy documents.</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if services.agent is None:
        st.error(services.agent_error or "The AI assistant is not available.")
        st.info("Set `GOOGLE_API_KEY` in your `.env` file (or Streamlit secrets) and restart the app.")
        return

    uid = user["user_id"]
    result_key = f"onboarding_result_{uid}"
    done_key = f"onboarding_done_{uid}"
    query_input_key = f"onboarding_query_{uid}"
    web_toggle_key = f"onboarding_web_{uid}"

    st.caption("Quick onboarding questions")
    selected_prompt = None
    cols = st.columns(2)
    for idx, example in enumerate(ONBOARDING_EXAMPLES):
        if cols[idx % 2].button(example, key=f"onboarding_q_{idx}", use_container_width=True):
            selected_prompt = example

    if query_input_key not in st.session_state:
        st.session_state[query_input_key] = ONBOARDING_EXAMPLES[0]

    with st.container(border=True):
        query_text = st.text_input(
            "Ask an onboarding question",
            key=query_input_key,
            placeholder="e.g. What documents do I need to submit during my first week?",
        )
        include_web = st.checkbox(
            "Include optional external web fallback (general guidance only, if configured)",
            value=services.settings.onboarding_web_fallback,
            key=web_toggle_key,
        )
        submitted = st.button("Generate checklist", key="generate_onboarding_btn", type="primary")

    prompt_to_run = selected_prompt or (query_text if submitted else None)
    if prompt_to_run is not None:
        if not prompt_to_run.strip():
            st.warning("Please enter an onboarding question before generating a checklist.")
        else:
            with st.spinner("Checking HR policy documents..."):
                payload = services.agent.generate_onboarding_checklist(
                    user,
                    prompt_to_run,
                    include_web_fallback=include_web,
                )
            st.session_state[result_key] = payload
            st.session_state[done_key] = {}

    payload = st.session_state.get(result_key)
    if not payload:
        st.info("Choose a suggested onboarding question above or click **Generate checklist** to view your steps.")
        return

    checklist = payload.get("onboarding_checklist") or {}
    status = checklist.get("status", "error")

    if status in ("error", "malformed_output"):
        st.error(checklist.get("error_message") or "Could not generate the onboarding checklist right now.")
        return

    if status == "no_evidence":
        st.info(
            checklist.get("missing_info_note")
            or "Onboarding requirements were not found in the available HR policy documents."
        )
        if checklist.get("web_fallback_status") in ("unavailable", "error") and checklist.get("web_fallback_message"):
            st.caption(checklist["web_fallback_message"])
        st.caption("Need help? Open the **Assistant** tab to raise an HR ticket.")
        return

    if status == "partial":
        st.warning(
            checklist.get("missing_info_note")
            or "Available HR documents do not cover every onboarding requirement."
        )
    elif status == "web_fallback_only":
        st.info(
            checklist.get("missing_info_note")
            or "No matching onboarding requirements were found in company HR policy documents."
        )

    if checklist.get("summary"):
        st.write(checklist["summary"])

    items = checklist.get("items") or []
    if items:
        done_map: dict[str, bool] = st.session_state.setdefault(done_key, {})
        completed_count = sum(
            1
            for item in items
            if st.session_state.get(
                f"ob_chk_{uid}_{item['id']}",
                done_map.get(item["id"], item.get("status") == "completed"),
            )
        )
        st.caption(f"Confirmed company policy steps · {completed_count} of {len(items)} completed")

        for item in items:
            item_id = item["id"]
            is_done = done_map.get(item_id, item.get("status") == "completed")
            with st.container(border=True):
                left, right = st.columns([4, 2])
                checked = left.checkbox(
                    item["title"],
                    value=is_done,
                    key=f"ob_chk_{uid}_{item_id}",
                )
                done_map[item_id] = checked
                left.write(item["description"])
                page_txt = f" · Page {item['page']}" if item.get("page") else ""
                meta_parts = [f"Source: {item['source']}{page_txt}"]
                if item.get("deadline"):
                    meta_parts.append(f"Deadline: {item['deadline']}")
                left.caption(" | ".join(meta_parts))

                req_label = "Confirmed policy" if item.get("requirement_type") == "confirmed_policy" else "Suggested"
                right.markdown(
                    f"{status_badge('Completed' if checked else 'Pending')} {status_badge(req_label)}",
                    unsafe_allow_html=True,
                )

    web_items = checklist.get("web_items") or []
    if web_items:
        st.markdown(
            '<div class="apple-section-head" style="margin-top:1.5rem;">'
            '<div class="apple-section-title">General external guidance (Web fallback)</div>'
            '<div class="apple-section-desc">Secondary reference from external web search — NOT official company HR policy.</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        for w_item in web_items:
            with st.container(border=True):
                left, right = st.columns([4, 2])
                left.markdown(f"**{w_item['title']}**")
                left.write(w_item["description"])
                if w_item.get("source_url"):
                    left.markdown(f"Reference: [{w_item['source']}]({w_item['source_url']})")
                right.markdown(status_badge("Web fallback"), unsafe_allow_html=True)
    elif checklist.get("web_fallback_status") in ("unavailable", "error") and checklist.get("web_fallback_message"):
        st.caption(checklist["web_fallback_message"])


def _requests_page(user: dict) -> None:
    st.markdown(
        '<div class="apple-section-head">'
        '<div class="apple-section-title">My leave requests</div>'
        '<div class="apple-section-desc">Track submitted leave and approval status.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    leaves = hr_tools.list_my_leave_requests(user)
    if leaves:
        st.dataframe(
            pretty_status_rows(
                leaves,
                {"ref": "Request", "leave_type": "Type", "start_date": "From", "end_date": "To",
                 "days": "Days", "status": "Status", "reason": "Reason", "created_at": "Submitted (UTC)"},
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("You have no leave requests yet. Ask the assistant to apply for leave.")

    st.markdown(
        '<div class="apple-section-head" style="margin-top:1.75rem;">'
        '<div class="apple-section-title">My HR tickets</div>'
        '<div class="apple-section-desc">Updates on requests raised with the HR team.</div>'
        "</div>",
        unsafe_allow_html=True,
    )
    tickets = hr_tools.list_my_tickets(user)
    if tickets:
        st.dataframe(
            pretty_status_rows(
                tickets,
                {"ref": "Ticket", "category": "Category", "status": "Status",
                 "description": "Description", "created_at": "Created (UTC)", "updated_at": "Updated (UTC)"},
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.info("You have no HR tickets yet. Ask the assistant to raise one.")


def render_employee(services: Services) -> None:
    user = st.session_state["user"]
    page = _sidebar(user)
    st.markdown('<div class="apple-eyebrow">Employee Portal</div>', unsafe_allow_html=True)
    st.title("HR Copilot")
    if page == "Assistant":
        render_chat(services, user)
    elif page == "Onboarding Checklist":
        _onboarding_page(services, user)
    else:
        _requests_page(user)
