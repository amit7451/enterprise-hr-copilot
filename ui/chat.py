"""Chat interface shared by the employee and HR Admin views."""
from __future__ import annotations

import streamlit as st

from database.constants import ROLE_HR_ADMIN
from ui.services import Services

EXAMPLES = (
    "How many annual leave days can I carry forward?",
    "What is my leave balance?",
    "I'd like to apply for casual leave next Friday because of a family event",
    "Raise a ticket: my health insurance card has not arrived",
)

ADMIN_EXAMPLES = (
    "Which employees have leave balance left?",
    "Show pending leave requests",
    "Show open HR tickets",
    "How long does HR have to investigate a grievance?",
)


def render_chat(services: Services, user: dict) -> None:
    st.markdown(
        '<div class="apple-section-head">'
        '<div class="apple-section-title">Assistant</div>'
        '<div class="apple-section-desc">Ask about company policies, check balances, apply for leave, or open a ticket.</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    if services.agent is None:
        st.error(services.agent_error or "The AI assistant is not available.")
        st.info("Set `GOOGLE_API_KEY` in your `.env` file (or Streamlit secrets) and restart the app.")
        return

    messages: list[dict] = st.session_state.setdefault("chat_messages", [])
    if not messages:
        st.caption("Suggested prompts")
        suggestions = ADMIN_EXAMPLES if user.get("role") == ROLE_HR_ADMIN else EXAMPLES
        cols = st.columns(2)
        for idx, example in enumerate(suggestions):
            if cols[idx % 2].button(example, key=f"example_{idx}", use_container_width=True):
                st.session_state["queued_prompt"] = example
                st.rerun()

    for message in messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Leave requests are only saved after an explicit confirmation from the employee.
    if st.session_state.get("pending_action"):
        with st.container(border=True):
            st.markdown("**Confirm leave request**")
            st.caption("Nothing has been saved yet. Confirm to submit this request for HR review.")
            confirm_col, cancel_col, _ = st.columns([1.2, 1.1, 3.7])
            if confirm_col.button("Submit request", key="confirm_leave", type="primary", use_container_width=True):
                st.session_state["queued_prompt"] = "yes"
                st.rerun()
            if cancel_col.button("Cancel", key="cancel_leave", use_container_width=True):
                st.session_state["queued_prompt"] = "no"
                st.rerun()

    typed = st.chat_input("Ask about HR policies, your leave, or raise a ticket...")
    prompt = typed or st.session_state.pop("queued_prompt", None)
    if not prompt:
        return

    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            result = services.agent.chat(user, st.session_state["session_id"], prompt)
        st.markdown(result["response"])

    messages.append({"role": "user", "content": prompt})
    messages.append({"role": "assistant", "content": result["response"]})
    st.session_state["pending_action"] = result.get("pending_action")
    st.rerun()
