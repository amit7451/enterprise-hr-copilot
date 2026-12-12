"""Employee interface: chat, leave balance, request and ticket status."""
from __future__ import annotations

import streamlit as st

from tools import hr_tools
from ui.chat import render_chat
from ui.components import pretty_status_rows, reset_conversation, sign_out
from ui.services import Services
from ui.styles import render_balance_cards, render_logo, render_profile_card

PAGES = ("Assistant", "My Leave & Tickets")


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
    else:
        _requests_page(user)
