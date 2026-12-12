"""Login page."""
from __future__ import annotations

import time
import uuid

import streamlit as st

from authentication.auth import authenticate
from config import get_settings
from database.seed import DEMO_CREDENTIALS
from ui.styles import render_logo

MAX_ATTEMPTS = 5
LOCKOUT_SECONDS = 30


def render_login() -> None:
    _, center, _ = st.columns([1, 1.35, 1])
    with center:
        render_logo(width=132, centered=False)
        st.markdown('<div class="apple-eyebrow">Workspace</div>', unsafe_allow_html=True)
        st.title("Enterprise HR Copilot")
        st.markdown(
            '<p class="apple-hero-sub">Policy answers, leave balances, and HR requests in one calm workspace.</p>',
            unsafe_allow_html=True,
        )

        locked_until = st.session_state.get("locked_until", 0.0)
        locked = time.time() < locked_until

        with st.form("login_form"):
            username = st.text_input("Username", placeholder="e.g. priya.sharma")
            password = st.text_input("Password", type="password", placeholder="Enter your password")
            submitted = st.form_submit_button("Sign in", type="primary", disabled=locked, use_container_width=True)

        if locked:
            st.warning(f"Too many failed attempts. Try again in {int(locked_until - time.time()) + 1} seconds.")
        elif submitted:
            user = authenticate(username, password)
            if user:
                st.session_state.clear()
                st.session_state["user"] = user
                st.session_state["session_id"] = uuid.uuid4().hex
                st.rerun()
            failures = st.session_state.get("failed_logins", 0) + 1
            st.session_state["failed_logins"] = failures
            if failures >= MAX_ATTEMPTS:
                st.session_state["locked_until"] = time.time() + LOCKOUT_SECONDS
                st.session_state["failed_logins"] = 0
            st.error("Invalid username or password.")

        if get_settings().show_demo_credentials:
            with st.expander("Demo accounts"):
                st.table(
                    [{"Role": c["role"], "Username": c["username"], "Password": c["password"], "Person": c["name"]}
                     for c in DEMO_CREDENTIALS]
                )
                st.caption("Sample data only. Change or remove these accounts before any production use.")
