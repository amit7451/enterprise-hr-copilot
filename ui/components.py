"""Small shared UI helpers."""
from __future__ import annotations

import streamlit as st


def flash(message: str, kind: str = "success") -> None:
    """Queue a message that is shown once after the next rerun."""
    st.session_state.setdefault("_flash", []).append((kind, message))


def show_flash() -> None:
    for kind, message in st.session_state.pop("_flash", []):
        getattr(st, kind)(message)


def sign_out() -> None:
    st.session_state.clear()  # also drops the chat history and pending actions
    st.rerun()


def reset_conversation() -> None:
    """Start a fresh conversation thread (new LangGraph thread id)."""
    import uuid

    st.session_state["chat_messages"] = []
    st.session_state["pending_action"] = None
    st.session_state["session_id"] = uuid.uuid4().hex


def pretty_status_rows(rows: list[dict], columns: dict[str, str]) -> list[dict]:
    """Pick and rename columns for display tables."""
    return [{label: row.get(key, "") for key, label in columns.items()} for row in rows]
