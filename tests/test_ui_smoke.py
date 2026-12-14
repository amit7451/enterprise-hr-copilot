"""End-to-end UI checks using Streamlit's AppTest harness (real app.py, real SQLite,
real ChromaDB; only the embedder and LLM are test doubles)."""
import dataclasses
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from agent.schemas import IntentResult
from config import get_settings
from database import repository
from tests.conftest import FakeLLM, HashingEmbedder, future_workdays
from ui import services as services_module

APP_PATH = str(Path(__file__).resolve().parent.parent / "app.py")


@pytest.fixture()
def run_app(app_env, monkeypatch):
    start, end = future_workdays()

    def classify(messages):
        query = messages[-1][1]
        if "balance" in query:
            return IntentResult(intent="leave_balance")
        if "apply" in query:
            return IntentResult(intent="leave_application", leave_type="Annual", start_date=start, end_date=end, reason="Trip")
        return IntentResult(intent="general_hr_query")

    settings = dataclasses.replace(get_settings(), auto_ingest_samples=True)
    built = services_module.build_services(settings, embedder=HashingEmbedder(), llm=FakeLLM({"IntentResult": classify}))
    monkeypatch.setattr(services_module, "get_services", lambda: built)

    def _run(user=None):
        at = AppTest.from_file(APP_PATH, default_timeout=30)
        if user:
            at.session_state["user"] = user
            at.session_state["session_id"] = "test-session"
        return at.run()

    return _run


def test_login_flow(run_app):
    at = run_app()
    assert "Enterprise HR Copilot" in at.title[0].value
    at.text_input[0].set_value("priya.sharma")
    at.text_input[1].set_value("wrong-password")
    at.button[0].click().run()
    assert any("Invalid username or password" in e.value for e in at.error)

    at.text_input[0].set_value("priya.sharma")
    at.text_input[1].set_value("Employee@123")
    at.button[0].click().run()
    assert at.session_state["user"]["role"] == "employee"
    assert not at.exception


def test_employee_chat_shows_balance_and_stays_in_employee_view(run_app, users):
    at = run_app(users["priya.sharma"])
    assert not at.exception
    at.chat_input[0].set_value("what is my balance").run()
    assert not at.exception
    text = " ".join(m.value for m in at.markdown)
    assert "Leave type" in text and "Annual" in text
    assert "Policy Documents" not in " ".join(r.label for r in at.sidebar.radio) + str([r.options for r in at.sidebar.radio])


def test_leave_confirmation_buttons_save_request(run_app, users):
    at = run_app(users["ananya.iyer"])
    before = len(repository.list_leave_requests("EMP103"))
    at.chat_input[0].set_value("please apply for leave").run()
    assert at.session_state["pending_action"]
    assert len(repository.list_leave_requests("EMP103")) == before
    at.button(key="confirm_leave").click().run()
    assert not at.exception
    saved = repository.list_leave_requests("EMP103")
    assert len(saved) == before + 1 and saved[0]["status"] == "Pending"
    assert not at.session_state["pending_action"]


def test_employee_requests_page_lists_only_own_records(run_app, users):
    at = run_app(users["priya.sharma"])
    at.sidebar.radio[0].set_value("My Leave & Tickets").run()
    assert not at.exception
    assert len(at.dataframe) >= 1
    assert all(row["Request"].startswith("LR-") for row in at.dataframe[0].value.to_dict("records"))


def test_admin_dashboard_and_approval(run_app, users):
    at = run_app(users["hr.admin"])
    assert not at.exception
    labels = [m.label for m in at.metric]
    assert labels == ["Total employees", "Pending leave requests", "Total HR tickets", "Uploaded HR documents"]
    assert at.metric[0].value == "4" and at.metric[3].value == "6"

    at.sidebar.radio[0].set_value("Leave Requests").run()
    pending = repository.list_leave_requests(status="Pending")[0]
    at.button(key=f"Approved_{pending['id']}").click().run()
    assert not at.exception
    assert repository.get_leave_request(pending["id"])["status"] == "Approved"


def test_admin_updates_ticket_status(run_app, users):
    at = run_app(users["hr.admin"])
    at.sidebar.radio[0].set_value("HR Tickets").run()
    ticket = repository.list_tickets()[0]
    at.selectbox(key=f"status_{ticket['id']}").set_value("Resolved").run()
    at.button(key=f"update_{ticket['id']}").click().run()
    assert not at.exception
    assert repository.list_tickets()[0]["status"] == "Resolved"
