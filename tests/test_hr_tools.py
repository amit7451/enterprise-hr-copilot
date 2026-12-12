from datetime import date, timedelta

import pytest

from database import repository
from tools import admin_tools, hr_tools
from tools.registry import build_tools
from tools.validation import ValidationError
from tests.conftest import future_workdays


def test_get_leave_balance(app_env, users):
    data = hr_tools.get_leave_balance(users["priya.sharma"], "EMP101")
    annual = next(b for b in data["balances"] if b["leave_type"] == "Annual")
    # 18 total - 4 used - 2 pending (seeded sample request) = 12 available
    assert (annual["total"], annual["used"], annual["pending"], annual["available"]) == (18, 4, 2, 12)


def test_pending_requests_reduce_available_balance(app_env, users):
    data = hr_tools.get_leave_balance(users["priya.sharma"], "EMP101")
    annual = next(b for b in data["balances"] if b["leave_type"] == "Annual")
    assert annual["pending"] == 2  # seeded pending request
    assert annual["available"] == annual["total"] - annual["used"] - annual["pending"]
    # a new request is validated against the reduced (available) balance, not the raw balance
    start, end = future_workdays()
    out = hr_tools.submit_leave_request(users["priya.sharma"], "EMP101", "Annual", start, end, "Trip")
    assert out["summary"]["available_before"] == 12 and out["summary"]["available_after"] == 10


def test_leave_request_needs_confirmation_and_saves_nothing(app_env, users):
    start, end = future_workdays()
    before = len(repository.list_leave_requests("EMP103"))
    out = hr_tools.submit_leave_request(users["ananya.iyer"], "EMP103", "annual leave", start, end, "Family trip")
    assert out["status"] == "needs_confirmation"
    assert out["summary"]["days"] == 2 and out["summary"]["leave_type"] == "Annual"
    assert len(repository.list_leave_requests("EMP103")) == before


def test_confirmed_request_is_saved_as_pending(app_env, users):
    start, end = future_workdays()
    out = hr_tools.submit_leave_request(users["ananya.iyer"], "EMP103", "Annual", start, end, "Family trip", confirmed=True)
    assert out["status"] == "submitted" and out["request_id"].startswith("LR-")
    saved = repository.list_leave_requests("EMP103")[0]
    assert saved["status"] == "Pending" and saved["days"] == 2
    # balance is only deducted on approval
    assert {b["leave_type"]: b for b in repository.get_leave_balances("EMP103")}["Annual"]["used_days"] == 0


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"leave_type": "Birthday"}, "Unknown leave type"),
        ({"start_date": "31/12/2030"}, "start date"),
        ({"reason": "x"}, "reason"),
    ],
)
def test_invalid_inputs_rejected(app_env, users, kwargs, message):
    start, end = future_workdays()
    args = dict(leave_type="Annual", start_date=start, end_date=end, reason="Family trip") | kwargs
    with pytest.raises(ValidationError, match=message):
        hr_tools.submit_leave_request(users["ananya.iyer"], "EMP103", **args)


def test_date_rules(app_env, users):
    user = users["ananya.iyer"]
    start, end = future_workdays()
    with pytest.raises(ValidationError, match="before the start"):
        hr_tools.submit_leave_request(user, "EMP103", "Annual", end, start, "Family trip")
    yesterday = (date.today() - timedelta(days=1)).isoformat()
    with pytest.raises(ValidationError, match="past"):
        hr_tools.submit_leave_request(user, "EMP103", "Annual", yesterday, yesterday, "Family trip")
    saturday = date.today() + timedelta(days=60)
    while saturday.weekday() != 5:
        saturday += timedelta(days=1)
    with pytest.raises(ValidationError, match="weekend"):
        hr_tools.submit_leave_request(user, "EMP103", "Annual", saturday.isoformat(), (saturday + timedelta(days=1)).isoformat(), "Rest")


def test_insufficient_balance_rejected(app_env, users):
    start, end = future_workdays()
    # Rahul has 0 casual days left
    with pytest.raises(ValidationError, match="Insufficient Casual"):
        hr_tools.submit_leave_request(users["rahul.verma"], "EMP102", "Casual", start, end, "Errand")


def test_overlapping_request_rejected(app_env, users):
    start, end = future_workdays()
    user = users["ananya.iyer"]
    hr_tools.submit_leave_request(user, "EMP103", "Annual", start, end, "Trip", confirmed=True)
    with pytest.raises(ValidationError, match="overlap"):
        hr_tools.submit_leave_request(user, "EMP103", "Sick", start, start, "Fever")


def test_create_ticket(app_env, users):
    out = hr_tools.create_hr_ticket(users["priya.sharma"], "EMP101", "benefits", "My insurance card has not arrived yet")
    assert out["ticket_id"].startswith("HR-") and out["status"] == "Open" and out["category"] == "Benefits"
    assert any(t["ref"] == out["ticket_id"] for t in hr_tools.list_my_tickets(users["priya.sharma"]))


def test_ticket_validation(app_env, users):
    with pytest.raises(ValidationError, match="category"):
        hr_tools.create_hr_ticket(users["priya.sharma"], "EMP101", "Nonsense", "A valid description here")
    with pytest.raises(ValidationError, match="description"):
        hr_tools.create_hr_ticket(users["priya.sharma"], "EMP101", "Other", "short")


def test_employee_only_sees_own_records(app_env, users):
    mine = hr_tools.list_my_leave_requests(users["priya.sharma"])
    assert mine and all(r["employee_id"] == "EMP101" for r in mine)
    assert all(t["employee_id"] == "EMP103" for t in hr_tools.list_my_tickets(users["ananya.iyer"]))


def test_langchain_tools_bind_employee_id_from_session(app_env, users):
    tools = build_tools(users["priya.sharma"])
    assert tools["get_leave_balance"].invoke({})["employee_id"] == "EMP101"
    # the model cannot supply an employee_id: the schema has no such field
    assert "employee_id" not in tools["submit_leave_request"].args
    start, end = future_workdays()
    out = tools["submit_leave_request"].invoke(
        {"leave_type": "Sick", "start_date": start, "end_date": end, "reason": "Fever"}
    )
    assert out["status"] == "needs_confirmation"
    with pytest.raises(ValidationError):
        tools["create_hr_ticket"].invoke({"category": "Other", "description": "tiny"})


def test_admin_decisions_and_ticket_status(app_env, users):
    admin = users["hr.admin"]
    pending = admin_tools.list_all_leave_requests(admin, "Pending")
    assert pending
    msg = admin_tools.decide_leave_request(admin, pending[0]["id"], "Approved")
    assert "approved" in msg
    with pytest.raises(ValidationError):
        admin_tools.decide_leave_request(admin, pending[0]["id"], "Rejected")  # already decided
    tickets = admin_tools.list_all_tickets(admin)
    assert "In Progress" in admin_tools.set_ticket_status(admin, tickets[0]["id"], "In Progress")
    with pytest.raises(ValidationError):
        admin_tools.set_ticket_status(admin, tickets[0]["id"], "Bogus")
    counts = admin_tools.dashboard_counts(admin)
    assert counts["employees"] == 4 and counts["tickets"] >= 1
