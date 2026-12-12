"""The three HR tools plus read helpers for the UI.

Security rules enforced here (not in the LLM layer):
  * every call re-verifies the authenticated user against SQLite;
  * employees can only touch their own records;
  * all inputs are validated;
  * only fixed, parameterised queries are executed - the LLM never writes SQL.
"""
from __future__ import annotations

from datetime import date

from authentication.permissions import require_self, require_self_or_admin, verify_actor
from database import repository
from tools.validation import (
    ValidationError,
    clean_text,
    count_working_days,
    normalize_leave_type,
    normalize_ticket_category,
    parse_iso_date,
)
from utils.logging_config import get_logger, log_event

logger = get_logger("tools")

MAX_LEAVE_SPAN_DAYS = 90


def get_leave_balance(actor: dict, employee_id: str) -> dict:
    """Tool 1 - leave balances for an employee (own record, or any record for HR Admin)."""
    require_self_or_admin(actor, employee_id)
    employee = repository.get_employee(employee_id)
    if employee is None:
        raise ValidationError("Employee not found.")

    balances = []
    for row in repository.get_leave_balances(employee_id):
        pending = repository.get_reserved_days(employee_id, row["leave_type"])
        balances.append(
            {
                "leave_type": row["leave_type"],
                "total": row["total_days"],
                "used": row["used_days"],
                "pending": pending,
                "available": row["total_days"] - row["used_days"] - pending,
            }
        )
    log_event(logger, "tool_get_leave_balance", employee=employee_id)
    return {"employee_id": employee_id, "employee_name": employee["full_name"], "balances": balances}


def submit_leave_request(
    actor: dict,
    employee_id: str,
    leave_type: str,
    start_date: str,
    end_date: str,
    reason: str,
    confirmed: bool = False,
) -> dict:
    """Tool 2 - validate a leave request; save it (as Pending) only when ``confirmed`` is True.

    Without confirmation this returns ``status="needs_confirmation"`` plus a
    summary and saves nothing.
    """
    require_self(actor, employee_id)  # nobody files leave on behalf of someone else

    leave_type = normalize_leave_type(leave_type)
    start = parse_iso_date(start_date, "start date")
    end = parse_iso_date(end_date, "end date")
    if end < start:
        raise ValidationError("The end date cannot be before the start date.")
    if start < date.today():
        raise ValidationError("Leave cannot start in the past. Please choose a future date.")
    if (end - start).days > MAX_LEAVE_SPAN_DAYS:
        raise ValidationError(f"A single request cannot span more than {MAX_LEAVE_SPAN_DAYS} days.")
    reason = clean_text(reason, "reason", 3, 500)

    days = count_working_days(start, end)
    if days == 0:
        raise ValidationError("The selected dates fall on a weekend - no working days to request.")

    balance = next(
        (b for b in repository.get_leave_balances(employee_id) if b["leave_type"] == leave_type), None
    )
    if balance is None:
        raise ValidationError(f"No {leave_type} leave balance is configured for you.")
    reserved = repository.get_reserved_days(employee_id, leave_type)
    available = balance["total_days"] - balance["used_days"] - reserved
    if days > available:
        raise ValidationError(
            f"Insufficient {leave_type} leave balance: you requested {days:g} working day(s) "
            f"but only {available:g} are available (after pending requests)."
        )

    overlap = repository.find_overlapping_requests(employee_id, start.isoformat(), end.isoformat())
    if overlap:
        raise ValidationError(
            f"These dates overlap with your existing {overlap[0]['status']} request {overlap[0]['ref']}."
        )

    summary = {
        "employee_id": employee_id,
        "leave_type": leave_type,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "days": days,
        "reason": reason,
        "available_before": available,
        "available_after": available - days,
    }
    if not confirmed:
        return {"status": "needs_confirmation", "summary": summary}

    request_id = repository.insert_leave_request(
        employee_id, leave_type, start.isoformat(), end.isoformat(), days, reason
    )
    ref = repository.leave_ref(request_id)
    log_event(logger, "tool_submit_leave_request", employee=employee_id, request=ref, days=days)
    return {"status": "submitted", "request_id": ref, "summary": summary | {"status": "Pending"}}


def create_hr_ticket(actor: dict, employee_id: str, category: str, description: str) -> dict:
    """Tool 3 - create an HR support ticket and return its ID."""
    require_self(actor, employee_id)
    category = normalize_ticket_category(category, strict=True)
    description = clean_text(description, "description", 10, 2000)
    ticket_id = repository.insert_ticket(employee_id, category, description)
    ref = repository.ticket_ref(ticket_id)
    log_event(logger, "tool_create_hr_ticket", employee=employee_id, ticket=ref, category=category)
    return {"ticket_id": ref, "category": category, "status": "Open"}


# ------------------------------------------------------ read helpers for the UI
def list_my_leave_requests(actor: dict) -> list[dict]:
    me = verify_actor(actor)
    return repository.list_leave_requests(employee_id=me["employee_id"])


def list_my_tickets(actor: dict) -> list[dict]:
    me = verify_actor(actor)
    return repository.list_tickets(employee_id=me["employee_id"])
