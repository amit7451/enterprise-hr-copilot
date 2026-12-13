"""HR Admin operations. Every function requires a verified HR Admin."""
from __future__ import annotations

from authentication.permissions import require_admin
from database import repository
from database.constants import LEAVE_STATUSES, TICKET_STATUSES
from tools.validation import ValidationError
from utils.logging_config import get_logger, log_event

logger = get_logger("admin")


def dashboard_counts(actor: dict) -> dict:
    require_admin(actor)
    return {
        "employees": repository.count_employees(),
        "pending_leaves": repository.count_pending_leaves(),
        "tickets": repository.count_tickets(),
    }


def list_all_leave_balances(
    actor: dict, employee_query: str | None = None, only_with_balance: bool = False
) -> list[dict]:
    """Return leave balances across employees (HR Admin only)."""
    require_admin(actor)
    rows = repository.list_all_leave_balances()
    if employee_query:
        needle = employee_query.strip().lower()
        rows = [
            r for r in rows
            if needle in r["full_name"].lower() or needle in r["employee_id"].lower()
        ]
    if only_with_balance:
        rows = [r for r in rows if r["available_days"] > 0]
    return rows


def list_all_leave_requests(actor: dict, status: str | None = None) -> list[dict]:
    require_admin(actor)
    if status is not None and status not in LEAVE_STATUSES:
        raise ValidationError("Invalid status filter.")
    return repository.list_leave_requests(status=status)


def decide_leave_request(actor: dict, request_id: int, decision: str) -> str:
    """Approve or reject a pending leave request. Returns a message for the UI."""
    admin = require_admin(actor)
    if decision not in ("Approved", "Rejected"):
        raise ValidationError("Decision must be Approved or Rejected.")
    ok, message = repository.decide_leave_request(int(request_id), decision, admin["username"])
    log_event(logger, "leave_decision", request=request_id, decision=decision, ok=ok, admin=admin["user_id"])
    if not ok:
        raise ValidationError(message)
    return message


def list_all_tickets(actor: dict, status: str | None = None) -> list[dict]:
    require_admin(actor)
    if status is not None and status not in TICKET_STATUSES:
        raise ValidationError("Invalid status filter.")
    return repository.list_tickets(status=status)


def set_ticket_status(actor: dict, ticket_id: int, status: str) -> str:
    admin = require_admin(actor)
    if status not in TICKET_STATUSES:
        raise ValidationError(f"Status must be one of: {', '.join(TICKET_STATUSES)}.")
    if not repository.update_ticket_status(int(ticket_id), status):
        raise ValidationError("Ticket not found.")
    log_event(logger, "ticket_status_updated", ticket=ticket_id, status=status, admin=admin["user_id"])
    return f"Ticket {repository.ticket_ref(int(ticket_id))} set to {status}."
