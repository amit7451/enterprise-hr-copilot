"""Role-based access control helpers.

``actor`` dictionaries come from the Streamlit session, but they are never
trusted blindly: ``verify_actor`` re-reads the user from SQLite so a forged or
stale dictionary cannot grant extra rights.
"""
from __future__ import annotations

from database import repository
from database.constants import ROLE_HR_ADMIN


class PermissionDenied(Exception):
    """Raised when the authenticated user may not perform an action."""


def verify_actor(actor: dict | None) -> dict:
    if not actor or "user_id" not in actor:
        raise PermissionDenied("You must be logged in to do that.")
    record = repository.get_user_by_id(actor["user_id"])
    if record is None:
        raise PermissionDenied("Your account could not be verified.")
    return repository.public_user(record)


def require_admin(actor: dict | None) -> dict:
    verified = verify_actor(actor)
    if verified["role"] != ROLE_HR_ADMIN:
        raise PermissionDenied("This action requires HR Admin access.")
    return verified


def require_self(actor: dict | None, employee_id: str) -> dict:
    """The user may only act on their own employee record."""
    verified = verify_actor(actor)
    if verified["employee_id"] != employee_id:
        raise PermissionDenied("You can only access your own HR records.")
    return verified


def require_self_or_admin(actor: dict | None, employee_id: str) -> dict:
    verified = verify_actor(actor)
    if verified["role"] != ROLE_HR_ADMIN and verified["employee_id"] != employee_id:
        raise PermissionDenied("You can only view your own HR records.")
    return verified
