"""Input validation shared by all HR tools."""
from __future__ import annotations

import re
from datetime import date, timedelta

from database.constants import LEAVE_TYPES, TICKET_CATEGORIES
from utils.text import strip_control_chars


class ValidationError(ValueError):
    """User-facing validation problem (the message is safe to show to the user)."""


_LEAVE_SYNONYMS = {
    "annual": "Annual", "earned": "Annual", "privilege": "Annual", "vacation": "Annual",
    "holiday": "Annual", "pl": "Annual", "al": "Annual",
    "sick": "Sick", "medical": "Sick", "sl": "Sick",
    "casual": "Casual", "cl": "Casual",
}


def normalize_leave_type(value: str | None) -> str:
    key = re.sub(r"\s+leave$", "", (value or "").strip().lower())
    if key in _LEAVE_SYNONYMS:
        return _LEAVE_SYNONYMS[key]
    raise ValidationError(f"Unknown leave type. Please choose one of: {', '.join(LEAVE_TYPES)}.")


def normalize_ticket_category(value: str | None, strict: bool = True) -> str:
    key = (value or "").strip().lower()
    for category in TICKET_CATEGORIES:
        if category.lower() == key:
            return category
    if strict:
        raise ValidationError(f"Unknown ticket category. Choose one of: {', '.join(TICKET_CATEGORIES)}.")
    return "Other"


def parse_iso_date(value: str | None, field: str) -> date:
    try:
        return date.fromisoformat((value or "").strip())
    except ValueError:
        raise ValidationError(f"The {field} must be a valid date in YYYY-MM-DD format.") from None


def count_working_days(start: date, end: date) -> int:
    """Inclusive count of Monday-Friday days between two dates."""
    days, current = 0, start
    while current <= end:
        if current.weekday() < 5:
            days += 1
        current += timedelta(days=1)
    return days


def clean_text(value: str | None, field: str, min_len: int, max_len: int) -> str:
    text = re.sub(r"[ \t]+", " ", strip_control_chars(value or "")).strip()
    if len(text) < min_len:
        raise ValidationError(f"The {field} must be at least {min_len} characters long.")
    if len(text) > max_len:
        raise ValidationError(f"The {field} must be at most {max_len} characters long.")
    return text
