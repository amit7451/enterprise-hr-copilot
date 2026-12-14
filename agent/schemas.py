"""Structured-output schema for intent classification."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

from rag.onboarding import (  # noqa: F401 - re-exported as part of agent contracts
    ChecklistItem,
    OnboardingChecklistResult,
    RawChecklistItem,
    RawOnboardingChecklist,
)

INTENTS = (
    "policy_question",
    "onboarding_question",
    "leave_balance",
    "leave_application",
    "hr_ticket",
    "admin_hr_query",
    "general_hr_query",
)
TOOL_INTENTS = ("leave_balance", "leave_application", "hr_ticket", "admin_hr_query")


class IntentResult(BaseModel):
    intent: Literal[
        "policy_question",
        "onboarding_question",
        "leave_balance",
        "leave_application",
        "hr_ticket",
        "admin_hr_query",
        "general_hr_query",
    ] = Field(description="The single best intent for the user's latest message.")
    leave_type: Optional[str] = Field(default=None, description="Annual, Sick or Casual, if known.")
    start_date: Optional[str] = Field(default=None, description="Leave start date, YYYY-MM-DD.")
    end_date: Optional[str] = Field(default=None, description="Leave end date, YYYY-MM-DD.")
    reason: Optional[str] = Field(default=None, description="Reason for the leave as stated.")
    ticket_category: Optional[str] = Field(default=None, description="HR ticket category, if known.")
    ticket_description: Optional[str] = Field(default=None, description="The issue to raise, in brief.")
    admin_scope: Optional[Literal["leave_balances", "leave_requests", "tickets"]] = Field(
        default=None,
        description="For admin_hr_query: leave_balances, leave_requests, or tickets.",
    )
    target_employee: Optional[str] = Field(
        default=None,
        description="For admin_hr_query: specific employee name or ID if mentioned, else null.",
    )
