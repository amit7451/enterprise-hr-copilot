"""LangChain ``StructuredTool`` wrappers used by the LangGraph tool node.

The authenticated user (``actor``) and their employee ID are bound here, on the
server side. The model only ever supplies business fields such as dates or a
description - it cannot pick another employee ID or any permission.
"""
from __future__ import annotations

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from tools.hr_tools import create_hr_ticket, get_leave_balance, submit_leave_request


class NoArgs(BaseModel):
    """get_leave_balance needs no model-supplied arguments."""


class LeaveRequestArgs(BaseModel):
    leave_type: str = Field(description="Annual, Sick or Casual")
    start_date: str = Field(description="First day of leave, YYYY-MM-DD")
    end_date: str = Field(description="Last day of leave, YYYY-MM-DD")
    reason: str = Field(description="Short reason for the leave")
    confirmed: bool = Field(default=False, description="True only after the employee confirmed")


class TicketArgs(BaseModel):
    category: str = Field(description="HR ticket category")
    description: str = Field(description="What the issue is")


def build_tools(actor: dict) -> dict[str, StructuredTool]:
    employee_id = actor["employee_id"]  # bound from the authenticated session

    def _balance() -> dict:
        return get_leave_balance(actor, employee_id)

    def _submit(leave_type: str, start_date: str, end_date: str, reason: str, confirmed: bool = False) -> dict:
        return submit_leave_request(actor, employee_id, leave_type, start_date, end_date, reason, confirmed)

    def _ticket(category: str, description: str) -> dict:
        return create_hr_ticket(actor, employee_id, category, description)

    return {
        "get_leave_balance": StructuredTool.from_function(
            func=_balance, name="get_leave_balance", args_schema=NoArgs,
            description="Get the logged-in employee's leave balances.",
        ),
        "submit_leave_request": StructuredTool.from_function(
            func=_submit, name="submit_leave_request", args_schema=LeaveRequestArgs,
            description="Validate a leave request; saves it as Pending only when confirmed=True.",
        ),
        "create_hr_ticket": StructuredTool.from_function(
            func=_ticket, name="create_hr_ticket", args_schema=TicketArgs,
            description="Create an HR support ticket for the logged-in employee.",
        ),
    }
