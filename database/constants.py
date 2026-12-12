"""Shared constants (roles, leave types, statuses)."""

ROLE_EMPLOYEE = "employee"
ROLE_HR_ADMIN = "hr_admin"

LEAVE_TYPES = ("Annual", "Sick", "Casual")
LEAVE_STATUSES = ("Pending", "Approved", "Rejected")

TICKET_CATEGORIES = (
    "Benefits",
    "Policy Clarification",
    "Workplace Concern",
    "Leave Issue",
    "Document Request",
    "Other",
)
TICKET_STATUSES = ("Open", "In Progress", "Resolved", "Closed")

ACCESS_ALL = "all"          # every employee may retrieve this document
ACCESS_HR_ONLY = "hr_only"  # only HR Admin may retrieve this document
ACCESS_LEVELS = (ACCESS_ALL, ACCESS_HR_ONLY)
