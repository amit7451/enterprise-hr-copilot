"""Database initialisation and clearly-labelled DEMO seed data.

Run ``python -m database.seed`` to (re)initialise the database manually. The
Streamlit app also calls ``init_database()`` automatically on start-up.
"""
from __future__ import annotations

from datetime import date, timedelta

from authentication.auth import hash_password
from database.constants import ROLE_EMPLOYEE, ROLE_HR_ADMIN
from database.db import get_connection, init_schema
from utils.logging_config import get_logger, log_event

logger = get_logger("seed")

# DEMO DATA ONLY - fictional people, fictional company, shared demo passwords.
DEMO_ADMIN_PASSWORD = "Admin@123"
DEMO_EMPLOYEE_PASSWORD = "Employee@123"

DEMO_CREDENTIALS = [
    {"role": "HR Admin", "username": "hr.admin", "password": DEMO_ADMIN_PASSWORD, "name": "Neha Kapoor"},
    {"role": "Employee", "username": "priya.sharma", "password": DEMO_EMPLOYEE_PASSWORD, "name": "Priya Sharma"},
    {"role": "Employee", "username": "rahul.verma", "password": DEMO_EMPLOYEE_PASSWORD, "name": "Rahul Verma (low balances)"},
    {"role": "Employee", "username": "ananya.iyer", "password": DEMO_EMPLOYEE_PASSWORD, "name": "Ananya Iyer"},
]

# (employee_id, name, email, department, designation, join_date)
_EMPLOYEES = [
    ("EMP001", "Neha Kapoor", "neha.kapoor@acme-sample.example", "Human Resources", "HR Manager", "2019-04-01"),
    ("EMP101", "Priya Sharma", "priya.sharma@acme-sample.example", "Engineering", "Software Engineer", "2022-07-18"),
    ("EMP102", "Rahul Verma", "rahul.verma@acme-sample.example", "Analytics", "Data Analyst", "2021-02-08"),
    ("EMP103", "Ananya Iyer", "ananya.iyer@acme-sample.example", "Marketing", "Marketing Executive", "2023-11-06"),
]

# employee_id -> {leave_type: (total_days, used_days)}
_BALANCES = {
    "EMP001": {"Annual": (18, 6), "Sick": (12, 0), "Casual": (6, 1)},
    "EMP101": {"Annual": (18, 4), "Sick": (12, 1), "Casual": (6, 2)},
    "EMP102": {"Annual": (18, 15), "Sick": (12, 6), "Casual": (6, 6)},
    "EMP103": {"Annual": (18, 0), "Sick": (12, 0), "Casual": (6, 1)},
}

_USERS = [
    ("hr.admin", DEMO_ADMIN_PASSWORD, ROLE_HR_ADMIN, "EMP001"),
    ("priya.sharma", DEMO_EMPLOYEE_PASSWORD, ROLE_EMPLOYEE, "EMP101"),
    ("rahul.verma", DEMO_EMPLOYEE_PASSWORD, ROLE_EMPLOYEE, "EMP102"),
    ("ananya.iyer", DEMO_EMPLOYEE_PASSWORD, ROLE_EMPLOYEE, "EMP103"),
]


def _next_weekday(from_date: date, offset_days: int) -> date:
    d = from_date + timedelta(days=offset_days)
    while d.weekday() >= 5:
        d += timedelta(days=1)
    return d


def init_database() -> None:
    """Create tables and seed demo data on first run (safe to call repeatedly)."""
    init_schema()
    with get_connection() as conn:
        if conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0] > 0:
            return

        conn.executemany("INSERT INTO employees VALUES (?, ?, ?, ?, ?, ?)", _EMPLOYEES)
        for emp_id, balances in _BALANCES.items():
            for leave_type, (total, used) in balances.items():
                conn.execute(
                    "INSERT INTO leave_balances (employee_id, leave_type, total_days, used_days) "
                    "VALUES (?, ?, ?, ?)",
                    (emp_id, leave_type, total, used),
                )
        for username, password, role, emp_id in _USERS:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, employee_id) VALUES (?, ?, ?, ?)",
                (username, hash_password(password), role, emp_id),
            )

        # A couple of sample workflow records so the admin dashboard is not empty.
        # Dates are relative to today so the demo data never goes stale.
        today = date.today()
        start = _next_weekday(today, 21)
        conn.execute(
            "INSERT INTO leave_requests (employee_id, leave_type, start_date, end_date, days, reason, "
            "status, created_at) VALUES (?, 'Annual', ?, ?, 2, 'Family function (sample request)', "
            "'Pending', datetime('now'))",
            ("EMP101", start.isoformat(), _next_weekday(start, 1).isoformat()),
        )
        conn.execute(
            "INSERT INTO hr_tickets (employee_id, category, description, status, created_at, updated_at) "
            "VALUES ('EMP103', 'Benefits', 'How do I add my spouse to the group health insurance? "
            "(sample ticket)', 'Open', datetime('now'), datetime('now'))"
        )
    log_event(logger, "database_seeded", employees=len(_EMPLOYEES))


if __name__ == "__main__":
    from utils.logging_config import setup_logging

    setup_logging()
    init_database()
    print("Database ready. Demo logins:")
    for cred in DEMO_CREDENTIALS:
        print(f"  {cred['role']:9} {cred['username']:14} / {cred['password']}")
