import sqlite3

import pytest

from authentication.auth import authenticate
from database import repository
from database.db import get_connection
from database.seed import init_database


def test_schema_has_required_tables(app_env):
    with get_connection() as conn:
        names = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"users", "employees", "leave_balances", "leave_requests", "hr_tickets"} <= names


def test_seed_data_and_idempotent_init(app_env):
    assert repository.count_employees() == 4
    init_database()  # second call must not duplicate anything
    assert repository.count_employees() == 4
    rahul = {b["leave_type"]: b for b in repository.get_leave_balances("EMP102")}
    priya = {b["leave_type"]: b for b in repository.get_leave_balances("EMP101")}
    assert rahul["Casual"]["total_days"] - rahul["Casual"]["used_days"] == 0
    assert priya["Annual"]["total_days"] - priya["Annual"]["used_days"] == 14


def test_passwords_are_hashed(app_env):
    record = repository.get_user_by_username("priya.sharma")
    assert record["password_hash"].startswith("pbkdf2_sha256$")
    assert "Employee@123" not in record["password_hash"]


def test_sql_injection_in_username_is_harmless(app_env):
    assert repository.get_user_by_username("' OR '1'='1") is None
    assert authenticate("priya.sharma' --", "x") is None
    assert repository.count_employees() == 4


def test_check_constraints_reject_bad_status(app_env):
    with pytest.raises(sqlite3.IntegrityError):
        with get_connection() as conn:
            conn.execute(
                "INSERT INTO leave_requests (employee_id, leave_type, start_date, end_date, days, reason, "
                "status, created_at) VALUES ('EMP101','Annual','2030-01-01','2030-01-01',1,'x','Bogus','now')"
            )


def test_foreign_keys_enforced(app_env):
    with pytest.raises(sqlite3.IntegrityError):
        repository.insert_ticket("EMP999", "Other", "ticket for a missing employee")


def test_approve_deducts_balance_atomically(app_env):
    rid = repository.insert_leave_request("EMP101", "Annual", "2030-03-04", "2030-03-05", 2, "trip")
    ok, _ = repository.decide_leave_request(rid, "Approved", "hr.admin")
    assert ok
    annual = {b["leave_type"]: b for b in repository.get_leave_balances("EMP101")}["Annual"]
    assert annual["used_days"] == 6  # 4 used + 2 approved
    ok, msg = repository.decide_leave_request(rid, "Approved", "hr.admin")  # cannot decide twice
    assert not ok and "already" in msg
    assert {b["leave_type"]: b for b in repository.get_leave_balances("EMP101")}["Annual"]["used_days"] == 6


def test_approve_blocked_when_balance_insufficient(app_env):
    rid = repository.insert_leave_request("EMP102", "Casual", "2030-03-04", "2030-03-04", 1, "errand")
    ok, msg = repository.decide_leave_request(rid, "Approved", "hr.admin")
    assert not ok and "balance" in msg
    assert repository.get_leave_request(rid)["status"] == "Pending"


def test_reject_does_not_touch_balance(app_env):
    rid = repository.insert_leave_request("EMP101", "Sick", "2030-03-04", "2030-03-04", 1, "fever")
    ok, _ = repository.decide_leave_request(rid, "Rejected", "hr.admin")
    assert ok
    sick = {b["leave_type"]: b for b in repository.get_leave_balances("EMP101")}["Sick"]
    assert sick["used_days"] == 1  # unchanged seed value
