import pytest

from authentication.auth import authenticate, hash_password, verify_password
from authentication.permissions import PermissionDenied, require_admin, verify_actor
from tools import admin_tools, hr_tools


def test_hash_and_verify():
    stored = hash_password("S3cret!", iterations=1000)
    assert verify_password("S3cret!", stored)
    assert not verify_password("wrong", stored)
    assert not verify_password("S3cret!", "garbage")
    assert hash_password("S3cret!", iterations=1000) != stored  # random salt


def test_login_success_and_failure(app_env):
    user = authenticate("priya.sharma", "Employee@123")
    assert user["role"] == "employee" and user["employee_id"] == "EMP101"
    assert "password_hash" not in user
    assert authenticate("priya.sharma", "wrong") is None
    assert authenticate("nobody", "Employee@123") is None
    assert authenticate("", "") is None
    assert authenticate("hr.admin", "Admin@123")["role"] == "hr_admin"


def test_username_is_case_insensitive(app_env):
    assert authenticate("PRIYA.SHARMA", "Employee@123") is not None


def test_forged_actor_is_rejected(app_env, users):
    forged = {"user_id": 9999, "role": "hr_admin", "employee_id": "EMP101"}
    with pytest.raises(PermissionDenied):
        verify_actor(forged)
    with pytest.raises(PermissionDenied):
        require_admin(forged)
    with pytest.raises(PermissionDenied):
        verify_actor(None)


def test_role_comes_from_database_not_from_actor_dict(app_env, users):
    tampered = dict(users["priya.sharma"], role="hr_admin")  # employee pretends to be admin
    with pytest.raises(PermissionDenied):
        admin_tools.dashboard_counts(tampered)
    with pytest.raises(PermissionDenied):
        admin_tools.list_all_leave_requests(tampered)


def test_employee_cannot_read_or_write_other_employees(app_env, users):
    priya = users["priya.sharma"]
    with pytest.raises(PermissionDenied):
        hr_tools.get_leave_balance(priya, "EMP102")
    with pytest.raises(PermissionDenied):
        hr_tools.create_hr_ticket(priya, "EMP102", "Other", "Ticket filed as someone else")
    with pytest.raises(PermissionDenied):
        hr_tools.submit_leave_request(priya, "EMP102", "Annual", "2030-03-04", "2030-03-04", "x y z")


def test_admin_may_read_balances_but_not_file_for_others(app_env, users):
    admin = users["hr.admin"]
    assert hr_tools.get_leave_balance(admin, "EMP102")["employee_name"] == "Rahul Verma"
    with pytest.raises(PermissionDenied):
        hr_tools.create_hr_ticket(admin, "EMP102", "Other", "Admin cannot file as an employee")


def test_employee_cannot_use_admin_actions(app_env, users):
    priya = users["priya.sharma"]
    for call in (
        lambda: admin_tools.decide_leave_request(priya, 1, "Approved"),
        lambda: admin_tools.list_all_tickets(priya),
        lambda: admin_tools.list_all_leave_balances(priya),
        lambda: admin_tools.set_ticket_status(priya, 1, "Closed"),
    ):
        with pytest.raises(PermissionDenied):
            call()
