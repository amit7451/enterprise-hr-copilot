"""All SQL lives here. Every statement uses bound parameters (no string-built SQL)."""
from __future__ import annotations

from datetime import datetime, timezone

from database.db import get_connection


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def leave_ref(request_id: int) -> str:
    return f"LR-{request_id:04d}"


def ticket_ref(ticket_id: int) -> str:
    return f"HR-{ticket_id:04d}"


def public_user(record: dict) -> dict:
    """The safe subset of a user record kept in the session (no password hash)."""
    return {
        "user_id": record["user_id"],
        "username": record["username"],
        "role": record["role"],
        "employee_id": record["employee_id"],
        "full_name": record["full_name"],
    }


# --------------------------------------------------------------------- users
_USER_SELECT = """
    SELECT u.id AS user_id, u.username, u.password_hash, u.role,
           u.employee_id, e.full_name
    FROM users u JOIN employees e ON e.employee_id = u.employee_id
"""


def get_user_by_username(username: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(_USER_SELECT + " WHERE u.username = ?", (username,)).fetchone()
    return dict(row) if row else None


def get_user_by_id(user_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(_USER_SELECT + " WHERE u.id = ?", (user_id,)).fetchone()
    return dict(row) if row else None


# ----------------------------------------------------------------- employees
def get_employee(employee_id: str) -> dict | None:
    with get_connection() as conn:
        row = conn.execute(
            "SELECT * FROM employees WHERE employee_id = ?", (employee_id,)
        ).fetchone()
    return dict(row) if row else None


def count_employees() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM employees").fetchone()[0]


# ------------------------------------------------------------ leave balances
def get_leave_balances(employee_id: str) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT leave_type, total_days, used_days FROM leave_balances "
            "WHERE employee_id = ? ORDER BY leave_type",
            (employee_id,),
        ).fetchall()
    return [dict(r) for r in rows]


def list_all_leave_balances() -> list[dict]:
    """Return leave balances for all employees including pending reserved days."""
    sql = """
        SELECT e.employee_id, e.full_name, e.department,
               lb.leave_type, lb.total_days, lb.used_days,
               COALESCE((
                   SELECT SUM(lr.days)
                   FROM leave_requests lr
                   WHERE lr.employee_id = lb.employee_id
                     AND lr.leave_type = lb.leave_type
                     AND lr.status = 'Pending'
               ), 0) AS pending_days
        FROM leave_balances lb
        JOIN employees e ON e.employee_id = lb.employee_id
        ORDER BY e.full_name, lb.leave_type
    """
    with get_connection() as conn:
        rows = conn.execute(sql).fetchall()
    return [
        dict(r)
        | {
            "pending_days": float(r["pending_days"]),
            "available_days": float(r["total_days"]) - float(r["used_days"]) - float(r["pending_days"]),
        }
        for r in rows
    ]


def get_reserved_days(employee_id: str, leave_type: str) -> float:
    """Days already requested (Pending) but not yet approved."""
    with get_connection() as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(days), 0) FROM leave_requests "
            "WHERE employee_id = ? AND leave_type = ? AND status = 'Pending'",
            (employee_id, leave_type),
        ).fetchone()
    return float(row[0])


# ------------------------------------------------------------ leave requests
def find_overlapping_requests(employee_id: str, start_date: str, end_date: str) -> list[dict]:
    with get_connection() as conn:
        rows = conn.execute(
            "SELECT * FROM leave_requests WHERE employee_id = ? "
            "AND status IN ('Pending', 'Approved') AND start_date <= ? AND end_date >= ?",
            (employee_id, end_date, start_date),
        ).fetchall()
    return [dict(r) | {"ref": leave_ref(r["id"])} for r in rows]


def insert_leave_request(
    employee_id: str, leave_type: str, start_date: str, end_date: str, days: float, reason: str
) -> int:
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO leave_requests "
            "(employee_id, leave_type, start_date, end_date, days, reason, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, 'Pending', ?)",
            (employee_id, leave_type, start_date, end_date, days, reason, _now()),
        )
        return cur.lastrowid


def get_leave_request(request_id: int) -> dict | None:
    with get_connection() as conn:
        row = conn.execute("SELECT * FROM leave_requests WHERE id = ?", (request_id,)).fetchone()
    return dict(row) | {"ref": leave_ref(row["id"])} if row else None


def list_leave_requests(employee_id: str | None = None, status: str | None = None) -> list[dict]:
    sql = (
        "SELECT r.*, e.full_name FROM leave_requests r "
        "JOIN employees e ON e.employee_id = r.employee_id WHERE 1 = 1"
    )
    params: list = []
    if employee_id is not None:
        sql += " AND r.employee_id = ?"
        params.append(employee_id)
    if status is not None:
        sql += " AND r.status = ?"
        params.append(status)
    sql += " ORDER BY r.created_at DESC, r.id DESC"
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) | {"ref": leave_ref(r["id"])} for r in rows]


def count_pending_leaves() -> int:
    with get_connection() as conn:
        return conn.execute(
            "SELECT COUNT(*) FROM leave_requests WHERE status = 'Pending'"
        ).fetchone()[0]


def decide_leave_request(request_id: int, decision: str, decided_by: str) -> tuple[bool, str]:
    """Approve or reject a pending request. Approval deducts from the balance atomically."""
    if decision not in ("Approved", "Rejected"):
        return False, "Decision must be Approved or Rejected."
    with get_connection() as conn:
        conn.execute("BEGIN IMMEDIATE")
        req = conn.execute("SELECT * FROM leave_requests WHERE id = ?", (request_id,)).fetchone()
        if req is None:
            return False, "Leave request not found."
        if req["status"] != "Pending":
            return False, f"This request is already {req['status']}."

        if decision == "Approved":
            bal = conn.execute(
                "SELECT id, total_days, used_days FROM leave_balances "
                "WHERE employee_id = ? AND leave_type = ?",
                (req["employee_id"], req["leave_type"]),
            ).fetchone()
            if bal is None or bal["used_days"] + req["days"] > bal["total_days"] + 1e-9:
                return False, "The employee no longer has enough balance for this request."
            conn.execute(
                "UPDATE leave_balances SET used_days = used_days + ? WHERE id = ?",
                (req["days"], bal["id"]),
            )

        conn.execute(
            "UPDATE leave_requests SET status = ?, decided_by = ?, decided_at = ? WHERE id = ?",
            (decision, decided_by, _now(), request_id),
        )
    return True, f"Request {leave_ref(request_id)} {decision.lower()}."


# ------------------------------------------------------------------- tickets
def insert_ticket(employee_id: str, category: str, description: str) -> int:
    now = _now()
    with get_connection() as conn:
        cur = conn.execute(
            "INSERT INTO hr_tickets (employee_id, category, description, status, created_at, updated_at) "
            "VALUES (?, ?, ?, 'Open', ?, ?)",
            (employee_id, category, description, now, now),
        )
        return cur.lastrowid


def list_tickets(employee_id: str | None = None, status: str | None = None) -> list[dict]:
    sql = (
        "SELECT t.*, e.full_name FROM hr_tickets t "
        "JOIN employees e ON e.employee_id = t.employee_id WHERE 1 = 1"
    )
    params: list = []
    if employee_id is not None:
        sql += " AND t.employee_id = ?"
        params.append(employee_id)
    if status is not None:
        sql += " AND t.status = ?"
        params.append(status)
    sql += " ORDER BY t.created_at DESC, t.id DESC"
    with get_connection() as conn:
        rows = conn.execute(sql, params).fetchall()
    return [dict(r) | {"ref": ticket_ref(r["id"])} for r in rows]


def update_ticket_status(ticket_id: int, status: str) -> bool:
    with get_connection() as conn:
        cur = conn.execute(
            "UPDATE hr_tickets SET status = ?, updated_at = ? WHERE id = ?",
            (status, _now(), ticket_id),
        )
        return cur.rowcount == 1


def count_tickets() -> int:
    with get_connection() as conn:
        return conn.execute("SELECT COUNT(*) FROM hr_tickets").fetchone()[0]
