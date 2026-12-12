"""SQLite schema. All tables are created idempotently."""

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS employees (
    employee_id  TEXT PRIMARY KEY,
    full_name    TEXT NOT NULL,
    email        TEXT NOT NULL,
    department   TEXT NOT NULL,
    designation  TEXT NOT NULL,
    join_date    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS users (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    username       TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash  TEXT NOT NULL,
    role           TEXT NOT NULL CHECK (role IN ('employee', 'hr_admin')),
    employee_id    TEXT NOT NULL REFERENCES employees(employee_id)
);

CREATE TABLE IF NOT EXISTS leave_balances (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id  TEXT NOT NULL REFERENCES employees(employee_id),
    leave_type   TEXT NOT NULL,
    total_days   REAL NOT NULL CHECK (total_days >= 0),
    used_days    REAL NOT NULL DEFAULT 0 CHECK (used_days >= 0),
    UNIQUE (employee_id, leave_type)
);

CREATE TABLE IF NOT EXISTS leave_requests (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id  TEXT NOT NULL REFERENCES employees(employee_id),
    leave_type   TEXT NOT NULL,
    start_date   TEXT NOT NULL,
    end_date     TEXT NOT NULL,
    days         REAL NOT NULL CHECK (days > 0),
    reason       TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'Pending'
                 CHECK (status IN ('Pending', 'Approved', 'Rejected')),
    created_at   TEXT NOT NULL,
    decided_by   TEXT,
    decided_at   TEXT
);

CREATE TABLE IF NOT EXISTS hr_tickets (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    employee_id  TEXT NOT NULL REFERENCES employees(employee_id),
    category     TEXT NOT NULL,
    description  TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'Open'
                 CHECK (status IN ('Open', 'In Progress', 'Resolved', 'Closed')),
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_leave_requests_employee ON leave_requests(employee_id, status);
CREATE INDEX IF NOT EXISTS idx_hr_tickets_employee ON hr_tickets(employee_id);
"""
