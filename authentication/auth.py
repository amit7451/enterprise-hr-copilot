"""Password hashing and login.

Passwords are hashed with PBKDF2-HMAC-SHA256 (standard library) using a random
per-user salt. Stored format: ``pbkdf2_sha256$<iterations>$<salt_hex>$<hash_hex>``.
"""
from __future__ import annotations

import hashlib
import hmac
import secrets

from database import repository
from utils.logging_config import get_logger, log_event

logger = get_logger("auth")

PBKDF2_ITERATIONS = 260_000
_ALGORITHM = "pbkdf2_sha256"


def hash_password(password: str, *, iterations: int | None = None) -> str:
    iterations = iterations or PBKDF2_ITERATIONS
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"{_ALGORITHM}${iterations}${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iterations, salt_hex, hash_hex = stored_hash.split("$")
        if algorithm != _ALGORITHM:
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iterations)
        )
        return hmac.compare_digest(digest.hex(), hash_hex)
    except (ValueError, TypeError):
        return False


# Used so that unknown usernames cost the same time as wrong passwords.
_DUMMY_HASH = hash_password("not-a-real-password")


def authenticate(username: str, password: str) -> dict | None:
    """Return the session user dict on success, otherwise ``None``."""
    username = (username or "").strip()
    if not username or not password or len(username) > 64 or len(password) > 256:
        return None

    record = repository.get_user_by_username(username)
    if record is None:
        verify_password(password, _DUMMY_HASH)
        log_event(logger, "login_failed", reason="unknown_user")
        return None
    if not verify_password(password, record["password_hash"]):
        log_event(logger, "login_failed", reason="bad_password", user_id=record["user_id"])
        return None

    log_event(logger, "login_success", user_id=record["user_id"], role=record["role"])
    return repository.public_user(record)
