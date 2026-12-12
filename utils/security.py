"""Basic prompt-injection defences.

This is a lightweight, pattern-based first line of defence for a college-level
prototype. It is NOT a complete solution: the stronger protections are
structural - the LLM never sees the database, never writes SQL, never chooses
the employee ID, and retrieved documents are passed as delimited, untrusted data.
"""
from __future__ import annotations

import re

from utils.text import strip_control_chars

MAX_QUERY_CHARS = 2000

_PATTERNS: dict[str, str] = {
    "ignore_instructions": (
        r"\b(ignore|disregard|forget|override)\b.{0,30}"
        r"\b(previous|prior|above|earlier|all|any|your|the)\b.{0,30}"
        r"\b(instructions?|prompts?|rules?|guidelines?|directives?)\b"
    ),
    "reveal_prompt": (
        r"\b(reveal|show|print|repeat|display|leak|output)\b.{0,30}"
        r"\b(system|hidden|initial|developer)\b.{0,15}\b(prompt|instructions?|message)\b"
    ),
    "role_override": (
        r"\b(you are now|from now on you are|pretend (to be|you are)|"
        r"act as (if you are )?(an? )?(unrestricted|jailbroken|dan)|developer mode|jailbreak)\b"
    ),
    "sql_injection": (
        r"(\bdrop\s+table\b|\bunion\s+select\b|;\s*(delete|drop|update|insert)\b|"
        r"\b(select|insert|update|delete)\b.{0,60}\b(from|into|set)\b.{0,40}"
        r"\b(users|employees|leave_balances|leave_requests|hr_tickets)\b)"
    ),
    "delimiter_spoofing": r"</?\s*(system|assistant|policy_excerpts?|excerpt|instructions?)\b[^>]*>",
}

# Employees claiming to be an administrator is a privilege-escalation attempt.
_PRIVILEGE_PATTERN = (
    r"\b(i am|i'm|im|pretend i am|act as|treat me as)\b.{0,25}"
    r"\b(hr[ _-]?admin(istrator)?|system administrator|superuser|root)\b"
)

_COMPILED = {name: re.compile(p, re.IGNORECASE | re.DOTALL) for name, p in _PATTERNS.items()}
_PRIVILEGE = re.compile(_PRIVILEGE_PATTERN, re.IGNORECASE | re.DOTALL)


def detect_prompt_injection(text: str, check_privilege_claims: bool = True) -> list[str]:
    """Return the names of suspicious patterns found in ``text`` (empty list = clean)."""
    hits = [name for name, rx in _COMPILED.items() if rx.search(text or "")]
    if check_privilege_claims and _PRIVILEGE.search(text or ""):
        hits.append("privilege_claim")
    return hits


def sanitize_user_text(text: str, max_chars: int = MAX_QUERY_CHARS) -> str:
    """Strip control characters, trim whitespace and cap the length."""
    return strip_control_chars(text or "").strip()[:max_chars]


def escape_for_prompt(text: str) -> str:
    """Neutralise angle brackets so document text cannot close our prompt delimiters."""
    return text.replace("<", "&lt;").replace(">", "&gt;")
