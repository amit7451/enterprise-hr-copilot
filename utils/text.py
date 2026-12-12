"""Small text helpers shared by several modules."""
from __future__ import annotations

import re

_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def message_text(message) -> str:
    """Return plain text from a LangChain message (content may be str or content blocks)."""
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type") == "text":
                parts.append(str(block.get("text", "")))
        return "".join(parts).strip()
    return str(content).strip()


def strip_control_chars(text: str) -> str:
    return _CONTROL_CHARS.sub("", text)


def fmt_days(value: float) -> str:
    """12.0 -> '12', 1.5 -> '1.5'."""
    return str(int(value)) if float(value).is_integer() else f"{value:g}"
