"""Application logging.

Logs carry timestamps, event names and workflow outcomes. They deliberately do
NOT contain chat messages, leave reasons, ticket text or passwords.
"""
from __future__ import annotations

import logging
import sys
import time
from logging.handlers import RotatingFileHandler

from config import get_settings

ROOT_LOGGER = "hrcopilot"
_configured = False


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure the application logger once (safe to call on every Streamlit rerun)."""
    global _configured
    logger = logging.getLogger(ROOT_LOGGER)
    if _configured:
        return logger

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%Y-%m-%dT%H:%M:%SZ"
    )
    formatter.converter = time.gmtime  # timestamps in UTC

    logger.setLevel(level)
    logger.propagate = False

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)
    logger.addHandler(console)

    try:
        log_file = get_settings().log_file
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError:  # read-only file systems: console logging only
        logger.warning("File logging unavailable; using console only")

    _configured = True
    return logger


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(f"{ROOT_LOGGER}.{name}")


def log_event(logger: logging.Logger, event: str, level: int = logging.INFO, **fields) -> None:
    """Log ``event key=value ...`` with values flattened and truncated."""
    parts = []
    for key, value in fields.items():
        text = str(value).replace("\n", " ").replace("\r", " ")
        parts.append(f"{key}={text[:80]}")
    logger.log(level, "%s %s", event, " ".join(parts))
