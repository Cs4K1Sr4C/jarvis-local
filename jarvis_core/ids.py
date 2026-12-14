"""Identifier helpers. Prefixed ids make traces readable (``tool_3f9a…``)."""

import secrets
import time


def new_id(prefix: str) -> str:
    """Return a short, unique, prefix-tagged identifier."""
    return f"{prefix}_{secrets.token_hex(6)}"


def now() -> float:
    """Wall-clock timestamp used for persisted records."""
    return time.time()
