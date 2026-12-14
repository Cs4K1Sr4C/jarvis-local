"""Sensitive-data redaction applied before anything is traced, logged or streamed."""

import re
from typing import Any, Iterable

REDACTED = "[REDACTED]"

_VALUE_PATTERNS = (
    re.compile(r"(?i)\b(bearer|basic)\s+[a-z0-9._~+/=-]{8,}"),
    re.compile(r"\b(sk|pk|ghp|gho|xox[abp])[-_][A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"),
)


class Redactor:
    def __init__(self, sensitive_keys: Iterable[str] = (), max_chars: int = 2000):
        self._keys = tuple(k.lower() for k in sensitive_keys)
        self._max_chars = max_chars
        self._literals: frozenset = frozenset()

    def add_secret(self, value: str) -> None:
        """Mask every later occurrence of ``value`` (a credential handed out by the vault)."""
        if isinstance(value, str) and len(value) >= 4:
            self._literals = self._literals | {value}

    def remove_secret(self, value: str) -> None:
        self._literals = self._literals - {value}

    def _sensitive(self, key: str) -> bool:
        lowered = key.lower().replace("-", "_")
        return any(k in lowered for k in self._keys)

    def redact(self, value: Any, _depth: int = 0) -> Any:
        """Return a JSON-safe copy of ``value`` with secrets masked and long text clipped."""
        if _depth > 8:
            return "[…]"
        if isinstance(value, dict):
            return {
                # Numbers and booleans are counters and limits ("tokens": 84), never credentials.
                str(k): REDACTED if self._sensitive(str(k)) and v not in (None, "") and not isinstance(v, (int, float))
                else self.redact(v, _depth + 1)
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple, set, frozenset)):
            items = list(value)
            clipped = [self.redact(v, _depth + 1) for v in items[:100]]
            if len(items) > 100:
                clipped.append(f"[… {len(items) - 100} more]")
            return clipped
        if isinstance(value, str):
            text = value
            for literal in self._literals:
                if literal in text:
                    text = text.replace(literal, REDACTED)
            for pattern in _VALUE_PATTERNS:
                text = pattern.sub(REDACTED, text)
            if len(text) > self._max_chars:
                text = text[: self._max_chars] + f"… [{len(value) - self._max_chars} more chars]"
            return text
        if isinstance(value, (int, float, bool)) or value is None:
            return value
        if isinstance(value, bytes):
            return f"[{len(value)} bytes]"
        return self.redact(str(value), _depth + 1)
