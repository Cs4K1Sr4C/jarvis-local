"""Shared kernel for the JARVIS agentic runtime.

Everything in here is dependency-free (standard library only) so that it can
be imported by every other ``jarvis_*`` package, by tests, and by sandboxed
child processes without pulling in torch, ollama or audio drivers.
"""

from jarvis_core.errors import (
    BudgetExceeded,
    Cancelled,
    ConfigError,
    JarvisError,
    NotFound,
    PermissionDenied,
    SchemaValidationError,
    ToolExecutionError,
)
from jarvis_core.ids import new_id

__all__ = [
    "BudgetExceeded",
    "Cancelled",
    "ConfigError",
    "JarvisError",
    "NotFound",
    "PermissionDenied",
    "SchemaValidationError",
    "ToolExecutionError",
    "new_id",
]
