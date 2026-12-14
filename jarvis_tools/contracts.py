"""Tool contracts: the serialisable description of a tool, a call and a result.

Metadata (:class:`ToolSpec`) is deliberately separate from the executor that
implements it, from the runtime that schedules it and from the repository
that persists dynamic definitions — so a tool can come from Python code, a
forged definition or an MCP server and still be scheduled, authorised, traced
and shown in the UI through exactly one path.
"""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple

SIDE_EFFECTS = ("none", "read", "write", "external")
# Statuses a finished invocation can have.
STATUSES = ("ok", "error", "denied", "timeout", "cancelled", "skipped")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict = field(default_factory=lambda: {"type": "object", "properties": {}})
    output_schema: Optional[dict] = None
    version: int = 1
    # none: pure; read: observes the world; write: changes local state;
    # external: acts outside the process (browser, network POST, other agents).
    side_effects: str = "read"
    capabilities: frozenset = frozenset()
    timeout_s: Optional[float] = None
    retries: Optional[int] = None
    idempotent: bool = True
    # None → unlimited for pure/read tools, 1 for side-effecting tools.
    max_concurrency: Optional[int] = None
    # Calls that share a resource key never run at the same time.
    resource_keys: Tuple[str, ...] = ()
    requires_approval: Optional[bool] = None
    source: str = "builtin"  # builtin | dynamic | mcp | mesh
    tags: Tuple[str, ...] = ()
    enabled: bool = True
    # The call only coordinates other calls (a composite tool, a delegation).
    # It does not occupy a global execution slot: if it did, enough of them
    # running at once would starve the very calls they are waiting for.
    orchestrates: bool = False

    def __post_init__(self):
        if self.side_effects not in SIDE_EFFECTS:
            raise ValueError(f"side_effects must be one of {SIDE_EFFECTS}")
        object.__setattr__(self, "capabilities", frozenset(self.capabilities))
        object.__setattr__(self, "resource_keys", tuple(self.resource_keys))
        object.__setattr__(self, "tags", tuple(self.tags))

    @property
    def effective_concurrency(self) -> Optional[int]:
        if self.max_concurrency is not None:
            return self.max_concurrency
        return None if self.side_effects in ("none", "read") else 1

    def to_llm_schema(self) -> dict:
        """The function-calling schema handed to the model."""
        params = dict(self.input_schema)
        if params.get("type") == "dict":  # legacy Modelfile spelling
            params["type"] = "object"
        return {
            "type": "function",
            "function": {"name": self.name, "description": self.description, "parameters": params},
        }

    def to_dict(self) -> dict:
        return {
            "name": self.name, "description": self.description, "version": self.version,
            "input_schema": self.input_schema, "output_schema": self.output_schema,
            "side_effects": self.side_effects, "capabilities": sorted(self.capabilities),
            "timeout_s": self.timeout_s, "retries": self.retries, "idempotent": self.idempotent,
            "max_concurrency": self.max_concurrency, "resource_keys": list(self.resource_keys),
            "requires_approval": self.requires_approval, "source": self.source,
            "tags": list(self.tags), "enabled": self.enabled, "orchestrates": self.orchestrates,
        }


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    args: dict = field(default_factory=dict)
    depends_on: Tuple[str, ...] = ()
    priority: int = 0
    group: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "args": self.args,
            "depends_on": list(self.depends_on), "priority": self.priority, "group": self.group,
        }


def args_digest(args: Any) -> str:
    """Stable fingerprint of call arguments (used for loop detection and provenance)."""
    blob = json.dumps(args, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


@dataclass
class ToolResult:
    call_id: str
    name: str
    status: str
    output: Any = None
    error: Optional[dict] = None
    started: float = 0.0
    ended: float = 0.0
    attempts: int = 0
    provenance: dict = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def duration_ms(self) -> float:
        return round(max(0.0, self.ended - self.started) * 1000.0, 3)

    def text(self, max_chars: Optional[int] = None) -> str:
        """The result as the model should read it."""
        if self.ok:
            body = self.output if isinstance(self.output, str) else json.dumps(self.output, default=str, ensure_ascii=False)
        else:
            err = self.error or {}
            body = f"ERROR ({err.get('code', self.status)}): {err.get('message', self.status)}"
        if max_chars is not None and len(body) > max_chars:
            body = body[:max_chars] + f"… [truncated {len(body) - max_chars} chars]"
        return body

    def to_dict(self) -> dict:
        return {
            "call_id": self.call_id, "name": self.name, "status": self.status, "ok": self.ok,
            "output": self.output, "error": self.error, "started": self.started, "ended": self.ended,
            "duration_ms": self.duration_ms, "attempts": self.attempts, "provenance": self.provenance,
        }
