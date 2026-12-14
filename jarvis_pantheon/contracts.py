"""Typed contracts shared by every Pantheon component.

Two envelopes cross component boundaries:

* :class:`PantheonMessage` — what agents and services say to each other. It is
  validated before it is persisted or routed; nothing downstream has to guess
  whether a field is present.
* :class:`ExecutionContract` — what the Workflow Hexagon hands the Governance
  Triangle before a protected operation. An approval is bound to the digest of
  this contract, so approving one operation never authorises another.
"""

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from jarvis_core.ids import new_id
from jarvis_core.schema import validate

MESSAGE_VERSION = 1
PRIORITIES = ("low", "normal", "high", "critical")
TRUST_LEVELS = ("system", "trusted", "internal", "untrusted")
CLASSIFICATIONS = ("public", "internal", "confidential", "secret")
RISK_LEVELS = ("low", "medium", "high", "critical")

MISSION_STATES = ("created", "planning", "executing", "waiting", "evaluating",
                  "suspended", "completed", "failed", "cancelled")
TASK_STATES = ("created", "ready", "running", "blocked", "retrying", "waiting", "suspended",
               "escalated", "completed", "failed", "cancelled", "skipped")

MESSAGE_SCHEMA = {
    "type": "object",
    "required": ["id", "type", "version", "correlationId", "source", "target", "timestamp", "priority",
                 "context", "payload", "security"],
    "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "minLength": 4},
        "type": {"type": "string", "pattern": r"^[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)+$"},
        "version": {"type": "integer", "minimum": 1},
        "correlationId": {"type": "string", "minLength": 4},
        "causationId": {"type": ["string", "null"]},
        "conversationId": {"type": ["string", "null"]},
        "missionId": {"type": ["string", "null"]},
        "taskId": {"type": ["string", "null"]},
        "source": {"type": "object", "required": ["agentId", "role"], "additionalProperties": False,
                   "properties": {"agentId": {"type": "string", "minLength": 2}, "role": {"type": "string"}}},
        "target": {"type": "object", "additionalProperties": False,
                   "properties": {"agentId": {"type": ["string", "null"]}, "capability": {"type": ["string", "null"]},
                                  "groupId": {"type": ["string", "null"]}}},
        "timestamp": {"type": "number"},
        "expiresAt": {"type": ["number", "null"]},
        "idempotencyKey": {"type": ["string", "null"]},
        "priority": {"enum": list(PRIORITIES)},
        "context": {"type": "object", "additionalProperties": False,
                    "properties": {"stateVersion": {"type": ["integer", "null"]}, "tenantId": {"type": ["string", "null"]},
                                   "projectId": {"type": ["string", "null"]}, "traceId": {"type": ["string", "null"]}}},
        "payload": {"type": "object"},
        "security": {"type": "object", "required": ["classification", "permissions", "trustLevel"],
                     "additionalProperties": False,
                     "properties": {"classification": {"enum": list(CLASSIFICATIONS)},
                                    "permissions": {"type": "array", "items": {"type": "string"}},
                                    "trustLevel": {"enum": list(TRUST_LEVELS)}}},
    },
}


@dataclass
class PantheonMessage:
    type: str
    source: dict
    target: dict
    payload: dict = field(default_factory=dict)
    id: str = field(default_factory=lambda: new_id("msg"))
    version: int = MESSAGE_VERSION
    correlationId: str = ""
    causationId: Optional[str] = None
    conversationId: Optional[str] = None
    missionId: Optional[str] = None
    taskId: Optional[str] = None
    timestamp: float = field(default_factory=time.time)
    expiresAt: Optional[float] = None
    idempotencyKey: Optional[str] = None
    priority: str = "normal"
    context: dict = field(default_factory=dict)
    security: dict = field(default_factory=lambda: {"classification": "internal", "permissions": [], "trustLevel": "internal"})

    def __post_init__(self):
        if not self.correlationId:
            self.correlationId = self.id

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> "PantheonMessage":
        """Raise :class:`SchemaValidationError` unless the envelope is well formed."""
        validate(self.to_dict(), MESSAGE_SCHEMA, path="message")
        if not any(self.target.get(k) for k in ("agentId", "capability", "groupId")):
            from jarvis_core.errors import SchemaValidationError

            raise SchemaValidationError("message.target: one of agentId, capability or groupId is required")
        return self

    @classmethod
    def from_dict(cls, data: dict) -> "PantheonMessage":
        validate(data, MESSAGE_SCHEMA, path="message")
        return cls(**data)

    def reply(self, type: str, payload: dict, *, source: dict, trust: str = "internal") -> "PantheonMessage":
        """A response that keeps the correlation chain intact."""
        return PantheonMessage(
            type=type, source=source, target={"agentId": self.source["agentId"]}, payload=payload,
            correlationId=self.correlationId, causationId=self.id, conversationId=self.conversationId,
            missionId=self.missionId, taskId=self.taskId, priority=self.priority, context=dict(self.context),
            security=dict(self.security, trustLevel=trust),
        )

    @property
    def partition(self) -> str:
        """Messages in one partition are delivered in order."""
        return f"{self.target.get('agentId') or self.target.get('capability') or self.target.get('groupId')}" \
               f"|{self.conversationId or self.missionId or '-'}"


def digest(value: Any) -> str:
    """Stable content hash used for approval binding, idempotency and the audit chain."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class ExecutionContract:
    """One protected operation, described completely enough to be judged and audited."""

    operation: str  # e.g. plan.approve, branch.execute, tool.invoke, merge.accept, mission.complete
    actor: str  # agent or principal asking
    mission_id: Optional[str] = None
    task_id: Optional[str] = None
    branch_id: Optional[str] = None
    execution_id: str = field(default_factory=lambda: new_id("exec"))
    authority: Optional[str] = None  # who delegated the authority the actor is using
    state_version: Optional[int] = None
    inputs: dict = field(default_factory=dict)
    output_ref: Optional[str] = None
    dependencies: tuple = ()
    deadline: Optional[float] = None
    risk: str = "low"
    permissions: tuple = ()
    approvals: tuple = ()
    checkpoint_ref: Optional[str] = None
    correlation_id: Optional[str] = None
    causation_id: Optional[str] = None
    resource: Optional[str] = None  # tool name, memory scope, state path …
    side_effects: str = "none"
    irreversible: bool = False
    classification: str = "internal"
    provenance: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        data = asdict(self)
        data["dependencies"], data["permissions"], data["approvals"] = (
            list(self.dependencies), list(self.permissions), list(self.approvals))
        return data

    @property
    def binding(self) -> str:
        """What an approval approves: this operation, these inputs, this state version, this scope."""
        return digest({"operation": self.operation, "actor": self.actor, "mission": self.mission_id,
                       "task": self.task_id, "branch": self.branch_id, "resource": self.resource,
                       "inputs": self.inputs, "state_version": self.state_version,
                       "permissions": sorted(self.permissions)})


@dataclass
class Verdict:
    """The Governance Triangle's answer to an :class:`ExecutionContract`."""

    decision: str  # allow | deny | require_approval
    risk: str = "low"
    reasons: list = field(default_factory=list)
    safeguards: list = field(default_factory=list)
    policy_version: int = 0
    approval: Optional[dict] = None
    approved_by_human: bool = False

    @property
    def allowed(self) -> bool:
        return self.decision == "allow"

    def to_dict(self) -> dict:
        return asdict(self)
