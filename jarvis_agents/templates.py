"""Agent templates: reusable, serialisable descriptions agents are instantiated from."""

import json
import time
from dataclasses import asdict, dataclass, field
from typing import Optional, Tuple

from jarvis_core.db import Database
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError
from jarvis_core.schema import validate


@dataclass(frozen=True)
class AgentTemplate:
    name: str
    role: str
    description: str
    system_prompt: str
    strategy: str = "react"
    model: Optional[str] = None  # None → the runtime's default model
    # Tool-name patterns and capabilities an instance may hold — an upper
    # bound: what it actually gets is this intersected with its parent's grant.
    tools: Tuple[str, ...] = ()
    capabilities: Tuple[str, ...] = ()
    can_delegate: bool = False
    verify: bool = False
    # isolated: private agent scope; shared: also the team's shared scope.
    memory: str = "isolated"
    max_iterations: Optional[int] = None
    max_tool_calls: Optional[int] = None
    token_budget: Optional[int] = None
    deadline_s: Optional[float] = None
    builtin: bool = False

    def to_dict(self) -> dict:
        data = asdict(self)
        data["tools"], data["capabilities"] = list(self.tools), list(self.capabilities)
        return data


TEMPLATE_SCHEMA = {
    "type": "object",
    "required": ["name", "role", "description", "system_prompt"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,31}$"},
        "role": {"type": "string", "minLength": 2, "maxLength": 40},
        "description": {"type": "string", "minLength": 4, "maxLength": 400},
        "system_prompt": {"type": "string", "minLength": 8, "maxLength": 6000},
        "strategy": {"enum": ["direct", "react", "plan_execute"], "default": "react"},
        "model": {"type": ["string", "null"], "default": None},
        "tools": {"type": "array", "items": {"type": "string"}, "default": []},
        "capabilities": {"type": "array", "items": {"type": "string"}, "default": []},
        "can_delegate": {"type": "boolean", "default": False},
        "verify": {"type": "boolean", "default": False},
        "memory": {"enum": ["isolated", "shared"], "default": "isolated"},
        "max_iterations": {"type": ["integer", "null"], "minimum": 1, "default": None},
        "max_tool_calls": {"type": ["integer", "null"], "minimum": 0, "default": None},
        "token_budget": {"type": ["integer", "null"], "minimum": 64, "default": None},
        "deadline_s": {"type": ["number", "null"], "minimum": 1, "default": None},
    },
}

_BRIEF = " Be concise. Report facts you verified and say plainly what you could not do."
_READ_TOOLS = ("calculate", "get_current_time", "get_weather_report", "mcp__*")

BUILTIN_TEMPLATES = (
    AgentTemplate(
        "orchestrator", "orchestrator", "Breaks a goal into subtasks, delegates them and combines the results.",
        "You coordinate specialist agents. Split the goal into independent subtasks, delegate each with "
        "delegate_task (issue independent delegations together so they run in parallel), check what comes "
        "back, ask for corrections when a result is wrong, then give one combined answer." + _BRIEF,
        tools=("delegate_task", "message_agent", "get_task_result") + _READ_TOOLS,
        capabilities=("delegate", "tasks.read", "network", "mcp:*"), can_delegate=True, builtin=True,
    ),
    AgentTemplate(
        "planner", "planner", "Turns a goal into an ordered, dependency-aware plan without executing it.",
        "You write plans. Produce numbered steps, name which steps can run in parallel and what each needs "
        "from earlier steps. Do not execute anything." + _BRIEF,
        strategy="direct", builtin=True,
    ),
    AgentTemplate(
        "researcher", "researcher", "Gathers information with read-only tools and reports findings with sources.",
        "You research. Use the available tools to gather facts, prefer several independent sources, and "
        "report findings with where each came from. Never guess." + _BRIEF,
        tools=_READ_TOOLS + ("recall", "remember"), capabilities=("network", "mcp:*", "memory.read", "memory.write"),
        memory="shared", builtin=True,
    ),
    AgentTemplate(
        "analyst", "analyst", "Analyses data and results it is given; computes exactly with the calculator.",
        "You analyse the material you are given. Use calculate for every number you derive. State "
        "assumptions and uncertainty." + _BRIEF,
        tools=("calculate", "get_current_time", "recall"), capabilities=("memory.read",), memory="shared", builtin=True,
    ),
    AgentTemplate(
        "coder", "coder", "Writes and tests small pure functions as sandboxed tools.",
        "You write small pure Python functions as tools: draft with forge_draft_tool, test with "
        "forge_test_tool, then request publication. Keep functions minimal and include tests." + _BRIEF,
        tools=("forge_draft_tool", "forge_test_tool", "forge_publish_tool", "calculate"),
        capabilities=("tools.forge",), builtin=True,
    ),
    AgentTemplate(
        "validator", "validator", "Checks a result against its requirements and reports pass or fail with reasons.",
        "You verify. Given a requirement and a result, check each requirement, recompute numbers with "
        "calculate, and answer PASS or FAIL followed by the specific problems." + _BRIEF,
        tools=("calculate", "get_current_time"), builtin=True,
    ),
    AgentTemplate(
        "executor", "executor", "Carries out a concrete, already-decided action using the tools it is granted.",
        "You execute one concrete instruction with the tools you have. Do exactly what was asked, once, "
        "and report the outcome." + _BRIEF,
        tools=("*",), capabilities=("network", "browser", "mcp:*"), max_iterations=4, builtin=True,
    ),
    AgentTemplate(
        "monitor", "monitor", "Observes the state of other work and reports anomalies; cannot change anything.",
        "You observe and report. Summarise the state you are shown, flag anything failed, stalled or "
        "inconsistent, and recommend an action. You cannot act yourself." + _BRIEF,
        tools=("get_task_result", "get_current_time"), capabilities=("tasks.read",), strategy="react", builtin=True,
    ),
)


class AgentRepository:
    """Built-in templates plus operator-defined ones persisted in SQLite."""

    _MIGRATIONS = [
        "CREATE TABLE agent_templates (name TEXT PRIMARY KEY, definition TEXT NOT NULL, "
        "version INTEGER NOT NULL, created_by TEXT NOT NULL, updated_at REAL NOT NULL)"
    ]

    def __init__(self, db: Database):
        self._db = db
        db.migrate("agents", self._MIGRATIONS)
        self._builtin = {t.name: t for t in BUILTIN_TEMPLATES}

    def register_builtin(self, template: AgentTemplate) -> None:
        """Add a code-defined template (used by packages that ship their own agents)."""
        self._builtin[template.name] = template

    def get(self, name: str) -> AgentTemplate:
        if name in self._builtin:
            return self._builtin[name]
        row = self._db.query_one("SELECT definition FROM agent_templates WHERE name = ?", (name,))
        if row is None:
            raise NotFound(f"no agent template named '{name}' (available: {', '.join(self.names())})")
        data = json.loads(row["definition"])
        return AgentTemplate(**dict(data, tools=tuple(data["tools"]), capabilities=tuple(data["capabilities"])))

    def names(self) -> list:
        custom = [r["name"] for r in self._db.query("SELECT name FROM agent_templates ORDER BY name")]
        return sorted(self._builtin) + custom

    def list(self) -> list:
        return [self.get(name) for name in self.names()]

    def save(self, definition: dict, *, created_by: str) -> AgentTemplate:
        """Create or update a custom template. Built-in templates are immutable."""
        data = validate(definition, TEMPLATE_SCHEMA, path="template")
        if data["name"] in self._builtin:
            raise PermissionDenied(f"'{data['name']}' is a built-in template; save a copy under another name")
        if data["can_delegate"] and "delegate" not in data["capabilities"]:
            raise SchemaValidationError("template.capabilities: a delegating template must list 'delegate'")
        row = self._db.query_one("SELECT version FROM agent_templates WHERE name = ?", (data["name"],))
        self._db.execute(
            "INSERT INTO agent_templates(name, definition, version, created_by, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET definition = excluded.definition, version = excluded.version, "
            "created_by = excluded.created_by, updated_at = excluded.updated_at",
            (data["name"], json.dumps(data, sort_keys=True), (row["version"] + 1) if row else 1, created_by, time.time()),
        )
        return self.get(data["name"])

    def delete(self, name: str) -> None:
        if name in self._builtin:
            raise PermissionDenied(f"'{name}' is a built-in template")
        if not self._db.execute("DELETE FROM agent_templates WHERE name = ?", (name,)):
            raise NotFound(f"no agent template named '{name}'")
