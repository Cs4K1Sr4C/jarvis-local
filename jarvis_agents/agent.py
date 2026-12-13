"""Agents: identity, state, registry, lifecycle and instantiation."""

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from jarvis_agents.loop import LoopPolicy
from jarvis_agents.templates import AgentRepository, AgentTemplate
from jarvis_core.errors import BudgetExceeded, JarvisError, NotFound
from jarvis_core.ids import new_id
from jarvis_core.tracing import Observability
from jarvis_tools.permissions import ToolPermissionManager

# created → idle ⇄ running ⇄ suspended → terminated
TRANSITIONS = {
    "created": {"idle", "terminated"},
    "idle": {"running", "terminated"},
    "running": {"idle", "suspended", "terminated"},
    "suspended": {"running", "idle", "terminated"},
    "terminated": set(),
}


class InvalidTransition(JarvisError):
    code = "invalid_transition"


@dataclass
class Agent:
    id: str
    name: str
    template: AgentTemplate
    policy: LoopPolicy
    model: str
    parent_id: Optional[str] = None
    depth: int = 0
    ephemeral: bool = False
    group: Optional[str] = None
    state: str = "created"
    created_at: float = field(default_factory=time.time)
    terminated_at: Optional[float] = None
    children: list = field(default_factory=list)
    current_task_id: Optional[str] = None
    tasks_run: int = 0
    tokens_used: int = 0
    tool_calls: int = 0
    last_error: Optional[str] = None
    mailbox: deque = field(default_factory=lambda: deque(maxlen=50))

    @property
    def principal(self) -> str:
        return self.id

    @property
    def memory_scopes(self) -> list:
        scopes = [f"agent:{self.id}"]
        if self.template.memory == "shared" and self.group:
            scopes.append(f"shared:{self.group}")
        return scopes

    def to_dict(self) -> dict:
        return {
            "id": self.id, "name": self.name, "template": self.template.name, "role": self.template.role,
            "description": self.template.description, "state": self.state, "parent_id": self.parent_id,
            "children": list(self.children), "depth": self.depth, "ephemeral": self.ephemeral, "group": self.group,
            "model": self.model, "strategy": self.policy.strategy, "created_at": self.created_at,
            "terminated_at": self.terminated_at, "current_task_id": self.current_task_id,
            "tasks_run": self.tasks_run, "tokens_used": self.tokens_used, "tool_calls": self.tool_calls,
            "last_error": self.last_error, "mailbox": len(self.mailbox), "memory_scopes": self.memory_scopes,
            "budget": {"max_iterations": self.policy.max_iterations, "max_tool_calls": self.policy.max_tool_calls,
                       "token_budget": self.policy.token_budget, "deadline_s": self.policy.deadline_s},
        }


class AgentRegistry:
    """Live agents plus a bounded record of terminated ones (for inspection)."""

    def __init__(self, history: int = 200):
        self._lock = threading.RLock()
        self._agents: dict = {}
        self._terminated: deque = deque(maxlen=history)

    def add(self, agent: Agent) -> None:
        with self._lock:
            self._agents[agent.id] = agent
            if agent.parent_id and agent.parent_id in self._agents:
                self._agents[agent.parent_id].children.append(agent.id)

    def get(self, agent_id: str) -> Agent:
        with self._lock:
            agent = self._agents.get(agent_id)
            if agent is None:
                agent = next((a for a in self._terminated if a.id == agent_id), None)
            if agent is None:
                raise NotFound(f"no agent '{agent_id}'")
            return agent

    def live(self) -> list:
        with self._lock:
            return list(self._agents.values())

    def all(self) -> list:
        with self._lock:
            return list(self._agents.values()) + list(self._terminated)

    def retire(self, agent: Agent) -> None:
        with self._lock:
            if self._agents.pop(agent.id, None) is not None:
                self._terminated.append(agent)

    def descendants(self, agent_id: str) -> list:
        """All agents below ``agent_id`` in the hierarchy, parents before children."""
        out, queue = [], list(self.get(agent_id).children)
        while queue:
            current = queue.pop(0)
            try:
                agent = self.get(current)
            except NotFound:
                continue
            out.append(agent)
            queue.extend(agent.children)
        return out

    def is_ancestor(self, ancestor_id: str, agent_id: str) -> bool:
        seen = set()
        try:
            current = self.get(agent_id).parent_id
        except NotFound:
            return False
        while current and current not in seen:
            if current == ancestor_id:
                return True
            seen.add(current)
            try:
                current = self.get(current).parent_id
            except NotFound:
                return False
        return False

    def group(self, name: str) -> list:
        return [a for a in self.live() if a.group == name]


class AgentLifecycleManager:
    """The only place agent state changes; every transition is validated and announced."""

    def __init__(self, registry: AgentRegistry, permissions: ToolPermissionManager, obs: Observability):
        self.registry = registry
        self.permissions = permissions
        self.obs = obs
        self._listeners: list = []

    def on_terminated(self, listener: Callable[[Agent], None]) -> None:
        self._listeners.append(listener)

    def transition(self, agent: Agent, state: str, *, reason: Optional[str] = None) -> None:
        if state == agent.state:
            return
        if state not in TRANSITIONS[agent.state]:
            raise InvalidTransition(f"agent '{agent.id}' cannot go from {agent.state} to {state}")
        previous, agent.state = agent.state, state
        self.obs.emit("agent.state", {"agent_id": agent.id, "name": agent.name, "from": previous, "to": state,
                                      "reason": reason, "parent_id": agent.parent_id}, agent_id=agent.id)

    def terminate(self, agent: Agent, *, reason: str = "terminated") -> None:
        """End an agent: revoke its grant (and thereby its descendants') and retire it."""
        if agent.state == "terminated":
            return
        self.transition(agent, "terminated", reason=reason)
        agent.terminated_at = time.time()
        agent.current_task_id = None
        self.permissions.revoke(agent.id)
        self.registry.retire(agent)
        for listener in self._listeners:
            listener(agent)


class AgentFactory:
    def __init__(
        self,
        templates: AgentRepository,
        registry: AgentRegistry,
        lifecycle: AgentLifecycleManager,
        permissions: ToolPermissionManager,
        obs: Observability,
        *,
        base_policy: LoopPolicy,
        default_model: str,
        max_agents: int = 16,
    ):
        self.templates = templates
        self.registry = registry
        self.lifecycle = lifecycle
        self.permissions = permissions
        self.obs = obs
        self.base_policy = base_policy
        self.default_model = default_model
        self.max_agents = max_agents
        self._on_created: list = []

    def on_created(self, listener: Callable[[Agent], None]) -> None:
        """Hook for other subsystems (memory scopes) to provision per-agent resources."""
        self._on_created.append(listener)

    def _policy(self, template: AgentTemplate, base: LoopPolicy) -> LoopPolicy:
        """The template's limits, never exceeding ``base``."""
        from dataclasses import replace

        def cap(own, limit):
            return limit if own is None else min(own, limit)

        return replace(
            base, strategy=template.strategy, verify=template.verify,
            max_iterations=cap(template.max_iterations, base.max_iterations),
            max_tool_calls=cap(template.max_tool_calls, base.max_tool_calls),
            token_budget=cap(template.token_budget, base.token_budget),
            deadline_s=cap(template.deadline_s, base.deadline_s),
        )

    def create(
        self,
        template_name: str,
        *,
        parent: Optional[Agent] = None,
        granted_by: str,
        name: Optional[str] = None,
        tools: Optional[Iterable[str]] = None,
        capabilities: Optional[Iterable[str]] = None,
        policy: Optional[LoopPolicy] = None,
        ephemeral: bool = False,
        group: Optional[str] = None,
        agent_id: Optional[str] = None,
    ) -> Agent:
        """Instantiate an agent from a template with a grant derived from ``granted_by``.

        ``tools`` / ``capabilities`` narrow the template further. Capabilities
        the grantor does not hold are dropped (and reported), never granted.
        """
        if len(self.registry.live()) >= self.max_agents:
            raise BudgetExceeded(f"the mesh already runs {self.max_agents} agents (mesh.max_agents)")
        template = self.templates.get(template_name)
        agent = Agent(
            id=agent_id or new_id("agent"),
            name=name or template.role,
            template=template,
            policy=self._policy(template, policy or self.base_policy),
            model=template.model or self.default_model,
            parent_id=parent.id if parent else None,
            depth=(parent.depth + 1) if parent else 0,
            ephemeral=ephemeral,
            group=group or (parent.group if parent else None),
        )
        wanted_tools = set(template.tools) if tools is None else {t for t in tools}
        if tools is not None:
            # A caller may narrow a template to specific tools but not widen it.
            import fnmatch

            wanted_tools = {t for t in wanted_tools if any(fnmatch.fnmatchcase(t, p) or t == p for p in template.tools)}
        wanted_caps = set(template.capabilities) if capabilities is None else set(capabilities) & set(template.capabilities)
        dropped = self.permissions.missing_capabilities(granted_by, wanted_caps)
        self.permissions.derive(granted_by, agent.id, tools=wanted_tools, capabilities=wanted_caps - dropped)
        self.registry.add(agent)
        self.lifecycle.transition(agent, "idle", reason="created")
        self.obs.emit("agent.created", dict(agent.to_dict(), granted_by=granted_by, dropped_capabilities=sorted(dropped),
                                            tools=sorted(wanted_tools)), agent_id=agent.id)
        for listener in self._on_created:
            listener(agent)
        return agent
