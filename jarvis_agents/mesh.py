"""The agent mesh: delegation, messaging and the hierarchy as a whole.

Safeguards against uncontrolled growth, all enforced here rather than left to
prompts:

* ``mesh.max_depth`` — how deep delegation may nest;
* ``mesh.max_children`` — live children per agent;
* ``mesh.max_agents`` — live agents in total;
* ``mesh.max_delegations_per_task`` — delegations one task may make;
* a delegation whose template and goal repeat an ancestor's is refused
  (the usual shape of a delegation loop);
* a child's budget is a fraction of its parent's and its deadline can never
  outlive the parent's.

A child's grant is derived from its parent's, so it can only narrow.
"""

import asyncio
import re
import time
from typing import Any, Optional

from jarvis_agents.agent import Agent, AgentFactory, AgentLifecycleManager, AgentRegistry
from jarvis_agents.tasks import TERMINAL, Task, TaskExecutionManager, TaskRepository
from jarvis_core.errors import BudgetExceeded, JarvisError, NotFound, PermissionDenied, ToolExecutionError
from jarvis_core.tracing import Observability
from jarvis_tools.contracts import ToolResult
from jarvis_tools.engine import ToolContext
from jarvis_tools.fusion import ResultFusionEngine
from jarvis_tools.registry import tool

_SPACE = re.compile(r"\s+")


def _normalise(goal: str) -> str:
    return _SPACE.sub(" ", goal.strip().lower())


class AgentDelegationManager:
    def __init__(self, factory: AgentFactory, registry: AgentRegistry, lifecycle: AgentLifecycleManager,
                 executor: TaskExecutionManager, tasks: TaskRepository, obs: Observability, config):
        self.factory = factory
        self.registry = registry
        self.lifecycle = lifecycle
        self.executor = executor
        self.tasks = tasks
        self.obs = obs
        self.config = config

    def _check(self, parent: Agent, parent_task: Optional[Task], template: str, goal: str) -> None:
        if not parent.template.can_delegate:
            raise PermissionDenied(f"agents of type '{parent.template.name}' may not delegate")
        if parent.depth + 1 > self.config.max_depth:
            raise BudgetExceeded(f"delegation depth limit ({self.config.max_depth}) reached")
        live_children = [c for c in parent.children if self._alive(c)]
        if len(live_children) >= self.config.max_children:
            raise BudgetExceeded(f"'{parent.name}' already has {self.config.max_children} active sub-agents")
        if parent_task is not None and parent_task.delegations >= self.config.max_delegations_per_task:
            raise BudgetExceeded(
                f"this task has used all {self.config.max_delegations_per_task} of its delegations"
            )
        # Walk up the task chain: handing an ancestor's own goal back down is a loop.
        wanted, current = _normalise(goal), parent_task
        while current is not None:
            if current.template == template and _normalise(current.goal) == wanted:
                raise PermissionDenied("this delegation repeats an ancestor task and would loop")
            try:
                current = self.tasks.get(current.parent_task_id) if current.parent_task_id else None
            except NotFound:
                current = None

    def _alive(self, agent_id: str) -> bool:
        try:
            return self.registry.get(agent_id).state != "terminated"
        except NotFound:
            return False

    async def delegate(self, parent: Agent, template: str, goal: str, *, context: str = "",
                       tools: Optional[list] = None, wait: bool = True, deadline: Optional[float] = None,
                       name: Optional[str] = None, retrying: Optional[str] = None) -> dict:
        """Create a sub-agent of ``parent`` for ``goal`` and (by default) wait for its result."""
        parent_task = None
        if parent.current_task_id:
            try:
                parent_task = self.tasks.get(parent.current_task_id)
            except NotFound:
                pass
        self._check(parent, parent_task, template, goal)

        policy = parent.policy.scaled(self.config.child_budget_fraction)
        if deadline is not None:
            from dataclasses import replace

            remaining = deadline - time.monotonic() - 0.25  # leave the parent time to use the answer
            if remaining <= 1.0:
                raise BudgetExceeded("not enough time left to delegate")
            policy = replace(policy, deadline_s=min(policy.deadline_s, remaining))

        child_template = self.factory.templates.get(template)
        capabilities = set(child_template.capabilities)
        if parent.depth + 1 >= self.config.max_depth:
            capabilities.discard("delegate")  # leaves of the hierarchy cannot delegate further
        child = self.factory.create(template, parent=parent, granted_by=parent.id, name=name, tools=tools,
                                    capabilities=capabilities, policy=policy, ephemeral=True)
        task = self.executor.create(child, goal, context=context, retry_of=retrying,
                                    parent_task_id=parent_task.id if parent_task else None)
        if parent_task is not None:
            parent_task.delegations += 1
        self.obs.emit("agent.delegated", {
            "from": parent.id, "from_name": parent.name, "to": child.id, "to_name": child.name,
            "template": template, "task_id": task.id, "parent_task_id": task.parent_task_id, "goal": goal,
        }, agent_id=parent.id, task_id=task.parent_task_id)

        if not wait:
            self.executor.start(task)
            task.runner.add_done_callback(lambda _: self.lifecycle.terminate(child, reason="task finished"))
            return {"agent_id": child.id, "task_id": task.id, "status": "running"}
        try:
            await self.executor.run(task)
        except asyncio.CancelledError:
            task.control.stop("the delegating call was cancelled")
            raise
        finally:
            self.lifecycle.terminate(child, reason="task finished")
        return self.summary(task)

    @staticmethod
    def summary(task: Task, max_chars: int = 4000) -> dict:
        result = task.result or {}
        text = result.get("text", "")
        return {
            "agent_id": task.agent_id, "agent": task.agent_name, "task_id": task.id, "status": task.status,
            "stop_reason": task.stop_reason, "result": text[:max_chars] + ("…" if len(text) > max_chars else ""),
            "tokens": result.get("tokens", 0), "tool_calls": result.get("tool_calls", 0),
            "verified": result.get("verified"), "error": task.error,
        }


class AgentMeshManager:
    """Facade over the mesh: spawn, assign, message, terminate, inspect, aggregate."""

    def __init__(self, registry: AgentRegistry, factory: AgentFactory, lifecycle: AgentLifecycleManager,
                 executor: TaskExecutionManager, tasks: TaskRepository, delegation: AgentDelegationManager,
                 fusion: ResultFusionEngine, obs: Observability, *, operator: str = "operator"):
        self.registry = registry
        self.factory = factory
        self.lifecycle = lifecycle
        self.executor = executor
        self.tasks = tasks
        self.delegation = delegation
        self.fusion = fusion
        self.obs = obs
        self.operator = operator

    # -- agents -----------------------------------------------------------
    def adopt_root(self, agent_id: str, template, *, name: str, policy=None, model=None) -> Agent:
        """Register an agent whose grant already exists (the root assistant)."""
        agent = Agent(id=agent_id, name=name, template=template, policy=policy or self.factory.base_policy,
                      model=model or self.factory.default_model)
        self.registry.add(agent)
        self.lifecycle.transition(agent, "idle", reason="adopted")
        return agent

    def spawn(self, template: str, *, by: str, parent_id: Optional[str] = None, name: Optional[str] = None,
              group: Optional[str] = None, tools: Optional[list] = None) -> Agent:
        """Create a persistent agent. Only the operator may add agents to the mesh directly."""
        if not self.factory.permissions.is_admin(by):
            raise PermissionDenied("only the operator may spawn persistent agents; agents delegate instead")
        parent = self.registry.get(parent_id) if parent_id else None
        if parent is not None and parent.state == "terminated":
            raise JarvisError(f"agent '{parent_id}' is terminated")
        return self.factory.create(template, parent=parent, granted_by=parent.id if parent else by,
                                   name=name, group=group, tools=tools)

    def assign(self, agent_id: str, goal: str, *, by: str, context: str = "", parent_task_id: Optional[str] = None,
               retry_of: Optional[str] = None) -> Task:
        """Give an idle agent a task and start it in the background."""
        agent = self.registry.get(agent_id)
        self.authorise(by, agent_id)
        if agent.current_task_id:
            raise JarvisError(f"agent '{agent.name}' is busy with task {agent.current_task_id}")
        task = self.executor.create(agent, goal, context=context, parent_task_id=parent_task_id, retry_of=retry_of)
        return self.executor.start(task)

    def terminate(self, agent_id: str, *, by: str, reason: str = "terminated by operator") -> list:
        """Stop an agent's work and remove it and its descendants from the mesh."""
        self.authorise(by, agent_id)
        agent = self.registry.get(agent_id)
        doomed = list(reversed(self.registry.descendants(agent_id))) + [agent]
        for member in doomed:
            if member.current_task_id:
                try:
                    self.executor.stop(member.current_task_id, reason=reason, cascade=False)
                except NotFound:
                    pass
            self.lifecycle.terminate(member, reason=reason)
        return [m.id for m in doomed]

    def authorise(self, by: str, agent_id: str) -> None:
        """The operator may control any agent; an agent only itself and its descendants."""
        if self.factory.permissions.is_admin(by) or by == agent_id or self.registry.is_ancestor(by, agent_id):
            return
        raise PermissionDenied(f"'{by}' may not control agent '{agent_id}'")

    # -- messaging --------------------------------------------------------
    def send(self, sender_id: str, recipient_id: str, content: str) -> dict:
        """Deliver a message to an agent's mailbox; it is read at the agent's next model turn."""
        recipient = self.registry.get(recipient_id)
        if recipient.state == "terminated":
            raise JarvisError(f"agent '{recipient_id}' is terminated")
        sender_name = "operator"
        if not self.factory.permissions.is_admin(sender_id):
            sender = self.registry.get(sender_id)
            sender_name = sender.name
            related = (
                recipient.parent_id == sender.id or sender.parent_id == recipient.id
                or (sender.parent_id is not None and sender.parent_id == recipient.parent_id)
                or (sender.group is not None and sender.group == recipient.group)
            )
            if not related:
                raise PermissionDenied("agents may only message their parent, children, siblings or team")
        message = {"from": sender_id, "from_name": sender_name, "content": content[:4000], "ts": time.time()}
        recipient.mailbox.append(message)
        self.obs.emit("agent.message", {"from": sender_id, "from_name": sender_name, "to": recipient_id,
                                        "to_name": recipient.name, "content": content[:400]}, agent_id=sender_id)
        return {"delivered": True, "to": recipient_id, "queued": len(recipient.mailbox)}

    # -- inspection -------------------------------------------------------
    def tree(self, *, include_terminated: bool = False) -> list:
        agents = self.registry.all() if include_terminated else self.registry.live()
        nodes = {a.id: dict(a.to_dict(), children=[]) for a in agents}
        roots = []
        for agent in agents:
            parent = nodes.get(agent.parent_id) if agent.parent_id else None
            (parent["children"] if parent else roots).append(nodes[agent.id])
        return roots

    def snapshot(self) -> dict:
        live = self.registry.live()
        active = self.tasks.active()
        states: dict = {}
        for agent in live:
            states[agent.state] = states.get(agent.state, 0) + 1
        return {
            "agents": [a.to_dict() for a in live], "tree": self.tree(),
            "active_tasks": [t.to_dict(with_result=False) for t in active],
            "counts": {"agents": len(live), "by_state": states, "active_tasks": len(active),
                       "max_agents": self.factory.max_agents},
        }

    def aggregate(self, task_id: str) -> dict:
        """A task's result together with everything delegated beneath it, fused into one summary."""
        root = self.tasks.record(task_id)
        children = [self.aggregate(child.id) for child in self.tasks.children(task_id)]
        flat = [root] + [node for child in children for node in [child["task"]] + child["descendants"]]
        results = [
            ToolResult(t["id"], t["agent_name"] or t["agent_id"], "ok" if t["status"] == "completed" else "error",
                       (t.get("result") or {}).get("text") or None,
                       error=None if t["status"] == "completed" else {"code": t["status"], "message": t.get("error") or t["status"]},
                       provenance={"task_id": t["id"], "agent_id": t["agent_id"], "trace_id": t.get("trace_id")})
            for t in flat
        ]
        fused = self.fusion.fuse(results, query=root["goal"])
        return {"task": root, "children": children, "descendants": flat[1:],
                "totals": {"tasks": len(flat), "tokens": sum((t.get("result") or {}).get("tokens", 0) for t in flat),
                           "tool_calls": sum((t.get("result") or {}).get("tool_calls", 0) for t in flat),
                           "failed": sum(1 for t in flat if t["status"] in ("failed", "cancelled"))},
                "fused": fused.to_dict()}

    # -- agent-facing tools ----------------------------------------------
    def agent_tools(self, *, delegate_timeout_s: float) -> list:
        mesh = self

        def caller(ctx: ToolContext) -> Agent:
            try:
                return mesh.registry.get(ctx.principal)
            except NotFound:
                raise PermissionDenied("only agents in the mesh can use this tool") from None

        @tool(
            "delegate_task",
            "Hand a self-contained subtask to a specialist sub-agent and get its result. Issue several "
            "independent delegations in the same turn to run them in parallel. Roles: planner, researcher, "
            "analyst, coder, validator, executor, monitor (or a custom template name).",
            {"type": "object", "required": ["role", "goal"], "properties": {
                "role": {"type": "string", "description": "Agent template to instantiate."},
                "goal": {"type": "string", "minLength": 4, "description": "What the sub-agent must accomplish."},
                "context": {"type": "string", "description": "Facts the sub-agent needs; it sees nothing else.", "default": ""},
                "tools": {"type": "array", "items": {"type": "string"},
                          "description": "Optional: restrict the sub-agent to these tools."},
                "wait": {"type": "boolean", "default": True,
                         "description": "false returns a task id at once; read it later with get_task_result."}}},
            side_effects="external", capabilities={"delegate"}, requires_approval=False, idempotent=False,
            timeout_s=delegate_timeout_s, max_concurrency=self.delegation.config.max_children, source="mesh",
            orchestrates=True,
        )
        async def delegate_task(ctx: ToolContext, role: str, goal: str, context: str = "",
                                tools: Optional[list] = None, wait: bool = True) -> dict:
            if ctx.dry_run:
                return {"simulated": True, "role": role, "goal": goal}
            return await mesh.delegation.delegate(caller(ctx), role, goal, context=context, tools=tools,
                                                  wait=wait, deadline=ctx.deadline)

        @tool(
            "message_agent",
            "Send a short message to your parent, one of your sub-agents, or a teammate. It is delivered "
            "before that agent's next step — use it to give corrections or share a finding.",
            {"type": "object", "required": ["agent_id", "content"], "properties": {
                "agent_id": {"type": "string"}, "content": {"type": "string", "minLength": 1, "maxLength": 4000}}},
            side_effects="external", capabilities={"delegate"}, requires_approval=False, idempotent=False, source="mesh",
        )
        def message_agent(ctx: ToolContext, agent_id: str, content: str) -> dict:
            return mesh.send(caller(ctx).id, agent_id, content)

        @tool(
            "get_task_result",
            "Read the status and result of a task you delegated (optionally waiting for it to finish).",
            {"type": "object", "required": ["task_id"], "properties": {
                "task_id": {"type": "string"}, "wait_s": {"type": "number", "minimum": 0, "maximum": 120, "default": 0}}},
            side_effects="read", capabilities={"tasks.read"}, source="mesh", timeout_s=130.0,
        )
        async def get_task_result(ctx: ToolContext, task_id: str, wait_s: float = 0) -> dict:
            record = mesh.tasks.record(task_id)
            me = caller(ctx)
            if record["agent_id"] != me.id and not mesh.registry.is_ancestor(me.id, record["agent_id"]):
                raise PermissionDenied("that task does not belong to you or your sub-agents")
            if wait_s and record["status"] not in TERMINAL:
                record = await mesh.executor.wait(task_id, timeout=wait_s)
            result = record.get("result") or {}
            return {"task_id": task_id, "status": record["status"], "stop_reason": record.get("stop_reason"),
                    "result": (result.get("text") or "")[:4000], "error": record.get("error")}

        return [delegate_task, message_agent, get_task_result]
