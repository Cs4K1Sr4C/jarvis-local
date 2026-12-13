"""Tasks: one unit of work assigned to one agent, and the manager that runs them."""

import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import AsyncIterator, Iterable, Optional

from jarvis_agents.agent import Agent, AgentLifecycleManager, AgentRegistry
from jarvis_agents.control import ExecutionControl
from jarvis_agents.loop import AgentLoop, LoopEvent, LoopPolicy
from jarvis_core.db import Database
from jarvis_core.errors import JarvisError, NotFound
from jarvis_core.ids import new_id
from jarvis_core.tracing import Observability

TERMINAL = ("completed", "incomplete", "failed", "cancelled")
# How a loop's stop reason maps onto a task outcome.
_OUTCOME = {"completed": "completed", "stopped": "cancelled", "llm_error": "failed"}


@dataclass
class Task:
    id: str
    agent_id: str
    goal: str
    context: str = ""
    parent_task_id: Optional[str] = None
    retry_of: Optional[str] = None
    status: str = "pending"  # pending | running | suspended | completed | incomplete | failed | cancelled
    stop_reason: Optional[str] = None
    result: Optional[dict] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    started_at: Optional[float] = None
    ended_at: Optional[float] = None
    trace_id: Optional[str] = None
    agent_name: str = ""
    template: str = ""
    delegations: int = 0
    # Runtime-only handles (never serialised).
    control: Optional[ExecutionControl] = field(default=None, repr=False, compare=False)
    done: Optional[asyncio.Event] = field(default=None, repr=False, compare=False)
    runner: Optional[asyncio.Task] = field(default=None, repr=False, compare=False)
    messages: Optional[list] = field(default=None, repr=False, compare=False)
    policy: Optional[LoopPolicy] = field(default=None, repr=False, compare=False)

    @property
    def text(self) -> str:
        return (self.result or {}).get("text", "")

    def to_dict(self, *, with_result: bool = True) -> dict:
        data = {
            "id": self.id, "agent_id": self.agent_id, "agent_name": self.agent_name, "template": self.template,
            "goal": self.goal, "context": self.context, "parent_task_id": self.parent_task_id,
            "retry_of": self.retry_of, "status": self.status, "stop_reason": self.stop_reason, "error": self.error,
            "created_at": self.created_at, "started_at": self.started_at, "ended_at": self.ended_at,
            "trace_id": self.trace_id, "delegations": self.delegations,
            "duration_ms": round((self.ended_at - self.started_at) * 1000.0, 1) if self.started_at and self.ended_at else None,
        }
        if with_result:
            data["result"] = self.result
        else:
            result = self.result or {}
            data["summary"] = {"text": result.get("text", "")[:400], "tokens": result.get("tokens"),
                               "tool_calls": result.get("tool_calls"), "iterations": result.get("iterations")}
        return data


class TaskRepository:
    """Live tasks in memory, every task persisted for history across restarts."""

    _MIGRATIONS = [
        """
        CREATE TABLE tasks (
            id TEXT PRIMARY KEY,
            agent_id TEXT NOT NULL,
            parent_task_id TEXT,
            status TEXT NOT NULL,
            created_at REAL NOT NULL,
            record TEXT NOT NULL
        );
        CREATE INDEX tasks_created ON tasks(created_at);
        CREATE INDEX tasks_parent ON tasks(parent_task_id)
        """
    ]

    def __init__(self, db: Database, history: int = 500):
        self._db = db
        self._history = history
        self._live: "OrderedDict[str, Task]" = OrderedDict()
        db.migrate("tasks", self._MIGRATIONS)
        # Tasks that were mid-flight when the process last stopped did not finish.
        db.execute(
            "UPDATE tasks SET status = 'cancelled', record = json_set(record, '$.status', 'cancelled', "
            "'$.stop_reason', 'process_restarted') WHERE status IN ('pending', 'running', 'suspended')"
        )

    def save(self, task: Task) -> None:
        self._live[task.id] = task
        self._live.move_to_end(task.id)
        while len(self._live) > self._history:
            oldest = next(iter(self._live))
            if self._live[oldest].status not in TERMINAL:
                break
            del self._live[oldest]
        self._db.execute(
            "INSERT INTO tasks(id, agent_id, parent_task_id, status, created_at, record) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET status = excluded.status, record = excluded.record",
            (task.id, task.agent_id, task.parent_task_id, task.status, task.created_at,
             json.dumps(task.to_dict(), default=str)),
        )

    def get(self, task_id: str) -> Task:
        task = self._live.get(task_id)
        if task is None:
            raise NotFound(f"no active task '{task_id}'")
        return task

    def record(self, task_id: str) -> dict:
        """A task as a dict, whether live or only in history."""
        if task_id in self._live:
            return self._live[task_id].to_dict()
        row = self._db.query_one("SELECT record FROM tasks WHERE id = ?", (task_id,))
        if row is None:
            raise NotFound(f"no task '{task_id}'")
        return json.loads(row["record"])

    def list(self, *, limit: int = 100, agent_id: Optional[str] = None, status: Optional[Iterable[str]] = None) -> list:
        sql, params = "SELECT record FROM tasks", []
        clauses = []
        if agent_id:
            clauses.append("agent_id = ?")
            params.append(agent_id)
        if status:
            status = list(status)
            clauses.append(f"status IN ({','.join('?' * len(status))})")
            params.extend(status)
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        rows = self._db.query(sql + " ORDER BY created_at DESC LIMIT ?", params + [limit])
        return [json.loads(r["record"]) for r in rows]

    def children(self, task_id: str) -> list:
        return [t for t in self._live.values() if t.parent_task_id == task_id]

    def active(self) -> list:
        return [t for t in self._live.values() if t.status not in TERMINAL]

    def purge(self, older_than_s: float) -> int:
        return self._db.execute(
            "DELETE FROM tasks WHERE created_at < ? AND status IN ('completed','incomplete','failed','cancelled')",
            (time.time() - older_than_s,),
        )


class TaskExecutionManager:
    def __init__(self, tasks: TaskRepository, registry: AgentRegistry, lifecycle: AgentLifecycleManager,
                 loop: AgentLoop, obs: Observability):
        self.tasks = tasks
        self.registry = registry
        self.lifecycle = lifecycle
        self.loop = loop
        self.obs = obs

    # -- creation ---------------------------------------------------------
    def create(self, agent: Agent, goal: str, *, context: str = "", parent_task_id: Optional[str] = None,
               retry_of: Optional[str] = None, history: Optional[list] = None,
               policy: Optional[LoopPolicy] = None) -> Task:
        if agent.state == "terminated":
            raise JarvisError(f"agent '{agent.id}' is terminated")
        task = Task(id=new_id("task"), agent_id=agent.id, goal=goal, context=context, parent_task_id=parent_task_id,
                    retry_of=retry_of, agent_name=agent.name, template=agent.template.name)
        task.control = ExecutionControl(on_state=lambda state: self._on_control_state(task, state))
        task.done = asyncio.Event()
        task.policy = policy or agent.policy
        task.messages = self._messages(agent, goal, context, history)
        self.tasks.save(task)
        self.obs.emit("task.created", task.to_dict(with_result=False), agent_id=agent.id, task_id=task.id)
        return task

    @staticmethod
    def _messages(agent: Agent, goal: str, context: str, history: Optional[list]) -> list:
        messages = []
        if agent.template.system_prompt:
            messages.append({"role": "system", "content": agent.template.system_prompt})
        messages.extend(history or [])
        if context:
            messages.append({"role": "system", "content": "Context provided for this task:\n" + context})
        messages.append({"role": "user", "content": goal})
        return messages

    def _on_control_state(self, task: Task, state: str) -> None:
        """The loop parked or resumed at a checkpoint: reflect the real state."""
        if task.status in TERMINAL:
            return
        task.status = state
        try:
            agent = self.registry.get(task.agent_id)
            if agent.state in ("running", "suspended"):
                self.lifecycle.transition(agent, state, reason=f"task {task.id}")
        except JarvisError:
            pass
        self.tasks.save(task)
        self.obs.emit("task.state", {"task_id": task.id, "status": state}, agent_id=task.agent_id, task_id=task.id)

    # -- execution --------------------------------------------------------
    async def stream(self, task: Task) -> AsyncIterator[LoopEvent]:
        """Run ``task`` in the calling coroutine, yielding the loop's events."""
        agent = self.registry.get(task.agent_id)
        if agent.current_task_id and agent.current_task_id != task.id:
            raise JarvisError(f"agent '{agent.id}' is already working on task {agent.current_task_id}")
        agent.current_task_id = task.id
        self.lifecycle.transition(agent, "running", reason=f"task {task.id}")
        task.status, task.started_at = "running", time.time()
        final: dict = {}
        # A top-level task starts its own trace unless it is already running inside one (a workflow step).
        fresh = task.parent_task_id is None and self.obs.current_span() is None
        with self.obs.span(f"task:{agent.name}", "task", new_trace=fresh,
                           agent_id=agent.id, task_id=task.id, goal=task.goal, template=agent.template.name,
                           parent_task_id=task.parent_task_id) as scope:
            task.trace_id = scope.span.trace_id
            self.tasks.save(task)
            self.obs.emit("task.started", task.to_dict(with_result=False))
            try:
                async for event in self.loop.run(
                    task.messages, principal=agent.principal, model=agent.model, policy=task.policy,
                    control=task.control, depth=agent.depth, inbox=lambda: self._drain_mailbox(agent),
                ):
                    if event.type == "final":
                        final = event.data
                    elif event.type != "text":
                        self.obs.emit(f"task.{event.type}", event.data)
                    yield event
            except BaseException as exc:
                task.error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                self._finish(task, agent, final)
                scope.set(status=task.status, stop_reason=task.stop_reason)
                if task.status == "failed":
                    scope.fail(task.error or task.stop_reason or "failed")

    def _finish(self, task: Task, agent: Agent, final: dict) -> None:
        task.ended_at = time.time()
        task.result = final or None
        task.stop_reason = final.get("stop_reason") if final else (task.control.stop_reason and "stopped") or "aborted"
        if not final:
            task.status = "cancelled" if task.control.stopped else "failed"
        else:
            task.status = _OUTCOME.get(task.stop_reason, "incomplete")
            if task.status == "failed":
                task.error = task.error or "the language model could not be reached"
        agent.tasks_run += 1
        agent.tokens_used += final.get("tokens", 0)
        agent.tool_calls += final.get("tool_calls", 0)
        agent.last_error = task.error
        agent.current_task_id = None
        if agent.state in ("running", "suspended"):
            self.lifecycle.transition(agent, "idle", reason=f"task {task.id} {task.status}")
        self.tasks.save(task)
        self.obs.emit("task.finished", task.to_dict(with_result=False), agent_id=agent.id, task_id=task.id)
        task.done.set()

    @staticmethod
    def _drain_mailbox(agent: Agent) -> list:
        notes = []
        while agent.mailbox:
            message = agent.mailbox.popleft()
            notes.append(f"[Message from {message['from_name']} ({message['from']})]: {message['content']}")
        return notes

    def start(self, task: Task) -> Task:
        """Run ``task`` in the background."""

        async def drain() -> None:
            async for _ in self.stream(task):
                pass

        task.runner = asyncio.ensure_future(drain())
        # Outcomes are recorded on the task; retrieving the exception here only
        # prevents "never retrieved" noise for a run that was cancelled.
        task.runner.add_done_callback(lambda fut: fut.cancelled() or fut.exception())
        return task

    async def run(self, task: Task) -> Task:
        """Run ``task`` to completion and return it."""
        async for _ in self.stream(task):
            pass
        return task

    # -- control ----------------------------------------------------------
    async def wait(self, task_id: str, *, until: Iterable[str] = TERMINAL, timeout: Optional[float] = None) -> dict:
        """Wait until the task reaches one of the ``until`` states; return its record."""
        until = set(until)
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            try:
                task = self.tasks.get(task_id)
            except NotFound:
                return self.tasks.record(task_id)
            if task.status in until or task.status in TERMINAL:
                return dict(task.to_dict(), reached=task.status in until)
            remaining = None if deadline is None else deadline - time.monotonic()
            if remaining is not None and remaining <= 0:
                return dict(task.to_dict(), reached=False, timed_out=True)
            try:
                await asyncio.wait_for(task.done.wait(), min(0.05, remaining) if remaining is not None else 0.05)
            except asyncio.TimeoutError:
                pass

    def stop(self, task_id: str, *, reason: str = "stopped by operator", cascade: bool = True) -> list:
        """Stop a task and, by default, every task delegated from it. Returns the ids stopped."""
        stopped = []
        task = self.tasks.get(task_id)
        if task.status not in TERMINAL:
            task.control.stop(reason)
            stopped.append(task.id)
        if cascade:
            for child in self.tasks.children(task_id):
                stopped.extend(self.stop(child.id, reason=f"parent task stopped: {reason}"))
        return stopped

    def suspend(self, task_id: str, *, cascade: bool = True) -> list:
        affected = []
        task = self.tasks.get(task_id)
        if task.status in ("running", "pending"):
            task.control.suspend()
            affected.append(task.id)
        if cascade:
            for child in self.tasks.children(task_id):
                affected.extend(self.suspend(child.id))
        return affected

    def resume(self, task_id: str, *, cascade: bool = True) -> list:
        affected = []
        task = self.tasks.get(task_id)
        if task.status not in TERMINAL and task.control.suspend_requested:
            task.control.resume()
            affected.append(task.id)
        if cascade:
            for child in self.tasks.children(task_id):
                affected.extend(self.resume(child.id))
        return affected
