"""Declarative workflows: a saved graph of tool and agent steps.

A workflow is data, not code. Running one translates its steps into
:class:`ToolCall` objects and hands them to the same
:class:`ParallelExecutionScheduler` every other batch uses — so dependency
ordering, parallelism, cancellation and deadlines behave identically, and
tool steps go through the one :class:`ToolExecutionEngine` (permissions,
approval, tracing included).

Step forms::

    {"id": "w", "tool": "get_weather_report", "args": {"city": "{{inputs.city}}"}}
    {"id": "s", "agent": "analyst", "goal": "Summarise: {{w}}", "depends_on": ["w"]}
"""

import asyncio
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Optional

from jarvis_core.db import Database
from jarvis_core.errors import JarvisError, NotFound, PermissionDenied, SchemaValidationError
from jarvis_core.ids import new_id
from jarvis_core.schema import check_schema, validate
from jarvis_core.tracing import Observability
from jarvis_tools.contracts import ToolCall, ToolResult
from jarvis_tools.engine import ToolExecutionEngine
from jarvis_tools.scheduler import build_graph, execution_levels, find_refs, resolve_refs

WORKFLOW_SCHEMA = {
    "type": "object",
    "required": ["name", "steps"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,47}$"},
        "description": {"type": "string", "maxLength": 400, "default": ""},
        "inputs": {"type": "object", "default": {"type": "object", "properties": {}}},
        "deadline_s": {"type": "number", "minimum": 1, "maximum": 3600, "default": 300},
        "steps": {
            "type": "array", "minItems": 1, "maxItems": 40,
            "items": {
                "type": "object", "required": ["id"], "additionalProperties": False,
                "properties": {
                    "id": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,31}$"},
                    "tool": {"type": "string"},
                    "args": {"type": "object", "default": {}},
                    "agent": {"type": "string"},
                    "goal": {"type": "string"},
                    "context": {"type": "string", "default": ""},
                    "depends_on": {"type": "array", "items": {"type": "string"}, "default": []},
                    "priority": {"type": "integer", "default": 0},
                },
            },
        },
    },
}
TERMINAL = ("completed", "failed", "cancelled")
_AGENT_STEP = "agent:"  # ToolCall.name prefix marking an agent step


class WorkflowRepository:
    _MIGRATIONS = [
        """
        CREATE TABLE workflows (name TEXT PRIMARY KEY, definition TEXT NOT NULL, version INTEGER NOT NULL,
                                created_by TEXT NOT NULL, updated_at REAL NOT NULL);
        CREATE TABLE workflow_runs (id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL,
                                    started_at REAL NOT NULL, record TEXT NOT NULL);
        CREATE INDEX workflow_runs_started ON workflow_runs(started_at)
        """
    ]

    def __init__(self, db: Database):
        self._db = db
        db.migrate("workflows", self._MIGRATIONS)
        db.execute(
            "UPDATE workflow_runs SET status = 'cancelled', record = json_set(record, '$.status', 'cancelled', "
            "'$.error', 'process restarted') WHERE status IN ('running', 'suspended')"
        )

    def save(self, definition: dict, *, created_by: str) -> dict:
        data = validate(definition, WORKFLOW_SCHEMA, path="workflow")
        check_schema(data["inputs"])
        ids = [s["id"] for s in data["steps"]]
        if len(set(ids)) != len(ids):
            raise SchemaValidationError("workflow.steps: step ids must be unique")
        if "inputs" in ids:
            raise SchemaValidationError("workflow.steps: 'inputs' is reserved")
        for step in data["steps"]:
            if ("tool" in step) == ("agent" in step):
                raise SchemaValidationError(f"workflow.steps[{step['id']}]: give exactly one of 'tool' or 'agent'")
            if "agent" in step and not step.get("goal"):
                raise SchemaValidationError(f"workflow.steps[{step['id']}]: an agent step needs a 'goal'")
        execution_levels(build_graph(_calls(data)))  # rejects unknown dependencies and cycles
        row = self._db.query_one("SELECT version FROM workflows WHERE name = ?", (data["name"],))
        version = (row["version"] + 1) if row else 1
        self._db.execute(
            "INSERT INTO workflows(name, definition, version, created_by, updated_at) VALUES (?,?,?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET definition = excluded.definition, version = excluded.version, "
            "created_by = excluded.created_by, updated_at = excluded.updated_at",
            (data["name"], json.dumps(data, sort_keys=True), version, created_by, time.time()),
        )
        return self.get(data["name"])

    def get(self, name: str) -> dict:
        row = self._db.query_one("SELECT * FROM workflows WHERE name = ?", (name,))
        if row is None:
            raise NotFound(f"no workflow named '{name}'")
        definition = json.loads(row["definition"])
        levels = execution_levels(build_graph(_calls(definition)))
        return {"name": name, "version": row["version"], "created_by": row["created_by"],
                "updated_at": row["updated_at"], "definition": definition, "levels": levels}

    def list(self) -> list:
        return [self.get(r["name"]) for r in self._db.query("SELECT name FROM workflows ORDER BY name")]

    def delete(self, name: str) -> None:
        if not self._db.execute("DELETE FROM workflows WHERE name = ?", (name,)):
            raise NotFound(f"no workflow named '{name}'")

    # -- runs -------------------------------------------------------------
    def save_run(self, record: dict) -> None:
        self._db.execute(
            "INSERT INTO workflow_runs(id, name, status, started_at, record) VALUES (?,?,?,?,?) "
            "ON CONFLICT(id) DO UPDATE SET status = excluded.status, record = excluded.record",
            (record["id"], record["name"], record["status"], record["started_at"], json.dumps(record, default=str)),
        )

    def run_record(self, run_id: str) -> dict:
        row = self._db.query_one("SELECT record FROM workflow_runs WHERE id = ?", (run_id,))
        if row is None:
            raise NotFound(f"no workflow run '{run_id}'")
        return json.loads(row["record"])

    def runs(self, limit: int = 50, name: Optional[str] = None) -> list:
        sql, params = "SELECT record FROM workflow_runs", []
        if name:
            sql, params = sql + " WHERE name = ?", [name]
        return [json.loads(r["record"]) for r in self._db.query(sql + " ORDER BY started_at DESC LIMIT ?", params + [limit])]


def _calls(definition: dict, inputs: Optional[dict] = None, group: Optional[str] = None) -> list:
    """Translate steps into scheduler calls, substituting ``inputs`` references first.

    With ``inputs=None`` only the graph is built (validation, display).
    """
    calls = []
    for step in definition["steps"]:
        if "tool" in step:
            name, args = step["tool"], step.get("args", {})
        else:
            name = _AGENT_STEP + step["agent"]
            args = {"goal": step["goal"], "context": step.get("context", "")}
        refs = find_refs(args) - {"inputs"}
        if inputs is not None:
            args = resolve_refs(args, {"inputs": inputs}, strict=False)
        else:
            args = {}
        depends = tuple(dict.fromkeys(list(step.get("depends_on", [])) + sorted(refs)))
        calls.append(ToolCall(step["id"], name, args, depends, step.get("priority", 0), group))
    return calls


@dataclass
class WorkflowRun:
    id: str
    name: str
    version: int
    by: str
    principal: str
    inputs: dict
    dry_run: bool = False
    status: str = "running"  # running | suspended | completed | failed | cancelled
    steps: dict = field(default_factory=dict)  # step id → {status, kind, target, duration_ms, error, task_id}
    outputs: dict = field(default_factory=dict)
    error: Optional[str] = None
    started_at: float = field(default_factory=time.time)
    ended_at: Optional[float] = None
    trace_id: Optional[str] = None
    retry_of: Optional[str] = None
    cancel: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    gate: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    done: asyncio.Event = field(default_factory=asyncio.Event, repr=False)
    runner: Optional[asyncio.Task] = field(default=None, repr=False)
    task_ids: set = field(default_factory=set, repr=False)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "version": self.version, "by": self.by, "principal": self.principal,
                "inputs": self.inputs, "dry_run": self.dry_run, "status": self.status, "steps": self.steps,
                "outputs": self.outputs, "error": self.error, "started_at": self.started_at, "ended_at": self.ended_at,
                "trace_id": self.trace_id, "retry_of": self.retry_of}


class WorkflowExecutionEngine:
    """Runs saved workflows. ``mesh`` is attached by the runtime to enable agent steps."""

    CAPABILITY = "workflows.run"

    def __init__(self, repository: WorkflowRepository, engine: ToolExecutionEngine, obs: Observability, *,
                 history: int = 100):
        self.repository = repository
        self.engine = engine
        self.obs = obs
        self.mesh = None
        self._runs: "OrderedDict[str, WorkflowRun]" = OrderedDict()
        self._history = history

    # -- starting ---------------------------------------------------------
    def _prepare(self, name: str, inputs: Optional[dict], by: str, dry_run: bool, retry_of: Optional[str]) -> tuple:
        permissions = self.engine.permissions
        if not permissions.is_admin(by) and permissions.missing_capabilities(by, {self.CAPABILITY}):
            raise PermissionDenied(f"'{by}' may not run workflows (needs capability '{self.CAPABILITY}')")
        saved = self.repository.get(name)
        definition = saved["definition"]
        inputs = validate(inputs or {}, definition["inputs"], path="inputs")
        run = WorkflowRun(new_id("wfrun"), name, saved["version"], by, by, inputs, dry_run=dry_run, retry_of=retry_of)
        run.gate.set()
        for step in definition["steps"]:
            run.steps[step["id"]] = {"status": "pending", "kind": "tool" if "tool" in step else "agent",
                                     "target": step.get("tool") or step.get("agent"), "duration_ms": None,
                                     "error": None, "task_id": None, "call_id": None}
        self._runs[run.id] = run
        while len(self._runs) > self._history:
            oldest = next(iter(self._runs))
            if self._runs[oldest].status not in TERMINAL:
                break
            del self._runs[oldest]
        return run, definition

    def start(self, name: str, inputs: Optional[dict] = None, *, by: str, dry_run: bool = False,
              retry_of: Optional[str] = None) -> WorkflowRun:
        """Start a run in the background and return its handle."""
        run, definition = self._prepare(name, inputs, by, dry_run, retry_of)
        run.runner = asyncio.ensure_future(self._execute(run, definition))
        run.runner.add_done_callback(lambda fut: fut.cancelled() or fut.exception())
        return run

    async def run(self, name: str, inputs: Optional[dict] = None, *, by: str, dry_run: bool = False) -> dict:
        run, definition = self._prepare(name, inputs, by, dry_run, None)
        await self._execute(run, definition)
        return run.to_dict()

    # -- execution --------------------------------------------------------
    async def _step(self, run: WorkflowRun, call: ToolCall) -> ToolResult:
        await run.gate.wait()  # a suspended run starts no new step
        state = run.steps[call.id]
        state["status"] = "running"
        self._announce(run, call.id)
        if call.name.startswith(_AGENT_STEP):
            return await self._agent_step(run, call)
        # Invocation ids are global, step ids are not: run under a unique id and
        # hand the scheduler a result keyed by the step.
        invocation_id = f"{run.id}:{call.id}"
        state["call_id"] = invocation_id
        result = await self.engine.execute(ToolCall(invocation_id, call.name, call.args, group=run.id),
                                           run.principal, dry_run=run.dry_run)
        return replace(result, call_id=call.id)

    async def _agent_step(self, run: WorkflowRun, call: ToolCall) -> ToolResult:
        started = time.time()
        result = ToolResult(call.id, call.name, "ok", started=started, provenance=self.obs.provenance())
        template = call.name[len(_AGENT_STEP):]
        if run.dry_run:
            result.output = {"simulated": True, "agent": template, "goal": call.args["goal"]}
        elif self.mesh is None:
            result.status, result.error = "error", {"code": "unavailable", "message": "agent steps need the agent mesh"}
        else:
            mesh, agent = self.mesh, None
            try:
                # The step's agent holds a grant derived from whoever started the run.
                agent = mesh.factory.create(template, granted_by=run.principal, ephemeral=True, group=f"workflow:{run.id}")
                task = mesh.executor.create(agent, call.args["goal"], context=call.args.get("context", ""))
                run.steps[call.id]["task_id"] = task.id
                run.task_ids.add(task.id)
                try:
                    await mesh.executor.run(task)
                except asyncio.CancelledError:
                    task.control.stop("workflow stopped")
                    raise
                summary = mesh.delegation.summary(task)
                result.output = summary
                if task.status != "completed":
                    result.status = "error"
                    result.error = {"code": task.status, "message": task.error or f"agent step ended: {task.stop_reason}"}
            except JarvisError as exc:
                result.status, result.error = "error", exc.to_dict()
            finally:
                if agent is not None:
                    mesh.lifecycle.terminate(agent, reason="workflow step finished")
        result.ended = time.time()
        return result

    async def _execute(self, run: WorkflowRun, definition: dict) -> None:
        deadline = time.monotonic() + definition["deadline_s"]
        with self.obs.span(f"workflow:{run.name}", "workflow", new_trace=True, run_id=run.id, by=run.by,
                           dry_run=run.dry_run) as scope:
            run.trace_id = scope.span.trace_id
            self.repository.save_run(run.to_dict())
            self.obs.emit("workflow.started", run.to_dict())
            try:
                async for result in self.engine.scheduler.run(
                    _calls(definition, run.inputs, run.id), lambda call: self._step(run, call),
                    limits=self.engine._limits, cancel=run.cancel, deadline=deadline, lenient_refs=run.dry_run,
                ):
                    step_id = result.call_id
                    state = run.steps[step_id]
                    state.update(status=result.status, duration_ms=result.duration_ms,
                                 error=(result.error or {}).get("message"))
                    if result.ok:
                        run.outputs[step_id] = result.output
                    self._announce(run, step_id)
            except BaseException as exc:
                run.error = f"{type(exc).__name__}: {exc}"
                raise
            finally:
                statuses = {s["status"] for s in run.steps.values()}
                if run.cancel.is_set() or "cancelled" in statuses:
                    run.status = "cancelled"
                elif run.error or statuses - {"ok"}:
                    run.status = "failed"
                    failed = sorted(k for k, s in run.steps.items() if s["status"] != "ok")
                    run.error = run.error or f"steps did not succeed: {', '.join(failed)}"
                else:
                    run.status = "completed"
                run.ended_at = time.time()
                scope.set(status=run.status)
                if run.status == "failed":
                    scope.fail(run.error)
                self.repository.save_run(run.to_dict())
                self.obs.emit("workflow.finished", run.to_dict())
                run.done.set()

    def _announce(self, run: WorkflowRun, step_id: str) -> None:
        self.obs.emit("workflow.step", dict(run.steps[step_id], run_id=run.id, workflow=run.name, step=step_id))

    # -- control & inspection --------------------------------------------
    def get(self, run_id: str) -> WorkflowRun:
        run = self._runs.get(run_id)
        if run is None:
            raise NotFound(f"no active workflow run '{run_id}'")
        return run

    def record(self, run_id: str) -> dict:
        return self._runs[run_id].to_dict() if run_id in self._runs else self.repository.run_record(run_id)

    def active(self) -> list:
        return [r for r in self._runs.values() if r.status not in TERMINAL]

    def stop(self, run_id: str) -> bool:
        run = self.get(run_id)
        if run.status in TERMINAL:
            return False
        run.cancel.set()
        run.gate.set()
        return True

    def suspend(self, run_id: str) -> bool:
        """Hold the run: no new step starts and running agent steps park at their next checkpoint."""
        run = self.get(run_id)
        if run.status != "running":
            return False
        run.gate.clear()
        run.status = "suspended"
        self._each_task(run, "suspend")
        self.obs.emit("workflow.state", {"run_id": run.id, "status": run.status})
        return True

    def resume(self, run_id: str) -> bool:
        run = self.get(run_id)
        if run.status != "suspended":
            return False
        run.status = "running"
        run.gate.set()
        self._each_task(run, "resume")
        self.obs.emit("workflow.state", {"run_id": run.id, "status": run.status})
        return True

    def _each_task(self, run: WorkflowRun, action: str) -> None:
        if self.mesh is None:
            return
        for task_id in run.task_ids:
            try:
                getattr(self.mesh.executor, action)(task_id)
            except NotFound:
                pass

    async def wait(self, run_id: str, timeout: Optional[float] = None) -> dict:
        run = self._runs.get(run_id)
        if run is None:
            return self.repository.run_record(run_id)
        try:
            await asyncio.wait_for(run.done.wait(), timeout)
            return dict(run.to_dict(), reached=True)
        except asyncio.TimeoutError:
            return dict(run.to_dict(), reached=False, timed_out=True)
