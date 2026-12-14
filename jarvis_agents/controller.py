"""Supervision: one entry point for every operational control.

``MeshController.act(action, target, by=...)`` applies an action to a target
at one of eight levels. Each (level, action) pair listed in :data:`CONTROLS`
is backed by a real mechanism — cooperative checkpoints for suspend/resume,
task cancellation for stop, a new execution for retry — and anything not in
the table is refused rather than faked, so a user interface can ask
:meth:`MeshController.controls` which buttons to show.

Levels: ``mesh`` · ``agent`` · ``group`` · ``task`` (delegated or assigned) ·
``process`` (a workflow run) · ``invocation`` (one tool call) · ``mcp`` (a
server, or one MCP tool call) · ``result`` (an intermediate result).

Authorisation: the operator may act on anything. An agent may act only on
itself and its descendants (and their tasks and tool calls). Everything an
action returns is operational data — states, timings, counts, outputs — not
model reasoning.
"""

import asyncio
from typing import Any, AsyncIterator, Optional

from jarvis_agents.mesh import AgentMeshManager
from jarvis_agents.tasks import TERMINAL
from jarvis_agents.workflows import WorkflowExecutionEngine
from jarvis_core.errors import JarvisError, NotFound, PermissionDenied, SchemaValidationError
from jarvis_core.ids import new_id
from jarvis_core.tracing import Observability
from jarvis_tools.contracts import ToolCall, ToolResult
from jarvis_tools.engine import ToolExecutionEngine

ACTIONS = ("observe", "watch", "wait", "stop", "suspend", "resume", "retry", "analyze", "fuse", "pipe", "distill")
_READ = ("observe", "watch", "analyze")
CONTROLS = {
    "mesh": _READ + ("stop", "suspend", "resume"),
    "agent": _READ + ("wait", "stop", "suspend", "resume", "retry"),
    "group": _READ + ("wait", "stop", "suspend", "resume", "fuse"),
    "task": _READ + ("wait", "stop", "suspend", "resume", "retry", "fuse", "pipe", "distill"),
    "process": _READ + ("wait", "stop", "suspend", "resume", "retry", "fuse"),
    # A tool call that has started cannot be paused without leaving a side
    # effect half-done, so suspend/resume do not exist at this level.
    "invocation": _READ + ("wait", "stop", "retry", "pipe", "distill"),
    "mcp": _READ + ("wait", "stop", "retry", "pipe", "distill"),
    "result": ("observe", "analyze", "fuse", "pipe", "distill"),
}


class UnsupportedControl(JarvisError):
    code = "unsupported_control"


class MeshController:
    def __init__(self, mesh: AgentMeshManager, engine: ToolExecutionEngine, workflows: WorkflowExecutionEngine,
                 obs: Observability, *, mcp=None):
        self.mesh = mesh
        self.engine = engine
        self.workflows = workflows
        self.obs = obs
        self.mcp = mcp
        self.tasks = mesh.tasks
        self.executor = mesh.executor
        self.registry = mesh.registry
        self.fusion = mesh.fusion

    @staticmethod
    def controls(level: Optional[str] = None):
        return CONTROLS if level is None else CONTROLS[level]

    # -- entry point ------------------------------------------------------
    async def act(self, action: str, target: dict, *, by: str, **params: Any) -> dict:
        level, target_id = target.get("level"), target.get("id")
        if level not in CONTROLS:
            raise SchemaValidationError(f"unknown level '{level}' (one of {', '.join(CONTROLS)})")
        if action not in ACTIONS:
            raise SchemaValidationError(f"unknown action '{action}' (one of {', '.join(ACTIONS)})")
        if action not in CONTROLS[level]:
            raise UnsupportedControl(f"'{action}' is not available at the {level} level")
        if level != "mesh" and not target_id:
            raise SchemaValidationError(f"a {level} target needs an id")
        self._authorise(by, level, target_id)
        outcome = await getattr(self, f"_{action}")(level, target_id, by, params)
        if action not in ("observe", "watch", "analyze", "wait"):
            self.obs.emit("control.action", {"action": action, "level": level, "id": target_id, "by": by,
                                             "affected": outcome.get("affected")})
        return dict(outcome, action=action, level=level, id=target_id)

    # -- authorisation ----------------------------------------------------
    def _is_admin(self, by: str) -> bool:
        return self.engine.permissions.is_admin(by)

    def _owns(self, by: str, agent_id: str) -> bool:
        return by == agent_id or self.registry.is_ancestor(by, agent_id)

    def _authorise(self, by: str, level: str, target_id: Optional[str]) -> None:
        if self._is_admin(by):
            return
        owner = None
        if level == "agent":
            owner = target_id
        elif level == "task" or (level == "result" and target_id.startswith("task")):
            owner = self.tasks.record(target_id)["agent_id"]
        elif level in ("invocation", "result") or (level == "mcp" and self._is_call(target_id)):
            owner = self.engine.invocation(target_id)["principal"]
        if owner is None or not self._owns(by, owner):
            raise PermissionDenied(f"'{by}' may not control {level} {target_id or ''}".rstrip())

    def _is_call(self, target_id: str) -> bool:
        try:
            self.engine.invocation(target_id)
            return True
        except NotFound:
            return False

    # -- target resolution ------------------------------------------------
    def _task_ids(self, level: str, target_id: Optional[str]) -> list:
        """Ids of the live tasks a control at this level applies to."""
        if level == "task":
            return [target_id]
        if level == "mesh":
            roots = [t for t in self.tasks.active() if t.parent_task_id is None]
            return [t.id for t in roots]
        agents = [self.registry.get(target_id)] if level == "agent" else self.registry.group(target_id)
        if level == "group" and not agents:
            raise NotFound(f"no agents in group '{target_id}'")
        return [a.current_task_id for a in agents if a.current_task_id]

    def _result_text(self, level: str, target_id: str) -> tuple:
        """(text, provenance) of the result a target produced."""
        if level == "task" or (level == "result" and target_id.startswith("task")):
            record = self.tasks.record(target_id)
            return (record.get("result") or {}).get("text", ""), {"task_id": target_id, "agent_id": record["agent_id"],
                                                                  "trace_id": record.get("trace_id")}
        record = self.engine.invocation(target_id)
        result = record.get("result")
        if result is None:
            raise JarvisError(f"invocation '{target_id}' has not finished")
        return ToolResult(target_id, result["name"], result["status"], result.get("output"), result.get("error")).text(), \
            dict(record.get("provenance") or {}, call_id=target_id)

    def _as_results(self, ids: list) -> list:
        results = []
        for item in ids:
            if item.startswith("task"):
                record = self.tasks.record(item)
                ok = record["status"] == "completed"
                results.append(ToolResult(
                    item, record.get("agent_name") or record["agent_id"], "ok" if ok else "error",
                    (record.get("result") or {}).get("text") or None,
                    error=None if ok else {"code": record["status"], "message": record.get("error") or record["status"]},
                    provenance={"task_id": item, "agent_id": record["agent_id"], "trace_id": record.get("trace_id")}))
            else:
                record = self.engine.invocation(item)
                result = record.get("result") or {"name": record["call"]["name"], "status": "running"}
                results.append(ToolResult(item, result["name"], result["status"], result.get("output"), result.get("error"),
                                          provenance=dict(record.get("provenance") or {})))
        return results

    # -- observe / watch / wait ------------------------------------------
    async def _observe(self, level, target_id, by, params) -> dict:
        if level == "mesh":
            return dict(self.mesh.snapshot(), running_invocations=self.engine.running(),
                        workflows=[r.to_dict() for r in self.workflows.active()])
        if level == "agent":
            agent = self.registry.get(target_id)
            task = self.tasks.record(agent.current_task_id) if agent.current_task_id else None
            return {"agent": agent.to_dict(), "current_task": task,
                    "grant": (lambda g: g.to_dict() if g else None)(self.engine.permissions.get(target_id)),
                    "recent_tasks": [dict(t, result=None) for t in self.tasks.list(limit=10, agent_id=target_id)]}
        if level == "group":
            agents = self.registry.group(target_id)
            return {"group": target_id, "agents": [a.to_dict() for a in agents],
                    "active_tasks": [self.tasks.record(a.current_task_id) for a in agents if a.current_task_id]}
        if level == "task":
            record = self.tasks.record(target_id)
            children = [t.to_dict(with_result=False) for t in self.tasks.children(target_id)]
            return {"task": record, "children": children,
                    "trace": self.obs.traces.tree(record["trace_id"]) if params.get("trace") and record.get("trace_id") else None}
        if level == "process":
            return {"run": self.workflows.record(target_id)}
        if level == "mcp" and not self._is_call(target_id):
            if self.mcp is None:
                raise NotFound("MCP is not configured")
            return {"server": self.mcp.describe(target_id)}
        if level == "result":
            text, provenance = self._result_text(level, target_id)
            return {"text": text, "chars": len(text), "provenance": provenance}
        return {"invocation": dict(self.engine.invocation(target_id), call_id=target_id)}

    def _event_filter(self, level: str, target_id: Optional[str]):
        if level == "mesh":
            return lambda e: True
        if level == "agent":
            return lambda e: e.agent_id == target_id or e.data.get("agent_id") == target_id
        if level == "group":
            members = lambda: {a.id for a in self.registry.all() if a.group == target_id}  # noqa: E731
            return lambda e: e.agent_id in members()
        if level == "task":
            return lambda e: e.task_id == target_id or e.data.get("task_id") == target_id or e.data.get("id") == target_id
        if level == "process":
            return lambda e: target_id in (e.data.get("run_id"), e.data.get("id"), e.data.get("group"))
        if level == "mcp" and not self._is_call(target_id):
            prefix = f"mcp__{target_id}__"
            return lambda e: e.data.get("server") == target_id or e.data.get("name") == target_id \
                or str(e.data.get("tool", "")).startswith(prefix)
        return lambda e: e.data.get("call_id") == target_id

    async def _watch(self, level, target_id, by, params) -> dict:
        """Recent events for the target and the cursor to keep following from (see :meth:`watch`)."""
        keep = self._event_filter(level, target_id)
        events = [e.to_dict() for e in self.obs.bus.history(since_seq=int(params.get("since_seq", 0))) if keep(e)]
        return {"events": events[-int(params.get("limit", 100)):], "cursor": self.obs.bus.last_seq}

    async def watch(self, target: dict, *, by: str, since_seq: Optional[int] = None) -> AsyncIterator[dict]:
        """Live events concerning ``target`` until the consumer stops iterating."""
        level, target_id = target.get("level"), target.get("id")
        if level not in CONTROLS:
            raise SchemaValidationError(f"unknown level '{level}'")
        self._authorise(by, level, target_id)
        keep = self._event_filter(level, target_id)
        async for event in self.obs.bus.stream(since_seq=since_seq):
            if keep(event):
                yield event.to_dict()

    async def _wait(self, level, target_id, by, params) -> dict:
        timeout = min(float(params.get("timeout", 30.0)), 600.0)
        if level == "process":
            return {"run": await self.workflows.wait(target_id, timeout)}
        if level in ("invocation", "mcp"):
            if level == "mcp" and not self._is_call(target_id):
                raise UnsupportedControl("wait applies to an MCP operation, not a server")
            deadline = asyncio.get_running_loop().time() + timeout
            while self.engine.invocation(target_id)["status"] == "running":
                if asyncio.get_running_loop().time() >= deadline:
                    return {"invocation": dict(self.engine.invocation(target_id), call_id=target_id), "reached": False,
                            "timed_out": True}
                await asyncio.sleep(0.02)
            return {"invocation": dict(self.engine.invocation(target_id), call_id=target_id), "reached": True}
        until = params.get("until") or TERMINAL
        until = [until] if isinstance(until, str) else list(until)
        ids = self._task_ids(level, target_id)
        records = await asyncio.gather(*(self.executor.wait(i, until=until, timeout=timeout) for i in ids))
        return {"tasks": list(records), "reached": all(r.get("reached", True) for r in records)}

    # -- stop / suspend / resume -----------------------------------------
    async def _stop(self, level, target_id, by, params) -> dict:
        reason = str(params.get("reason") or f"stopped by {by}")
        if level == "process":
            return {"affected": [target_id] if self.workflows.stop(target_id) else []}
        if level in ("invocation", "mcp"):
            if level == "mcp" and not self._is_call(target_id):
                await self.mcp.disable(target_id, by=by)
                return {"affected": [target_id], "server": self.mcp.describe(target_id)}
            return {"affected": [target_id] if self.engine.cancel_invocation(target_id) else []}
        affected = []
        for task_id in self._task_ids(level, target_id):
            affected.extend(self.executor.stop(task_id, reason=reason))
        if level == "mesh":
            affected.extend(r.id for r in self.workflows.active() if self.workflows.stop(r.id))
        return {"affected": affected}

    async def _suspend(self, level, target_id, by, params) -> dict:
        if level == "process":
            return {"affected": [target_id] if self.workflows.suspend(target_id) else []}
        affected = []
        for task_id in self._task_ids(level, target_id):
            affected.extend(self.executor.suspend(task_id))
        if level == "mesh":
            affected.extend(r.id for r in self.workflows.active() if self.workflows.suspend(r.id))
        return {"affected": affected, "note": "tasks pause at their next checkpoint, after any running tool call"}

    async def _resume(self, level, target_id, by, params) -> dict:
        if level == "process":
            return {"affected": [target_id] if self.workflows.resume(target_id) else []}
        affected = []
        for task_id in self._task_ids(level, target_id):
            affected.extend(self.executor.resume(task_id))
        if level == "mesh":
            affected.extend(r.id for r in self.workflows.active() if self.workflows.resume(r.id))
        return {"affected": affected}

    # -- retry ------------------------------------------------------------
    async def _retry(self, level, target_id, by, params) -> dict:
        if level == "process":
            previous = self.workflows.record(target_id)
            if previous["status"] not in ("completed", "failed", "cancelled"):
                raise JarvisError("that run has not finished")
            run = self.workflows.start(previous["name"], previous["inputs"], by=by, retry_of=target_id)
            return {"affected": [run.id], "run": run.to_dict()}
        if level in ("invocation", "mcp"):
            if level == "mcp" and not self._is_call(target_id):
                return {"affected": [target_id], "server": await self.mcp.restart(target_id)}
            result = await self.engine.retry_invocation(target_id, new_id("retry"))
            return {"affected": [result.call_id], "result": result.to_dict()}
        if level == "agent":
            recent = self.tasks.list(limit=1, agent_id=target_id)
            if not recent:
                raise NotFound(f"agent '{target_id}' has no task to retry")
            target_id = recent[0]["id"]
        record = self.tasks.record(target_id)
        if record["status"] not in TERMINAL:
            raise JarvisError("that task has not finished")
        agent = self.registry.get(record["agent_id"])
        if agent.state != "terminated":
            task = self.mesh.assign(agent.id, record["goal"], by=by, context=record.get("context", ""),
                                    parent_task_id=record.get("parent_task_id"), retry_of=target_id)
            return {"affected": [task.id], "task": task.to_dict(with_result=False)}
        # The agent was ephemeral and is gone: its parent delegates the same work again.
        parent = self.registry.get(agent.parent_id) if agent.parent_id else None
        if parent is None or parent.state == "terminated":
            raise JarvisError("the agent that ran this task no longer exists and it has no live parent to re-delegate")
        started = await self.mesh.delegation.delegate(parent, record["template"], record["goal"],
                                                      context=record.get("context", ""), wait=False, retrying=target_id)
        return {"affected": [started["task_id"]], "task": self.tasks.record(started["task_id"])}

    # -- analyze ----------------------------------------------------------
    async def _analyze(self, level, target_id, by, params) -> dict:
        if level == "mesh":
            snapshot = self.mesh.snapshot()
            history = self.tasks.list(limit=200)
            by_status: dict = {}
            for record in history:
                by_status[record["status"]] = by_status.get(record["status"], 0) + 1
            return {"counts": snapshot["counts"], "tasks_by_status": by_status, "metrics": self.obs.metrics.snapshot(),
                    "peak_parallel_tools": self.engine.scheduler.peak_parallel}
        if level in ("agent", "group"):
            agents = [self.registry.get(target_id)] if level == "agent" else self.registry.group(target_id)
            rows = []
            for agent in agents:
                history = self.tasks.list(limit=100, agent_id=agent.id)
                finished = [t for t in history if t.get("duration_ms")]
                rows.append({
                    "agent_id": agent.id, "name": agent.name, "state": agent.state, "tasks": len(history),
                    "completed": sum(1 for t in history if t["status"] == "completed"),
                    "failed": sum(1 for t in history if t["status"] in ("failed", "cancelled", "incomplete")),
                    "tokens": agent.tokens_used, "tool_calls": agent.tool_calls, "last_error": agent.last_error,
                    "avg_task_ms": round(sum(t["duration_ms"] for t in finished) / len(finished), 1) if finished else None,
                })
            return {"agents": rows}
        if level == "task":
            return self._analyze_task(target_id)
        if level == "process":
            run = self.workflows.record(target_id)
            steps = run["steps"]
            slowest = max(steps, key=lambda k: steps[k]["duration_ms"] or 0) if steps else None
            return {"status": run["status"], "steps": len(steps),
                    "by_status": _count(s["status"] for s in steps.values()), "slowest_step": slowest,
                    "duration_ms": round((run["ended_at"] - run["started_at"]) * 1000, 1) if run.get("ended_at") else None,
                    "failed_steps": {k: s["error"] for k, s in steps.items() if s["error"]}}
        if level == "mcp" and not self._is_call(target_id):
            server = self.mcp.describe(target_id)
            calls = [i for i in self.engine.invocations(500) if i["call"]["name"].startswith(f"mcp__{target_id}__")]
            return {"state": server["state"], "latency_ms": server["latency_ms"], "last_error": server["last_error"],
                    "tools": len(server["tools"]), "calls": len(calls), "by_status": _count(c["status"] for c in calls)}
        if level == "result":
            text, provenance = self._result_text(level, target_id)
            return {"chars": len(text), "lines": text.count("\n") + 1 if text else 0, "provenance": provenance,
                    "numbers": len(__import__("re").findall(r"-?\d+(?:\.\d+)?", text)),
                    "is_error": text.startswith("ERROR")}
        record = self.engine.invocation(target_id)
        result = record.get("result") or {}
        return {"tool": record["call"]["name"], "status": record["status"], "principal": record["principal"],
                "attempts": result.get("attempts"), "duration_ms": result.get("duration_ms"),
                "error": result.get("error"), "provenance": record.get("provenance"),
                "output_chars": len(str(result.get("output"))) if result.get("output") is not None else 0}

    def _analyze_task(self, task_id: str) -> dict:
        record = self.tasks.record(task_id)
        result = record.get("result") or {}
        spans = self.obs.traces.get_trace(record["trace_id"]) if record.get("trace_id") else []
        mine = [s for s in spans if s.get("task_id") == task_id] or spans
        tools = [s for s in mine if s.get("kind") == "tool"]
        slowest = sorted(tools, key=lambda s: -(s.get("duration_ms") or 0))[:3]
        findings = []
        if record["status"] == "incomplete":
            findings.append(f"ended early: {record.get('stop_reason')}")
        if record.get("error"):
            findings.append(record["error"])
        failed_tools = [s for s in tools if s.get("status") == "error"]
        if failed_tools:
            findings.append(f"{len(failed_tools)} tool call(s) failed: " + ", ".join(sorted({s['name'] for s in failed_tools})))
        if result.get("verified") is False:
            findings.append("the verification step rejected the answer")
        return {
            "status": record["status"], "stop_reason": record.get("stop_reason"), "duration_ms": record.get("duration_ms"),
            "iterations": result.get("iterations"), "tokens": result.get("tokens"), "tool_calls": result.get("tool_calls"),
            "delegations": record.get("delegations"), "children": len(self.tasks.children(task_id)),
            "span_count": len(mine), "tools_by_status": _count(s.get("status") for s in tools),
            "slowest_tools": [{"name": s["name"], "duration_ms": s.get("duration_ms")} for s in slowest],
            "findings": findings,
        }

    # -- fuse / pipe / distill -------------------------------------------
    async def _fuse(self, level, target_id, by, params) -> dict:
        if level == "task" and not params.get("ids"):
            return {"aggregate": self.mesh.aggregate(target_id)}
        if level == "group":
            ids = [t["id"] for a in self.registry.group(target_id) for t in self.tasks.list(limit=1, agent_id=a.id)]
        elif level == "process":
            run = self.workflows.record(target_id)
            ids = [s["task_id"] or s["call_id"] for s in run["steps"].values() if s.get("task_id") or s.get("call_id")]
        else:
            ids = [target_id] + [i for i in params.get("ids", []) if i != target_id]
        for item in ids:
            self._authorise(by, "result", item)
        fused = self.fusion.fuse(self._as_results(ids), query=params.get("query"),
                                 key_fields=params.get("key_fields", ()), top_k=params.get("top_k"))
        return {"fused": fused.to_dict(), "sources": ids}

    async def _pipe(self, level, target_id, by, params) -> dict:
        """Feed a result into another agent (as task context) or a tool (as one argument)."""
        text, provenance = self._result_text(level, target_id)
        to = params.get("to") or {}
        if to.get("agent_id"):
            if not to.get("goal"):
                raise SchemaValidationError("piping to an agent needs to.goal")
            task = self.mesh.assign(to["agent_id"], to["goal"], by=by,
                                    context=f"Result piped from {target_id}:\n{text}")
            return {"affected": [task.id], "task": task.to_dict(with_result=False), "source": provenance}
        if to.get("tool"):
            if not self._is_admin(by):
                self.engine.permissions.check(by, self.engine.registry.spec(to["tool"]))
            args = dict(to.get("args") or {})
            args[to.get("arg", "text")] = text
            result = await self.engine.execute(ToolCall(new_id("pipe"), to["tool"], args), by)
            result.provenance["piped_from"] = target_id
            return {"affected": [result.call_id], "result": result.to_dict(), "source": provenance}
        raise SchemaValidationError("pipe needs to.agent_id (with to.goal) or to.tool")

    async def _distill(self, level, target_id, by, params) -> dict:
        text, provenance = self._result_text(level, target_id)
        distilled = self.fusion.distill(text, max_chars=int(params.get("max_chars", 600)), query=params.get("query"))
        return {"text": distilled, "original_chars": len(text), "chars": len(distilled), "provenance": provenance,
                "method": "extractive"}


def _count(values) -> dict:
    out: dict = {}
    for value in values:
        out[value] = out.get(value, 0) + 1
    return out
