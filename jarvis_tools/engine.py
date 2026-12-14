"""Tool execution engine.

One code path for every tool invocation, whatever its origin:

    lookup → authorise → validate input → (human approval) → execute with
    timeout / retries → validate output → record provenance

Every step is traced, so the dashboard and the control API observe the real
execution rather than a parallel bookkeeping model.
"""

import asyncio
import inspect
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Iterable, Optional

from jarvis_core.errors import JarvisError, NotFound, PermissionDenied, SchemaValidationError, ToolExecutionError
from jarvis_core.schema import validate
from jarvis_core.tracing import Observability
from jarvis_tools.contracts import ToolCall, ToolResult, ToolSpec, args_digest
from jarvis_tools.permissions import ApprovalBroker, ToolPermissionManager
from jarvis_tools.registry import ToolRegistry
from jarvis_tools.scheduler import ParallelExecutionScheduler


@dataclass
class ToolContext:
    """What an executor may know about the invocation it is serving."""

    principal: str
    call_id: str
    obs: Observability
    # Set when the invocation is cancelled; thread-based tools should poll it.
    cancelled: threading.Event = field(default_factory=threading.Event)
    deadline: Optional[float] = None
    services: dict = field(default_factory=dict)
    depth: int = 0
    # Simulation: side-effecting tools are authorised and validated but not run.
    dry_run: bool = False


def _json_safe(value: Any, _depth: int = 0) -> Any:
    if _depth > 12:
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, dict):
        return {str(k): _json_safe(v, _depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_json_safe(v, _depth + 1) for v in value]
    if hasattr(value, "to_dict"):
        return _json_safe(value.to_dict(), _depth + 1)
    return str(value)


class ToolExecutionEngine:
    def __init__(
        self,
        registry: ToolRegistry,
        permissions: ToolPermissionManager,
        approvals: ApprovalBroker,
        obs: Observability,
        *,
        scheduler: Optional[ParallelExecutionScheduler] = None,
        default_timeout_s: float = 20.0,
        default_retries: int = 1,
        retry_backoff_s: float = 0.25,
        services: Optional[dict] = None,
        history_size: int = 500,
    ):
        self.registry = registry
        self.permissions = permissions
        self.approvals = approvals
        self.obs = obs
        self.scheduler = scheduler or ParallelExecutionScheduler()
        self.default_timeout_s = default_timeout_s
        self.default_retries = default_retries
        self.retry_backoff_s = retry_backoff_s
        self.services = services if services is not None else {}
        self._history_size = history_size
        # Independent guards (see jarvis_pantheon.governance): each may veto a
        # call before it runs and withhold its output afterwards. They sit
        # outside the grant system on purpose — a principal that is allowed to
        # call a tool can still be stopped.
        self.guards: list = []
        self._invocations: "OrderedDict[str, dict]" = OrderedDict()
        self._running: dict = {}

    # -- discovery --------------------------------------------------------
    def visible_tools(self, principal: str) -> list:
        """Specs ``principal`` is authorised to call (what the model is shown)."""
        return [s for s in self.registry.list() if self.permissions.allowed(principal, s)]

    # -- single invocation ------------------------------------------------
    async def execute(self, call: ToolCall, principal: str, *, depth: int = 0, deadline: Optional[float] = None,
                      dry_run: bool = False) -> ToolResult:
        """Run one call to completion and always return a :class:`ToolResult`.

        Failures of every kind — unknown tool, denied, invalid arguments,
        timeout, exception — are reported in the result, never raised, so one
        bad call cannot take down a batch. Only cancellation propagates.
        """
        started = time.time()
        record = {
            "call": call.to_dict(), "principal": principal, "status": "running",
            "started": started, "result": None, "depth": depth,
        }
        self._remember(call.id, record)
        with self.obs.span(f"tool:{call.name}", "tool", tool=call.name, call_id=call.id, args=call.args, principal=principal) as scope:
            provenance = dict(self.obs.provenance(), tool=call.name, call_id=call.id, principal=principal,
                              args_digest=args_digest(call.args))
            record["provenance"] = provenance
            self.obs.emit("tool.start", {"call_id": call.id, "tool": call.name, "args": call.args,
                                         "principal": principal, "group": call.group})
            result = ToolResult(call.id, call.name, "error", started=started, provenance=provenance)
            self._running[call.id] = asyncio.current_task()
            try:
                await self._run(call, principal, result, depth, deadline, dry_run)
            except asyncio.CancelledError:
                result.status, result.error = "cancelled", {"code": "cancelled", "message": "call was cancelled"}
                self._finish(call, result, record, scope)
                raise
            finally:
                self._running.pop(call.id, None)
            self._finish(call, result, record, scope)
            return result

    def _finish(self, call: ToolCall, result: ToolResult, record: dict, scope) -> None:
        result.ended = time.time()
        record["status"], record["result"] = result.status, result.to_dict()
        scope.set(status=result.status, attempts=result.attempts)
        if not result.ok and result.status != "cancelled":
            scope.fail((result.error or {}).get("message", result.status))
        self.obs.metrics.incr(f"tool.{call.name}.{result.status}")
        self.obs.emit("tool.end", {
            "call_id": call.id, "tool": call.name, "status": result.status, "duration_ms": result.duration_ms,
            "attempts": result.attempts, "error": result.error, "output": result.output, "group": call.group,
        })

    async def _run(self, call: ToolCall, principal: str, result: ToolResult, depth: int, deadline: Optional[float],
                   dry_run: bool = False) -> None:
        try:
            spec, executor = self.registry.get(call.name)
            result.provenance.update(tool_version=spec.version, source=spec.source)
            self.permissions.check(principal, spec)
            args = validate(call.args, spec.input_schema, path="args", coerce=True)
        except PermissionDenied as exc:
            result.status, result.error = "denied", exc.to_dict()
            return
        except (NotFound, SchemaValidationError) as exc:
            result.error = exc.to_dict()
            return

        if dry_run and spec.side_effects in ("write", "external") and spec.source != "dynamic":
            # Simulated: everything up to here (lookup, authorisation, argument
            # validation) was real; the side effect itself is not performed.
            result.status, result.output = "ok", {"simulated": True, "tool": spec.name, "args": args}
            result.provenance["simulated"] = True
            return

        approved_by_guard = False
        try:
            for guard in self.guards:
                verdict = await guard.before_tool(call, spec, principal, args)
                if verdict:
                    result.provenance.setdefault("governance", []).append(verdict)
                    approved_by_guard = approved_by_guard or verdict.get("approved_by_human", False)
        except PermissionDenied as exc:
            result.status, result.error = "denied", exc.to_dict()
            return

        if self.approvals.needs_approval(spec) and not dry_run and not approved_by_guard:
            decision = await self.approvals.approve_tool_call(principal, spec, call)
            result.provenance["approval"] = {"id": decision.id, "status": decision.status, "by": decision.resolved_by}
            if decision.status != "approved":
                result.status = "denied"
                result.error = {"code": "approval_" + decision.status, "message": decision.reason or "not approved"}
                return

        timeout = spec.timeout_s if spec.timeout_s is not None else self.default_timeout_s
        retries = spec.retries if spec.retries is not None else self.default_retries
        max_attempts = 1 + (max(0, retries) if spec.idempotent else 0)
        ctx = ToolContext(principal, call.id, self.obs, deadline=deadline, services=self.services, depth=depth,
                          dry_run=dry_run)

        for attempt in range(1, max_attempts + 1):
            result.attempts = attempt
            budget = timeout
            if deadline is not None:
                budget = min(budget, deadline - time.monotonic())
                if budget <= 0:
                    result.status, result.error = "timeout", {"code": "deadline_exceeded", "message": "no time left before the deadline"}
                    return
            try:
                output = await asyncio.wait_for(self._invoke(executor, args, ctx), timeout=budget)
                output = _json_safe(output)
                if spec.output_schema:
                    output = validate(output, spec.output_schema, path="output")
                for guard in self.guards:
                    output = await guard.after_tool(call, spec, principal, output, result.provenance)
                result.status, result.output, result.error = "ok", output, None
                return
            except asyncio.TimeoutError:
                ctx.cancelled.set()
                result.status = "timeout"
                result.error = {"code": "timeout", "message": f"'{spec.name}' did not finish within {budget:.1f}s"}
                retryable = True
            except asyncio.CancelledError:
                ctx.cancelled.set()
                raise
            except SchemaValidationError as exc:
                result.status, result.error = "error", {"code": "output_invalid", "message": str(exc)}
                return  # the tool itself is wrong; retrying cannot help
            except PermissionDenied as exc:
                result.status, result.error = "denied", exc.to_dict()
                return
            except ToolExecutionError as exc:
                result.status, result.error = "error", exc.to_dict()
                retryable = exc.retryable
            except JarvisError as exc:
                result.status, result.error = "error", exc.to_dict()
                return
            except Exception as exc:  # an executor may raise anything
                result.status = "error"
                result.error = {"code": "tool_failed", "message": f"{type(exc).__name__}: {exc}"}
                retryable = isinstance(exc, (ConnectionError, TimeoutError, OSError))
            if not retryable or attempt == max_attempts:
                return
            self.obs.emit("tool.retry", {"call_id": call.id, "tool": spec.name, "attempt": attempt, "error": result.error})
            ctx.cancelled = threading.Event()
            await asyncio.sleep(self.retry_backoff_s * (2 ** (attempt - 1)))

    @staticmethod
    async def _invoke(executor, args: dict, ctx: ToolContext) -> Any:
        wants_ctx = "ctx" in inspect.signature(executor).parameters
        kwargs = dict(args, ctx=ctx) if wants_ctx else args
        if inspect.iscoroutinefunction(executor):
            return await executor(**kwargs)
        # Blocking executors run in a worker thread so they cannot stall the
        # loop. A thread cannot be killed: on timeout the engine stops waiting
        # and sets ``ctx.cancelled`` for tools that poll it.
        value = await asyncio.to_thread(executor, **kwargs)
        return await value if inspect.isawaitable(value) else value

    # -- batches ----------------------------------------------------------
    def _limits(self, call: ToolCall) -> tuple:
        try:
            spec = self.registry.spec(call.name)
        except NotFound:
            return (None, ())
        return (spec.effective_concurrency, spec.resource_keys, spec.orchestrates)

    async def run_batch(
        self,
        calls: Iterable[ToolCall],
        principal: str,
        *,
        cancel: Optional[asyncio.Event] = None,
        deadline: Optional[float] = None,
        depth: int = 0,
        dry_run: bool = False,
    ) -> AsyncIterator[ToolResult]:
        """Run a batch through the scheduler, yielding results as they complete."""
        calls = list(calls)
        group = calls[0].group if calls else None
        with self.obs.span("tool-batch", "batch", size=len(calls), group=group):
            self.obs.emit("batch.start", {"group": group, "calls": [c.to_dict() for c in calls]})
            counts: dict = {}
            try:
                async for result in self.scheduler.run(
                    calls,
                    lambda c: self.execute(c, principal, depth=depth, deadline=deadline, dry_run=dry_run),
                    limits=self._limits, cancel=cancel, deadline=deadline, lenient_refs=dry_run,
                ):
                    counts[result.status] = counts.get(result.status, 0) + 1
                    if result.call_id not in self._invocations or self._invocations[result.call_id]["status"] == "running":
                        # Never reached execute() (skipped / cancelled while queued): record it too.
                        self._remember(result.call_id, {
                            "call": next(c.to_dict() for c in calls if c.id == result.call_id),
                            "principal": principal, "status": result.status, "started": result.started,
                            "result": result.to_dict(), "depth": depth, "provenance": self.obs.provenance(),
                        })
                        self.obs.emit("tool.end", {"call_id": result.call_id, "tool": result.name, "status": result.status,
                                                   "duration_ms": 0, "error": result.error, "group": group})
                    yield result
            finally:
                self.obs.emit("batch.end", {"group": group, "counts": counts,
                                            "peak_parallel": self.scheduler.peak_parallel})

    # -- control & inspection --------------------------------------------
    def _remember(self, call_id: str, record: dict) -> None:
        self._invocations[call_id] = record
        self._invocations.move_to_end(call_id)
        while len(self._invocations) > self._history_size:
            self._invocations.popitem(last=False)

    def invocation(self, call_id: str) -> dict:
        record = self._invocations.get(call_id)
        if record is None:
            raise NotFound(f"no tool invocation '{call_id}'")
        return record

    def invocations(self, limit: int = 100, *, status: Optional[str] = None) -> list:
        items = [dict(r, call_id=cid) for cid, r in self._invocations.items() if status is None or r["status"] == status]
        return items[-limit:]

    def running(self) -> list:
        return list(self._running)

    def cancel_invocation(self, call_id: str) -> bool:
        """Stop one in-flight tool invocation. Returns False if it is not running."""
        task = self._running.get(call_id)
        if task is None or task.done():
            return False
        task.cancel()
        return True

    async def retry_invocation(self, call_id: str, new_call_id: str) -> ToolResult:
        """Re-run a finished invocation with the same arguments under a new id.

        Authorisation and approval are evaluated again — a retry is a new call.
        """
        record = self.invocation(call_id)
        if record["status"] == "running":
            raise ToolExecutionError(f"invocation '{call_id}' is still running")
        original = record["call"]
        call = ToolCall(new_call_id, original["name"], original["args"], group=original.get("group"))
        result = await self.execute(call, record["principal"], depth=record.get("depth", 0))
        result.provenance["retry_of"] = call_id
        self._invocations[new_call_id]["provenance"]["retry_of"] = call_id
        return result
