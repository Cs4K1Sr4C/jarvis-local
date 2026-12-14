"""Dependency-aware parallel scheduler.

Given a batch of tool calls, the scheduler builds the dependency graph
(explicit ``depends_on`` plus references to other calls' outputs found in the
arguments), rejects cycles up front, and then runs every call as soon as its
dependencies have finished — in parallel, bounded by:

* a global concurrency limit shared by all agents (priority-ordered),
* a per-tool limit (side-effecting tools default to one at a time),
* resource keys: calls naming the same key are mutually exclusive.

Locks are always taken in the same order (resource keys sorted → tool →
global), which rules out lock-order deadlocks between concurrent batches.

A failed call fails only its dependents (they are reported as ``skipped``);
unrelated branches keep running. Results are yielded in completion order so
a consumer can act on early results while slower calls are still in flight.
"""

import asyncio
import heapq
import itertools
import re
import time
from typing import Any, AsyncIterator, Awaitable, Callable, Iterable, Optional

from jarvis_core.errors import SchemaValidationError
from jarvis_tools.contracts import ToolCall, ToolResult

_TEMPLATE = re.compile(r"\{\{\s*([A-Za-z0-9_\-]+)((?:\.[A-Za-z0-9_\-]+)*)\s*\}\}")


class PriorityLimiter:
    """A counting semaphore whose waiters are served highest-priority first."""

    def __init__(self, limit: int):
        self.limit = max(1, int(limit))
        self.active = 0
        self._waiters: list = []
        self._order = itertools.count()

    async def acquire(self, priority: int = 0) -> None:
        if self.active < self.limit and not self._waiters:
            self.active += 1
            return
        future = asyncio.get_running_loop().create_future()
        entry = (-priority, next(self._order), future)
        heapq.heappush(self._waiters, entry)
        try:
            await future
        except asyncio.CancelledError:
            if future.done() and not future.cancelled():
                self.release()  # the slot was handed over just as we were cancelled
            raise

    def release(self) -> None:
        while self._waiters:
            _, _, future = heapq.heappop(self._waiters)
            if not future.done():
                future.set_result(None)  # hand the slot straight to the next waiter
                return
        self.active -= 1

    @property
    def waiting(self) -> int:
        return sum(1 for _, _, f in self._waiters if not f.done())


def find_refs(value: Any) -> set:
    """Ids of calls whose output ``value`` refers to (``{"$ref": "id.path"}`` or ``{{id.path}}``)."""
    refs: set = set()
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str):
            refs.add(value["$ref"].split(".", 1)[0])
        else:
            for v in value.values():
                refs |= find_refs(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            refs |= find_refs(v)
    elif isinstance(value, str):
        refs |= {m.group(1) for m in _TEMPLATE.finditer(value)}
    return refs


def _dig(output: Any, path: str, ref: str, lenient: bool = False) -> Any:
    current = output
    for part in [p for p in path.split(".") if p]:
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, (list, tuple)) and part.lstrip("-").isdigit() and -len(current) <= int(part) < len(current):
            current = current[int(part)]
        elif lenient:
            return None  # simulated upstream output: the field does not exist yet
        else:
            raise SchemaValidationError(f"reference '{ref}' does not resolve: no '{part}' in the upstream output")
    return current


def resolve_refs(value: Any, outputs: dict, *, strict: bool = True, lenient: bool = False) -> Any:
    """Substitute references with the outputs of completed upstream calls.

    With ``strict=False`` references to ids not in ``outputs`` are left in
    place, which allows resolving in stages (inputs first, step outputs later).
    With ``lenient=True`` a path missing from an upstream output resolves to
    ``None`` instead of failing — used in simulation, where side-effecting
    steps return a placeholder rather than their real output.
    """
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str):
            call_id, _, path = value["$ref"].partition(".")
            if call_id not in outputs:
                if strict:
                    raise SchemaValidationError(f"reference '{value['$ref']}' names no earlier call")
                return value
            return _dig(outputs[call_id], path, value["$ref"], lenient)
        return {k: resolve_refs(v, outputs, strict=strict, lenient=lenient) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [resolve_refs(v, outputs, strict=strict, lenient=lenient) for v in value]
    if isinstance(value, str):
        whole = _TEMPLATE.fullmatch(value.strip())
        if whole and whole.group(1) in outputs:  # a lone template keeps the upstream type
            return _dig(outputs[whole.group(1)], whole.group(2), value, lenient)

        def sub(match: re.Match) -> str:
            if match.group(1) not in outputs:
                return match.group(0)
            found = _dig(outputs[match.group(1)], match.group(2), match.group(0), lenient)
            return found if isinstance(found, str) else str(found)

        return _TEMPLATE.sub(sub, value)
    return value


def rename_refs(value: Any, mapping: dict) -> Any:
    """Rewrite the call ids used in references (to namespace the steps of a nested batch)."""
    if isinstance(value, dict):
        if set(value) == {"$ref"} and isinstance(value["$ref"], str):
            call_id, dot, path = value["$ref"].partition(".")
            return {"$ref": mapping.get(call_id, call_id) + dot + path}
        return {k: rename_refs(v, mapping) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [rename_refs(v, mapping) for v in value]
    if isinstance(value, str):
        return _TEMPLATE.sub(lambda m: "{{" + mapping.get(m.group(1), m.group(1)) + m.group(2) + "}}", value)
    return value


def build_graph(calls: Iterable[ToolCall]) -> dict:
    """Return ``{call_id: set(dependency ids)}``; raise on duplicates, unknown ids or cycles."""
    calls = list(calls)
    ids = [c.id for c in calls]
    if len(set(ids)) != len(ids):
        raise SchemaValidationError("duplicate call ids in batch")
    known = set(ids)
    graph = {}
    for call in calls:
        deps = set(call.depends_on) | (find_refs(call.args) & known)
        unknown = set(call.depends_on) - known
        if unknown:
            raise SchemaValidationError(f"call '{call.id}' depends on unknown call(s) {sorted(unknown)}")
        if call.id in deps:
            raise SchemaValidationError(f"call '{call.id}' depends on itself")
        graph[call.id] = deps
    # Kahn's algorithm: whatever cannot be ordered is part of a cycle.
    remaining = {k: set(v) for k, v in graph.items()}
    ready = [k for k, v in remaining.items() if not v]
    done = 0
    while ready:
        node = ready.pop()
        done += 1
        for other, deps in remaining.items():
            if node in deps:
                deps.discard(node)
                if not deps:
                    ready.append(other)
    if done != len(graph):
        cyclic = sorted(k for k, v in remaining.items() if v)
        raise SchemaValidationError(f"dependency cycle among calls {cyclic}")
    return graph


def execution_levels(graph: dict) -> list:
    """Group call ids into waves that could run together (for display and planning)."""
    levels, placed = [], set()
    while len(placed) < len(graph):
        wave = sorted(k for k, deps in graph.items() if k not in placed and deps <= placed)
        levels.append(wave)
        placed.update(wave)
    return levels


Limits = Callable[[ToolCall], tuple]  # → (per-tool concurrency | None, resource keys[, orchestrates])
Runner = Callable[[ToolCall], Awaitable[ToolResult]]


class ParallelExecutionScheduler:
    def __init__(self, max_concurrency: int = 4):
        self.global_limiter = PriorityLimiter(max_concurrency)
        self._tool_limiters: dict = {}
        self._resource_locks: dict = {}
        self.peak_parallel = 0
        self._running = 0

    def _tool_limiter(self, name: str, limit: int) -> PriorityLimiter:
        limiter = self._tool_limiters.get(name)
        if limiter is None or limiter.limit != limit:
            limiter = self._tool_limiters[name] = PriorityLimiter(limit)
        return limiter

    def _resource_lock(self, key: str) -> asyncio.Lock:
        lock = self._resource_locks.get(key)
        if lock is None:
            lock = self._resource_locks[key] = asyncio.Lock()
        return lock

    async def _guarded(self, call: ToolCall, runner: Runner, limits: Limits) -> ToolResult:
        tool_limit, resource_keys, *rest = limits(call)
        uses_global_slot = not (rest and rest[0])
        held: list = []
        try:
            for key in sorted(set(resource_keys)):
                lock = self._resource_lock(key)
                await lock.acquire()
                held.append(lock.release)
            if tool_limit:
                limiter = self._tool_limiter(call.name, tool_limit)
                await limiter.acquire(call.priority)
                held.append(limiter.release)
            if uses_global_slot:
                await self.global_limiter.acquire(call.priority)
                held.append(self.global_limiter.release)
            self._running += 1
            self.peak_parallel = max(self.peak_parallel, self._running)
            try:
                return await runner(call)
            finally:
                self._running -= 1
        finally:
            for release in reversed(held):
                release()

    async def run(
        self,
        calls: Iterable[ToolCall],
        runner: Runner,
        *,
        limits: Limits = lambda call: (None, ()),
        cancel: Optional[asyncio.Event] = None,
        deadline: Optional[float] = None,
        lenient_refs: bool = False,
    ) -> AsyncIterator[ToolResult]:
        """Execute ``calls`` and yield each :class:`ToolResult` as it completes.

        ``deadline`` is a ``time.monotonic()`` instant. When it passes, or when
        ``cancel`` is set, or when the consumer stops iterating, in-flight
        calls are cancelled and every unfinished call is reported.
        """
        calls = list(calls)
        if not calls:
            return
        graph = build_graph(calls)
        by_id = {c.id: c for c in calls}
        outputs: dict = {}
        finished: dict = {}
        pending = dict(graph)
        tasks: dict = {}
        cancel_task = asyncio.ensure_future(cancel.wait()) if cancel is not None else None

        def synth(call: ToolCall, status: str, code: str, message: str) -> ToolResult:
            now = time.time()
            return ToolResult(call.id, call.name, status, error={"code": code, "message": message}, started=now, ended=now)

        def launch_ready() -> list:
            """Start every call whose dependencies are done; return calls that must be skipped."""
            skipped = []
            ready = [cid for cid, deps in pending.items() if deps <= set(finished)]
            for cid in sorted(ready, key=lambda c: -by_id[c].priority):
                del pending[cid]
                call = by_id[cid]
                failed = sorted(d for d in graph[cid] if not finished[d].ok)
                if failed:
                    skipped.append(synth(call, "skipped", "dependency_failed", f"skipped because {failed} did not succeed"))
                    continue
                try:
                    resolved = ToolCall(call.id, call.name, resolve_refs(call.args, outputs, lenient=lenient_refs), call.depends_on, call.priority, call.group)
                except SchemaValidationError as exc:
                    skipped.append(synth(call, "error", exc.code, str(exc)))
                    continue
                tasks[asyncio.ensure_future(self._guarded(resolved, runner, limits))] = call
            return skipped

        try:
            while pending or tasks:
                for result in launch_ready():
                    finished[result.call_id] = result
                    yield result
                if not tasks:
                    continue
                waitables = set(tasks) | ({cancel_task} if cancel_task else set())
                timeout = None if deadline is None else max(0.0, deadline - time.monotonic())
                done, _ = await asyncio.wait(waitables, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
                stop_reason = None
                if cancel_task is not None and cancel_task in done:
                    stop_reason = ("cancelled", "cancelled", "execution was stopped")
                elif not done:
                    stop_reason = ("timeout", "deadline_exceeded", "batch deadline exceeded")
                for task in [t for t in done if t in tasks]:
                    call = tasks.pop(task)
                    if task.cancelled():
                        result = synth(call, "cancelled", "cancelled", "call was cancelled")
                    elif task.exception() is not None:
                        result = synth(call, "error", "internal_error", repr(task.exception()))
                    else:
                        result = task.result()
                    finished[result.call_id] = result
                    if result.ok:
                        outputs[result.call_id] = result.output
                    yield result
                if stop_reason:
                    status, code, message = stop_reason
                    for task in list(tasks):
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)
                    for task, call in list(tasks.items()):
                        # A call that finished while we were cancelling keeps its real result.
                        if not task.cancelled() and task.exception() is None:
                            result = task.result()
                        else:
                            result = synth(call, status, code, message)
                        finished[call.id] = result
                        yield result
                    tasks.clear()
                    for cid in list(pending):
                        result = synth(by_id[cid], status, code, message)
                        finished[cid] = result
                        yield result
                    pending.clear()
        finally:
            if cancel_task is not None:
                cancel_task.cancel()
            leftovers = [t for t in tasks if not t.done()]
            for task in leftovers:
                task.cancel()
            if leftovers:
                await asyncio.gather(*leftovers, return_exceptions=True)
