"""Tracing, metrics and the observability facade.

A *trace* is one top-level piece of work (a user turn, a workflow run); a
*span* is one unit inside it (an agent run, an LLM call, a tool invocation, an
MCP request, a memory lookup, a speech stage). The current span lives in a
``contextvars.ContextVar``, so it follows ``await`` chains and is copied into
every ``asyncio`` task automatically — parallel tool calls and delegated
sub-agents become children of the span that started them with no explicit
plumbing. That parent chain is what lets an operator walk from a parent task
down to an individual tool invocation.
"""

import contextvars
import json
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any, Optional

from jarvis_core.db import Database
from jarvis_core.events import EventBus
from jarvis_core.ids import new_id
from jarvis_core.redaction import Redactor

_current_span: contextvars.ContextVar = contextvars.ContextVar("jarvis_current_span", default=None)

# Context that child spans inherit from their parent unless overridden.
_INHERITED = ("agent_id", "task_id")


@dataclass
class Span:
    trace_id: str
    span_id: str
    parent_id: Optional[str]
    name: str
    kind: str
    start: float
    attrs: dict = field(default_factory=dict)
    agent_id: Optional[str] = None
    task_id: Optional[str] = None
    end: Optional[float] = None
    status: str = "running"  # running | ok | error | cancelled
    error: Optional[str] = None

    @property
    def duration_ms(self) -> Optional[float]:
        return None if self.end is None else round((self.end - self.start) * 1000.0, 3)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id, "span_id": self.span_id, "parent_id": self.parent_id,
            "name": self.name, "kind": self.kind, "start": self.start, "end": self.end,
            "duration_ms": self.duration_ms, "status": self.status, "error": self.error,
            "agent_id": self.agent_id, "task_id": self.task_id, "attrs": self.attrs,
        }


class ExecutionTraceRepository:
    """Bounded in-memory trace store with optional SQLite persistence."""

    _MIGRATIONS = [
        """
        CREATE TABLE spans (
            span_id TEXT PRIMARY KEY,
            trace_id TEXT NOT NULL,
            parent_id TEXT,
            name TEXT NOT NULL,
            kind TEXT NOT NULL,
            start REAL NOT NULL,
            end REAL,
            status TEXT NOT NULL,
            error TEXT,
            agent_id TEXT,
            task_id TEXT,
            attrs TEXT NOT NULL
        );
        CREATE INDEX spans_trace ON spans(trace_id, start);
        CREATE INDEX spans_start ON spans(start)
        """
    ]

    def __init__(self, db: Optional[Database] = None, max_traces: int = 200):
        self._db = db
        self._max_traces = max_traces
        self._lock = threading.Lock()
        self._traces: "OrderedDict[str, dict]" = OrderedDict()
        if db is not None:
            db.migrate("traces", self._MIGRATIONS)

    def record_start(self, span: Span) -> None:
        with self._lock:
            spans = self._traces.get(span.trace_id)
            if spans is None:
                spans = self._traces[span.trace_id] = {}
                while len(self._traces) > self._max_traces:
                    self._traces.popitem(last=False)
            spans[span.span_id] = span

    def record_end(self, span: Span) -> None:
        if self._db is None:
            return
        self._db.execute(
            "INSERT OR REPLACE INTO spans VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                span.span_id, span.trace_id, span.parent_id, span.name, span.kind, span.start,
                span.end, span.status, span.error, span.agent_id, span.task_id,
                json.dumps(span.attrs, default=str),
            ),
        )

    def get_trace(self, trace_id: str) -> list:
        """All spans of a trace as dicts, ordered by start time."""
        with self._lock:
            live = self._traces.get(trace_id)
            if live is not None:
                return [s.to_dict() for s in sorted(live.values(), key=lambda s: s.start)]
        if self._db is None:
            return []
        rows = self._db.query("SELECT * FROM spans WHERE trace_id = ? ORDER BY start", (trace_id,))
        return [self._row_to_dict(r) for r in rows]

    def get_span(self, span_id: str) -> Optional[dict]:
        with self._lock:
            for spans in self._traces.values():
                if span_id in spans:
                    return spans[span_id].to_dict()
        if self._db is None:
            return None
        row = self._db.query_one("SELECT * FROM spans WHERE span_id = ?", (span_id,))
        return self._row_to_dict(row) if row else None

    def list_traces(self, limit: int = 50) -> list:
        """Most recent traces first, summarised by their root span."""
        out = []
        with self._lock:
            items = list(self._traces.items())
        for trace_id, spans in reversed(items[-limit:]):
            ordered = sorted(spans.values(), key=lambda s: s.start)
            root = next((s for s in ordered if s.parent_id is None), ordered[0])
            out.append({
                "trace_id": trace_id, "name": root.name, "kind": root.kind, "start": root.start,
                "status": root.status, "duration_ms": root.duration_ms, "agent_id": root.agent_id,
                "span_count": len(ordered),
                "error_count": sum(1 for s in ordered if s.status == "error"),
            })
        return out

    def tree(self, trace_id: str) -> list:
        """The trace as a forest of nested ``{…span, children: [...]}`` nodes."""
        spans = self.get_trace(trace_id)
        nodes = {s["span_id"]: dict(s, children=[]) for s in spans}
        roots = []
        for node in nodes.values():
            parent = nodes.get(node["parent_id"]) if node["parent_id"] else None
            (parent["children"] if parent else roots).append(node)
        return roots

    def purge(self, older_than_s: float) -> int:
        if self._db is None:
            return 0
        return self._db.execute("DELETE FROM spans WHERE start < ?", (time.time() - older_than_s,))

    @staticmethod
    def _row_to_dict(row) -> dict:
        data = dict(row)
        data["attrs"] = json.loads(data["attrs"])
        end = data.get("end")
        data["duration_ms"] = None if end is None else round((end - data["start"]) * 1000.0, 3)
        return data


class Metrics:
    """Counters and latency summaries, cheap enough to update on every call."""

    def __init__(self, reservoir: int = 512):
        self._lock = threading.Lock()
        self._counters: dict = {}
        self._timings: dict = {}
        self._reservoir = reservoir

    def incr(self, name: str, value: float = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + value

    def observe(self, name: str, value_ms: float) -> None:
        with self._lock:
            samples = self._timings.get(name)
            if samples is None:
                samples = self._timings[name] = deque(maxlen=self._reservoir)
            samples.append(value_ms)

    def snapshot(self) -> dict:
        with self._lock:
            counters = dict(self._counters)
            timings = {k: sorted(v) for k, v in self._timings.items()}
        summary = {}
        for name, values in timings.items():
            n = len(values)
            summary[name] = {
                "count": n,
                "avg_ms": round(sum(values) / n, 3),
                "p50_ms": round(values[n // 2], 3),
                "p95_ms": round(values[min(n - 1, int(n * 0.95))], 3),
                "max_ms": round(values[-1], 3),
            }
        return {"counters": counters, "timings": summary}


class _SpanScope:
    """Context manager for one span; works in sync and async code alike."""

    def __init__(self, obs: "Observability", span: Span):
        self._obs = obs
        self.span = span
        self._token = None

    def set(self, **attrs: Any) -> None:
        self.span.attrs.update(self._obs.redactor.redact(attrs))

    def __enter__(self) -> "_SpanScope":
        self._token = _current_span.set(self.span)
        self._obs._on_start(self.span)
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            _current_span.reset(self._token)
        except ValueError:
            # Closed from a different context (an async generator finalised by
            # another task): restoring is neither possible nor needed there.
            pass
        span = self.span
        span.end = time.time()
        if exc_type is None:
            if span.status == "running":
                span.status = "ok"
        elif exc_type.__name__ in ("CancelledError", "Cancelled"):
            span.status = "cancelled"
        else:
            span.status = "error"
            span.error = self._obs.redactor.redact(f"{exc_type.__name__}: {exc}")
        self._obs._on_end(span)
        return False

    def fail(self, message: str) -> None:
        """Mark the span failed without raising (e.g. a tool returned an error result)."""
        self.span.status = "error"
        self.span.error = self._obs.redactor.redact(message)


class Observability:
    """Facade (the ``AgentObservabilityManager``) tying bus, tracer, metrics and storage together."""

    def __init__(
        self,
        *,
        bus: Optional[EventBus] = None,
        traces: Optional[ExecutionTraceRepository] = None,
        redactor: Optional[Redactor] = None,
        metrics: Optional[Metrics] = None,
    ):
        self.bus = bus or EventBus()
        self.traces = traces or ExecutionTraceRepository()
        self.redactor = redactor or Redactor(("token", "secret", "password", "api_key", "authorization"))
        self.metrics = metrics or Metrics()

    # -- spans ------------------------------------------------------------
    def span(self, name: str, kind: str = "internal", *, new_trace: bool = False, **attrs: Any) -> _SpanScope:
        parent: Optional[Span] = None if new_trace else _current_span.get()
        ctx = {key: attrs.pop(key, None) for key in _INHERITED}
        if parent is not None:
            for key in _INHERITED:
                if ctx[key] is None:
                    ctx[key] = getattr(parent, key)
        span = Span(
            trace_id=parent.trace_id if parent else new_id("trace"),
            span_id=new_id("span"),
            parent_id=parent.span_id if parent else None,
            name=name,
            kind=kind,
            start=time.time(),
            attrs=self.redactor.redact(attrs),
            **ctx,
        )
        return _SpanScope(self, span)

    @staticmethod
    def current_span() -> Optional[Span]:
        return _current_span.get()

    def _on_start(self, span: Span) -> None:
        self.traces.record_start(span)
        self.bus.publish(
            "span.start", span.to_dict(),
            trace_id=span.trace_id, span_id=span.span_id, agent_id=span.agent_id, task_id=span.task_id,
        )

    def _on_end(self, span: Span) -> None:
        self.traces.record_end(span)
        self.metrics.incr(f"{span.kind}.{span.status}")
        self.metrics.observe(f"{span.kind}.duration", span.duration_ms or 0.0)
        self.bus.publish(
            "span.end", span.to_dict(),
            trace_id=span.trace_id, span_id=span.span_id, agent_id=span.agent_id, task_id=span.task_id,
        )

    # -- events -----------------------------------------------------------
    def emit(self, type: str, data: Optional[dict] = None, **ctx: Any):
        """Publish a domain event stamped with the current trace context."""
        span = _current_span.get()
        if span is not None:
            ctx.setdefault("trace_id", span.trace_id)
            ctx.setdefault("span_id", span.span_id)
            ctx.setdefault("agent_id", span.agent_id)
            ctx.setdefault("task_id", span.task_id)
        return self.bus.publish(type, self.redactor.redact(data or {}), **ctx)

    def provenance(self) -> dict:
        """Where the currently executing code sits in the trace hierarchy."""
        span = _current_span.get()
        if span is None:
            return {}
        return {
            "trace_id": span.trace_id, "span_id": span.span_id,
            "agent_id": span.agent_id, "task_id": span.task_id,
        }


def build_observability(config, db: Optional[Database] = None) -> Observability:
    """Wire an :class:`Observability` from an ``ObservabilityConfig``."""
    repo = ExecutionTraceRepository(db if config.persist_traces else None, max_traces=config.max_traces)
    if db is not None and config.persist_traces:
        repo.purge(config.trace_retention_days * 86400.0)
    return Observability(
        bus=EventBus(config.event_buffer),
        traces=repo,
        redactor=Redactor(config.redact_keys, config.max_attr_chars),
    )
