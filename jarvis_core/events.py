"""In-process event bus.

The bus is the single fan-out point for everything observable: span
lifecycle, agent state transitions, tool progress, memory and speech stages.
Publishers never block on subscribers — callbacks run inline and must be
cheap; async consumers get a bounded queue that drops its oldest entry (and
counts the drop) rather than applying back-pressure to the agent loop.
"""

import asyncio
import itertools
import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Iterable, Optional

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Event:
    seq: int
    ts: float
    type: str
    data: dict = field(default_factory=dict)
    trace_id: Optional[str] = None
    span_id: Optional[str] = None
    agent_id: Optional[str] = None
    task_id: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "seq": self.seq, "ts": self.ts, "type": self.type, "data": self.data,
            "trace_id": self.trace_id, "span_id": self.span_id,
            "agent_id": self.agent_id, "task_id": self.task_id,
        }


def _matches(event_type: str, prefixes: Optional[tuple]) -> bool:
    return prefixes is None or any(event_type == p or event_type.startswith(p + ".") for p in prefixes)


class Subscription:
    """Handle returned by :meth:`EventBus.subscribe`; ``close()`` is idempotent."""

    def __init__(self, bus: "EventBus", callback: Callable[[Event], None], prefixes: Optional[tuple]):
        self._bus = bus
        self.callback = callback
        self.prefixes = prefixes
        self.closed = False

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._bus._remove(self)

    def __enter__(self) -> "Subscription":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class EventBus:
    def __init__(self, buffer_size: int = 4000):
        self._lock = threading.Lock()
        self._seq = itertools.count(1)
        self._history: deque = deque(maxlen=buffer_size)
        self._subs: tuple = ()  # copy-on-write so publish iterates without the lock
        self.dropped = 0

    # -- publishing -------------------------------------------------------
    def publish(self, type: str, data: Optional[dict] = None, **ctx: Any) -> Event:
        with self._lock:
            event = Event(seq=next(self._seq), ts=time.time(), type=type, data=data or {}, **ctx)
            self._history.append(event)
            subs = self._subs
        for sub in subs:
            if sub.closed or not _matches(type, sub.prefixes):
                continue
            try:
                sub.callback(event)
            except Exception:  # a broken observer must never break execution
                logger.exception("event subscriber failed for %s", type)
        return event

    # -- subscribing ------------------------------------------------------
    def subscribe(self, callback: Callable[[Event], None], types: Optional[Iterable[str]] = None) -> Subscription:
        """Call ``callback`` for each event whose type equals or is nested under one of ``types``."""
        sub = Subscription(self, callback, tuple(types) if types else None)
        with self._lock:
            self._subs = self._subs + (sub,)
        return sub

    def _remove(self, sub: Subscription) -> None:
        with self._lock:
            self._subs = tuple(s for s in self._subs if s is not sub)

    @property
    def subscriber_count(self) -> int:
        return len(self._subs)

    async def stream(
        self,
        types: Optional[Iterable[str]] = None,
        *,
        since_seq: Optional[int] = None,
        maxsize: int = 512,
    ) -> AsyncIterator[Event]:
        """Async iterator over live events (optionally replaying history first).

        The subscription is released when the consumer stops iterating, so an
        abandoned dashboard connection cannot leak a subscriber.
        """
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def push(event: Event) -> None:
            if queue.qsize() >= maxsize:
                try:
                    queue.get_nowait()
                    self.dropped += 1
                except asyncio.QueueEmpty:
                    pass
            queue.put_nowait(event)

        def on_event(event: Event) -> None:
            try:
                loop.call_soon_threadsafe(push, event)
            except RuntimeError:  # loop already closed
                pass

        sub = self.subscribe(on_event, types)
        try:
            last = 0
            if since_seq is not None:
                for event in self.history(since_seq=since_seq, types=types):
                    last = event.seq
                    yield event
            while True:
                event = await queue.get()
                if event.seq > last:
                    yield event
        finally:
            sub.close()

    # -- history ----------------------------------------------------------
    def history(
        self,
        *,
        since_seq: int = 0,
        types: Optional[Iterable[str]] = None,
        trace_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        limit: Optional[int] = None,
    ) -> list:
        prefixes = tuple(types) if types else None
        with self._lock:
            snapshot = list(self._history)
        out = [
            e for e in snapshot
            if e.seq > since_seq
            and _matches(e.type, prefixes)
            and (trace_id is None or e.trace_id == trace_id)
            and (agent_id is None or e.agent_id == agent_id)
        ]
        return out[-limit:] if limit else out

    @property
    def last_seq(self) -> int:
        with self._lock:
            return self._history[-1].seq if self._history else 0
