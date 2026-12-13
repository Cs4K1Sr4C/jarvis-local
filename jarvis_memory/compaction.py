"""Hierarchical conversation compaction."""

import asyncio
import math
import time
import weakref
from typing import Awaitable, Callable, List, Optional

from jarvis_core.tracing import Observability
from jarvis_memory.models import CompactionReport, MemoryEntry, thread_scope
from jarvis_memory.repository import MemoryRepository
from jarvis_memory.summarizer import Summarizer

FOLD_INSTRUCTION = (
    "Summarise this conversation excerpt so it can be recalled later. Keep decisions, constraints, "
    "user instructions, unresolved tasks, names, numbers and dates exactly as stated. "
    "Do not add anything that was not said. Be concise."
)
ROLLUP_INSTRUCTION = (
    "Merge these consecutive conversation summaries into one shorter summary. Keep decisions, "
    "constraints, user instructions, unresolved tasks, names, numbers and dates exactly as stated. "
    "Where a later summary updates an earlier one, keep the later state. Do not add anything."
)
_FOLDED_KINDS = ("message", "tool_result")
_MUST_KEEP_KINDS = ("decision", "constraint", "task", "fact")


async def _inline(fn, *args):
    return fn(*args)


class MemoryCompactionEngine:
    """Folds old turns into summaries, and summaries into higher-level summaries.

    The thread's active context is always: [highest-level summaries … level-1
    summaries] + the verbatim recent window. Nothing is deleted — folded
    entries are archived and linked to their summary through ``parent_id``, so
    any summary can be expanded back into exactly what it was built from.
    """

    def __init__(
        self,
        repository: MemoryRepository,
        summarizer: Summarizer,
        obs: Observability,
        *,
        recent_turns: int = 3,
        compact_after_turns: int = 6,
        summary_fanout: int = 4,
        offload: Optional[Callable[..., Awaitable]] = None,
    ):
        self._repo = repository
        self._summarizer = summarizer
        self._obs = obs
        self._window = max(0, recent_turns) * 2  # a turn is a user message plus the reply
        self._after_turns = max(1, compact_after_turns)
        self._fanout = max(2, summary_fanout)
        # Writes embed the new summary; with a remote embedder the manager passes
        # a runner that moves that off the event loop.
        self._offload = offload or _inline
        # Weak values: a lock exists only while some coroutine holds or awaits it,
        # so the map cannot grow with the number of threads ever seen (and a lock
        # is never carried over into a different event loop).
        self._locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

    def _lock(self, thread_id: str) -> asyncio.Lock:
        lock = self._locks.get(thread_id)
        if lock is None:
            lock = asyncio.Lock()
            self._locks[thread_id] = lock
        return lock

    def pending(self, thread_id: str) -> List[MemoryEntry]:
        """Active entries that have fallen out of the verbatim recent window."""
        active = self._repo.query(scopes=[thread_scope(thread_id)], kinds=_FOLDED_KINDS, thread_id=thread_id)
        message_positions = [i for i, e in enumerate(active) if e.kind == "message"]
        if len(message_positions) <= self._window:
            return []
        cut = message_positions[-self._window] if self._window else len(active)
        return active[:cut]

    def due(self, thread_id: str) -> bool:
        messages = sum(1 for e in self.pending(thread_id) if e.kind == "message")
        return math.ceil(messages / 2) >= self._after_turns

    async def compact(self, thread_id: str, *, force: bool = False) -> Optional[CompactionReport]:
        """Compact one thread; returns None when there was nothing to do.

        Idempotent: a second call finds nothing pending. Serialised per thread,
        so concurrent callers cannot summarise the same turns twice.
        """
        lock = self._lock(thread_id)
        async with lock:
            fold = self.due(thread_id) or (force and bool(self.pending(thread_id)))
            if not fold and not self._rollup_due(thread_id):
                return None
            with self._obs.span("memory.compact", "memory", thread_id=thread_id, force=force) as scope:
                report = CompactionReport(thread_id=thread_id, tokens_before=self._active_tokens(thread_id))
                if fold:
                    await self._fold(thread_id, report)
                await self._rollup(thread_id, report)
                report.tokens_after = self._active_tokens(thread_id)
                scope.set(**report.to_dict())
                self._obs.emit("memory.compact", report.to_dict())
                return report if report.summaries_created else None

    def _active_tokens(self, thread_id: str) -> int:
        active = self._repo.query(
            scopes=[thread_scope(thread_id)], kinds=_FOLDED_KINDS + ("summary",), thread_id=thread_id
        )
        return sum(e.tokens for e in active)

    @staticmethod
    def _line(entry: MemoryEntry) -> str:
        speaker = "Tool" if entry.kind == "tool_result" else (entry.role or "user").capitalize()
        return f"{speaker}: {entry.content}"

    async def _fold(self, thread_id: str, report: CompactionReport) -> None:
        pending = self.pending(thread_id)
        if not pending:
            return
        ids = [e.id for e in pending]
        id_set = set(ids)
        must_keep = [
            e.content
            for e in self._repo.query(scopes=[thread_scope(thread_id)], kinds=_MUST_KEEP_KINDS)
            if id_set.intersection(e.source_ids)
        ]
        text = await self._summarizer.summarize(
            [self._line(e) for e in pending], instruction=FOLD_INSTRUCTION, must_keep=must_keep
        )
        # The summariser may have awaited a model for seconds. If any source was
        # deleted meanwhile (a privacy "forget"), the summary could preserve what
        # the user just erased — drop it and let the next run start clean.
        survivors = self._repo.get_many(ids)
        if not text.strip() or len(survivors) != len(ids) or any(e.archived for e in survivors.values()):
            return
        summary = self._summary_entry(thread_id, 1, text, pending)
        report.entries_archived += await self._offload(self._commit, summary, ids)
        report.summaries_created.append(summary.id)
        report.max_level = max(report.max_level, 1)

    def _commit(self, summary: MemoryEntry, source_ids: List[str]) -> int:
        """Atomically store a summary and archive what it replaces."""
        with self._repo.db.transaction():
            self._repo.add(summary)
            return self._repo.archive(source_ids, parent_id=summary.id)

    def _summaries(self, thread_id: str, level: int) -> List[MemoryEntry]:
        return self._repo.query(
            scopes=[thread_scope(thread_id)], kinds=["summary"], thread_id=thread_id, level=level
        )

    def _rollup_due(self, thread_id: str) -> bool:
        levels = {}
        for s in self._repo.query(scopes=[thread_scope(thread_id)], kinds=["summary"], thread_id=thread_id):
            levels[s.level] = levels.get(s.level, 0) + 1
        return any(count >= self._fanout for count in levels.values())

    async def _rollup(self, thread_id: str, report: CompactionReport) -> None:
        level = 1
        while True:
            group = self._summaries(thread_id, level)
            if len(group) < self._fanout:
                if not self._summaries(thread_id, level + 1):
                    return
                level += 1
                continue
            group = group[: self._fanout]
            ids = [e.id for e in group]
            text = await self._summarizer.summarize(
                [e.content for e in group], instruction=ROLLUP_INSTRUCTION, must_keep=()
            )
            survivors = self._repo.get_many(ids)
            if not text.strip() or len(survivors) != len(ids) or any(e.archived for e in survivors.values()):
                return
            summary = self._summary_entry(thread_id, level + 1, text, group)
            report.entries_archived += await self._offload(self._commit, summary, ids)
            report.summaries_created.append(summary.id)
            report.max_level = max(report.max_level, level + 1)

    @staticmethod
    def _summary_entry(thread_id: str, level: int, text: str, sources: List[MemoryEntry]) -> MemoryEntry:
        covers_from = min(e.metadata.get("covers", {}).get("from", e.created_at) for e in sources)
        covers_to = max(e.metadata.get("covers", {}).get("to", e.created_at) for e in sources)
        return MemoryEntry(
            id="", kind="summary", scope=thread_scope(thread_id), thread_id=thread_id, content=text.strip(),
            level=level, importance=0.6, source_ids=[e.id for e in sources],
            metadata={"covers": {"from": covers_from, "to": covers_to, "entries": len(sources)}},
            provenance={"compaction_level": level},
            # Dated at the end of the span it covers, so summaries sort
            # chronologically among themselves and before the recent window.
            created_at=covers_to,
            updated_at=time.time(),
        )
