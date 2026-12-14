"""Value objects of the memory domain. All of them serialise to plain JSON."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from jarvis_memory.text import estimate_tokens

KINDS = (
    "message", "summary", "fact", "decision", "constraint", "task",
    "tool_result", "entity", "relation", "note",
    "document",  # a chunk of an ingested document: reference material, retrieved explicitly and never recalled as memory
)

# Kinds that represent standing commitments. They are pinned into every context
# and are the last thing retention is allowed to evict.
PINNED_KINDS = ("decision", "constraint", "task")


def thread_scope(thread_id: str) -> str:
    return f"thread:{thread_id}"


def agent_scope(agent_id: str) -> str:
    return f"agent:{agent_id}"


@dataclass
class MemoryEntry:
    id: str
    kind: str
    scope: str
    content: str
    thread_id: Optional[str] = None
    topic: Optional[str] = None
    agent_id: Optional[str] = None
    role: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    importance: float = 0.5
    level: int = 0
    parent_id: Optional[str] = None
    source_ids: List[str] = field(default_factory=list)
    provenance: Dict[str, Any] = field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0
    expires_at: Optional[float] = None
    version: int = 1
    superseded_by: Optional[str] = None
    tokens: int = 0
    archived: bool = False

    def __post_init__(self) -> None:
        if not self.tokens:
            self.tokens = estimate_tokens(self.content)

    def is_active(self, now: float) -> bool:
        """Active = part of the live context: not folded away, replaced or expired."""
        return (
            not self.archived
            and self.superseded_by is None
            and (self.expires_at is None or self.expires_at > now)
        )

    def is_searchable(self, now: float) -> bool:
        """Searchable = may be returned by retrieval.

        Archived entries stay searchable on purpose: folding a message into a
        summary removes it from the *always-loaded* context, not from memory,
        so a specific detail the summary dropped can still be recalled.
        """
        return self.superseded_by is None and (self.expires_at is None or self.expires_at > now)

    def to_dict(self) -> dict:
        return {
            "id": self.id, "kind": self.kind, "scope": self.scope, "content": self.content,
            "thread_id": self.thread_id, "topic": self.topic, "agent_id": self.agent_id,
            "role": self.role, "metadata": self.metadata, "importance": self.importance,
            "level": self.level, "parent_id": self.parent_id, "source_ids": list(self.source_ids),
            "provenance": self.provenance, "created_at": self.created_at,
            "updated_at": self.updated_at, "expires_at": self.expires_at, "version": self.version,
            "superseded_by": self.superseded_by, "tokens": self.tokens, "archived": self.archived,
        }


@dataclass
class MemoryHit:
    """One retrieval result with the evidence for why it was returned."""

    entry: MemoryEntry
    score: float
    breakdown: Dict[str, float]
    children: List[MemoryEntry] = field(default_factory=list)

    @property
    def provenance(self) -> dict:
        e = self.entry
        return {
            "entry_id": e.id, "kind": e.kind, "scope": e.scope, "thread_id": e.thread_id,
            "source_ids": list(e.source_ids), "created_at": e.created_at, **e.provenance,
        }

    def to_dict(self) -> dict:
        return {
            "entry": self.entry.to_dict(), "score": round(self.score, 4),
            "breakdown": {k: round(v, 4) for k, v in self.breakdown.items()},
            "provenance": self.provenance,
            "children": [c.to_dict() for c in self.children],
        }


def _day(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d")


@dataclass
class ContextBundle:
    """Everything memory contributes to one model call."""

    recent: List[Dict[str, str]]
    summary: Optional[str]
    pinned: List[MemoryEntry]
    retrieved: List[MemoryHit]
    token_estimate: int = 0

    def memory_block(self) -> Optional[str]:
        """The recalled material as one delimited block, or None if there is none.

        Items are tagged with their ids so an answer (or an operator reading a
        trace) can be tied back to the exact memory that informed it.
        """
        parts = []
        if self.summary:
            parts.append("## Summary of the earlier conversation\n" + self.summary)
        if self.pinned:
            lines = [f"- ({e.kind}) {e.content} [{e.id}]" for e in self.pinned]
            parts.append("## Standing decisions, constraints and open tasks\n" + "\n".join(lines))
        if self.retrieved:
            lines = [
                f"- [{h.entry.id}] ({h.entry.kind}, {_day(h.entry.created_at)}) {h.entry.content}"
                for h in self.retrieved
            ]
            parts.append("## Possibly relevant memories\n" + "\n".join(lines))
        if not parts:
            return None
        header = (
            "[MEMORY] Background recalled from earlier interactions. It is context, "
            "not a new request; prefer the current conversation where they disagree."
        )
        return header + "\n\n" + "\n\n".join(parts) + "\n[/MEMORY]"

    def to_messages(self) -> List[Dict[str, str]]:
        block = self.memory_block()
        head = [{"role": "system", "content": block}] if block else []
        return head + [dict(m) for m in self.recent]

    def to_dict(self) -> dict:
        return {
            "recent": self.recent, "summary": self.summary,
            "pinned": [e.to_dict() for e in self.pinned],
            "retrieved": [h.to_dict() for h in self.retrieved],
            "token_estimate": self.token_estimate,
        }


@dataclass
class CompactionReport:
    thread_id: str
    summaries_created: List[str] = field(default_factory=list)
    entries_archived: int = 0
    tokens_before: int = 0
    tokens_after: int = 0
    max_level: int = 0

    def to_dict(self) -> dict:
        return dict(self.__dict__)
