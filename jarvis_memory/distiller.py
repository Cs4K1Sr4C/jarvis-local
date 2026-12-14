"""Turns raw messages into deduplicated, versioned durable items."""

import time
from typing import List, Optional


from jarvis_memory.extraction import NEGATION, Extracted, extract, is_resolution
from jarvis_memory.models import MemoryEntry
from jarvis_memory.repository import MemoryRepository
from jarvis_memory.text import content_terms, split_sentences
from jarvis_memory.vector_index import VectorIndexManager

#: Above the dedup threshold two statements are the same; between this and the
#: threshold they are about the same thing and may contradict each other.
_RELATED = 0.6


class MemoryDistiller:
    """Stores what :func:`extract` finds, reconciling it with what is already known.

    * the same statement again → merged into the existing entry (importance bumped);
    * a new value for the same slot, or the same statement with flipped polarity
      → the old entry is superseded and stays reachable through its successor;
    * a report that an open task was done → the task is closed and archived.
    """

    def __init__(self, repository: MemoryRepository, vectors: VectorIndexManager, *, dedup_threshold: float = 0.85):
        self._repo = repository
        self._vectors = vectors
        self._threshold = dedup_threshold

    def ingest(self, message: MemoryEntry) -> List[MemoryEntry]:
        """Extract from ``message`` and persist; returns entries created or updated."""
        touched: List[MemoryEntry] = []
        if (message.role or "").lower() == "user":
            touched.extend(self._close_tasks(message))
        for item in extract(message.content, message.role or "", message.created_at):
            entry = self._store(item, message)
            if entry is not None:
                touched.append(entry)
        return touched

    # -- storing ----------------------------------------------------------
    def _store(self, item: Extracted, message: MemoryEntry) -> Optional[MemoryEntry]:
        existing = self._repo.query(scopes=[message.scope], kinds=[item.kind])
        if item.kind in ("entity", "relation"):
            if any(e.content.lower() == item.content.lower() for e in existing):
                return None
            return self._repo.add(self._new_entry(item, message))

        slot = item.metadata.get("slot")
        if slot:
            for old in existing:
                if old.metadata.get("slot") == slot:
                    if str(old.metadata.get("value", "")).lower() == str(item.metadata.get("value", "")).lower():
                        return self._merge(old, message)
                    return self._replace(old, item, message)

        vector = self._vectors.embedder.embed([item.content])[0]
        best: Optional[MemoryEntry] = None
        best_cosine = 0.0
        for old in existing:
            old_vector = self._vectors.vector(old.id, old.scope)
            cosine = float(old_vector @ vector) if old_vector is not None else 0.0
            if cosine > best_cosine:
                best, best_cosine = old, cosine
        if best is not None:
            flipped = bool(NEGATION.search(best.content)) != bool(NEGATION.search(item.content))
            if best_cosine >= _RELATED and flipped:
                return self._replace(best, item, message)
            if best_cosine >= self._threshold:
                return self._merge(best, message)
        return self._repo.add(self._new_entry(item, message))

    @staticmethod
    def _new_entry(item: Extracted, message: MemoryEntry, *, version: int = 1) -> MemoryEntry:
        return MemoryEntry(
            id="", kind=item.kind, scope=message.scope, content=item.content,
            thread_id=message.thread_id, agent_id=message.agent_id, topic=message.topic,
            metadata=dict(item.metadata), importance=item.importance,
            source_ids=[message.id], provenance=dict(message.provenance, extracted_from=message.id),
            created_at=message.created_at, version=version,
        )

    def _merge(self, old: MemoryEntry, message: MemoryEntry) -> MemoryEntry:
        sources = old.source_ids if message.id in old.source_ids else old.source_ids + [message.id]
        return self._repo.update(old.id, importance=min(1.0, old.importance + 0.05), source_ids=sources)

    def _replace(self, old: MemoryEntry, item: Extracted, message: MemoryEntry) -> MemoryEntry:
        entry = self._new_entry(item, message, version=old.version + 1)
        entry.metadata["supersedes"] = old.id
        entry.importance = max(entry.importance, old.importance)
        with self._repo.db.transaction():
            entry = self._repo.add(entry)
            self._repo.supersede(old.id, entry.id)
        return entry

    # -- task resolution --------------------------------------------------
    def _close_tasks(self, message: MemoryEntry) -> List[MemoryEntry]:
        closed: List[MemoryEntry] = []
        open_tasks = [
            t for t in self._repo.query(scopes=[message.scope], kinds=["task"])
            if t.metadata.get("status") == "open"
        ]
        if not open_tasks:
            return closed
        for sentence in split_sentences(message.content):
            if not is_resolution(sentence):
                continue
            terms = set(content_terms(sentence))
            best, best_overlap = None, 0.0
            for task in open_tasks:
                task_terms = set(content_terms(task.content.split(" (resolved:")[0]))
                overlap = len(terms & task_terms) / len(task_terms) if task_terms else 0.0
                if overlap > best_overlap:
                    best, best_overlap = task, overlap
            # Require real overlap: a bare "done" does not say *what* is done.
            if best is not None and best_overlap >= 0.5:
                metadata = dict(best.metadata, status="done", resolved_by=message.id, resolved_at=time.time())
                closed.append(self._repo.update(best.id, metadata=metadata, content=best.content + " [done]"))
                self._repo.archive([best.id])
                open_tasks.remove(best)
        return closed
