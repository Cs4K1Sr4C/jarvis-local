"""Keyword search: SQLite FTS5 when the build has it, in-memory BM25 otherwise."""

import math
import sqlite3
import threading
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

from jarvis_core.db import Database
from jarvis_memory.models import MemoryEntry
from jarvis_memory.repository import MemoryRepository
from jarvis_memory.text import content_terms, is_content_word, words


def fts5_available(db: Database) -> bool:
    """Probe at runtime: FTS5 is a compile-time option and frozen builds may lack it."""
    try:
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS temp.memory_fts_probe USING fts5(x)")
        db.execute("DROP TABLE temp.memory_fts_probe")
        return True
    except sqlite3.OperationalError:
        return False


class _Fts5Backend:
    name = "fts5"

    def __init__(self, db: Database):
        self._db = db
        db.execute(
            "CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5("
            "content, entry_id UNINDEXED, scope UNINDEXED, tokenize = 'porter unicode61')"
        )

    def count(self) -> int:
        return self._db.query_one("SELECT COUNT(*) AS n FROM memory_fts")["n"]

    def clear(self) -> None:
        self._db.execute("DELETE FROM memory_fts")

    def add(self, entries: Sequence[MemoryEntry]) -> None:
        self.remove([e.id for e in entries])
        self._db.executemany(
            "INSERT INTO memory_fts(content, entry_id, scope) VALUES (?,?,?)",
            [(e.content, e.id, e.scope) for e in entries],
        )

    def remove(self, ids: Sequence[str]) -> None:
        for start in range(0, len(ids), 500):
            chunk = list(ids[start:start + 500])
            self._db.execute(
                f"DELETE FROM memory_fts WHERE entry_id IN ({','.join('?' * len(chunk))})", chunk
            )

    def search(self, query: str, scopes: Sequence[str], limit: int) -> List[Tuple[str, float]]:
        # Raw words, not our stems: FTS applies its own porter stemmer. Quoting
        # each one keeps user text from being parsed as FTS query syntax.
        terms = sorted({w.split("'")[0] for w in words(query) if is_content_word(w)})
        if not terms or not scopes:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        rows = self._db.query(
            "SELECT entry_id, bm25(memory_fts) AS rank FROM memory_fts "
            f"WHERE memory_fts MATCH ? AND scope IN ({','.join('?' * len(scopes))}) "
            "ORDER BY rank LIMIT ?",
            [match, *scopes, limit],
        )
        return [(r["entry_id"], -float(r["rank"])) for r in rows]  # bm25() is lower-is-better


class _Bm25Backend:
    """Okapi BM25 over an in-memory inverted index (fallback when FTS5 is missing)."""

    name = "bm25"
    _K1 = 1.4
    _B = 0.75

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._postings: Dict[str, Dict[str, int]] = defaultdict(dict)
        self._doc_terms: Dict[str, Counter] = {}
        self._doc_scope: Dict[str, str] = {}
        self._total_len = 0

    def count(self) -> int:
        return len(self._doc_terms)

    def clear(self) -> None:
        with self._lock:
            self._postings.clear()
            self._doc_terms.clear()
            self._doc_scope.clear()
            self._total_len = 0

    def _remove_one(self, entry_id: str) -> None:
        terms = self._doc_terms.pop(entry_id, None)
        if terms is None:
            return
        self._doc_scope.pop(entry_id, None)
        self._total_len -= sum(terms.values())
        for term in terms:
            bucket = self._postings.get(term)
            if bucket is not None:
                bucket.pop(entry_id, None)
                if not bucket:
                    del self._postings[term]

    def add(self, entries: Sequence[MemoryEntry]) -> None:
        with self._lock:
            for e in entries:
                self._remove_one(e.id)
                terms = Counter(content_terms(e.content))
                self._doc_terms[e.id] = terms
                self._doc_scope[e.id] = e.scope
                self._total_len += sum(terms.values())
                for term, tf in terms.items():
                    self._postings[term][e.id] = tf

    def remove(self, ids: Sequence[str]) -> None:
        with self._lock:
            for entry_id in ids:
                self._remove_one(entry_id)

    def search(self, query: str, scopes: Sequence[str], limit: int) -> List[Tuple[str, float]]:
        allowed = set(scopes)
        with self._lock:
            n_docs = len(self._doc_terms)
            if not n_docs:
                return []
            avg_len = self._total_len / n_docs or 1.0
            scores: Dict[str, float] = defaultdict(float)
            for term in set(content_terms(query)):
                bucket = self._postings.get(term)
                if not bucket:
                    continue
                idf = math.log(1.0 + (n_docs - len(bucket) + 0.5) / (len(bucket) + 0.5))
                for entry_id, tf in bucket.items():
                    if self._doc_scope[entry_id] not in allowed:
                        continue
                    length = sum(self._doc_terms[entry_id].values())
                    norm = tf + self._K1 * (1 - self._B + self._B * length / avg_len)
                    scores[entry_id] += idf * tf * (self._K1 + 1) / norm
        return sorted(scores.items(), key=lambda pair: -pair[1])[:limit]


class KeywordIndex:
    """Keyword index over searchable entries, kept in step with the repository."""

    def __init__(self, db: Database, repository: MemoryRepository, *, use_fts: Optional[bool] = None):
        self._repo = repository
        if use_fts is None:
            use_fts = fts5_available(db)
        self._backend = _Fts5Backend(db) if use_fts else _Bm25Backend()
        self.rebuild_if_stale()
        repository.subscribe(self._on_change)

    @property
    def backend(self) -> str:
        return self._backend.name

    def rebuild_if_stale(self) -> None:
        """Re-index from the repository when the index does not match it.

        Always true for the in-memory backend after a restart, and for FTS when
        the database was last written by a build that used the other backend.
        """
        active = self._repo.db.query_one(
            "SELECT COUNT(*) AS n FROM memory_entries WHERE superseded_by IS NULL "
            "AND (expires_at IS NULL OR expires_at > ?)", (time.time(),)
        )["n"]
        if active != self._backend.count():
            self._backend.clear()
            self._backend.add(self._repo.query(active_only=False, searchable_only=True))

    def _on_change(self, op: str, payload: list) -> None:
        if op == "upsert":
            self._backend.add(payload)
        else:
            self._backend.remove(payload)

    def search(self, query: str, scopes: Sequence[str], limit: int) -> List[Tuple[str, float]]:
        """``(entry_id, score)`` pairs, higher is better; scores are backend-relative."""
        return self._backend.search(query, list(scopes), limit)
