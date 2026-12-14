"""Vector index: persisted embeddings plus an in-memory search cache."""

import threading
import time
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from jarvis_core.db import Database
from jarvis_memory.embeddings import Embedder
from jarvis_memory.models import MemoryEntry
from jarvis_memory.repository import MemoryRepository

_MIGRATIONS = [
    """
    CREATE TABLE memory_vectors (
        entry_id TEXT NOT NULL,
        embedder TEXT NOT NULL,
        vector BLOB NOT NULL,
        PRIMARY KEY (entry_id, embedder)
    )
    """
]


class _ScopeMatrix:
    """Growable row store for one scope with O(1) add and swap-remove."""

    def __init__(self, dim: int):
        self.ids: List[str] = []
        self.rows: Dict[str, int] = {}
        self.matrix = np.zeros((16, dim), dtype=np.float32)

    def put(self, entry_id: str, vector: np.ndarray) -> None:
        row = self.rows.get(entry_id)
        if row is None:
            row = len(self.ids)
            if row == self.matrix.shape[0]:
                grown = np.zeros((row * 2, self.matrix.shape[1]), dtype=np.float32)
                grown[:row] = self.matrix
                self.matrix = grown
            self.ids.append(entry_id)
            self.rows[entry_id] = row
        self.matrix[row] = vector

    def remove(self, entry_id: str) -> None:
        row = self.rows.pop(entry_id, None)
        if row is None:
            return
        last = len(self.ids) - 1
        if row != last:
            moved = self.ids[last]
            self.matrix[row] = self.matrix[last]
            self.ids[row] = moved
            self.rows[moved] = row
        self.ids.pop()

    def view(self) -> np.ndarray:
        return self.matrix[: len(self.ids)]


class VectorIndexManager:
    """Keeps one embedding per searchable entry and answers cosine top-k queries.

    Vectors are stored as float32 blobs keyed by ``(entry_id, embedder.name)``.
    Keying by embedder means switching models never mixes vector spaces: the
    old rows are simply not selected, and a scope is re-embedded lazily the
    first time it is searched with the new embedder.

    The search cache holds one matrix per *scope* (not per scope combination).
    A query over several scopes scores each matrix and merges — the same work
    as a combined matrix, without the combinatorial cache keys, and it lets a
    write touch exactly one matrix.
    """

    def __init__(self, db: Database, repository: MemoryRepository, embedder: Embedder):
        self._db = db
        self._repo = repository
        self.embedder = embedder
        self._lock = threading.RLock()
        self._scopes: Dict[str, _ScopeMatrix] = {}
        self._scope_of: Dict[str, str] = {}
        db.migrate("memory_vectors", _MIGRATIONS)
        repository.subscribe(self._on_change)

    # -- repository listener ----------------------------------------------
    def _on_change(self, op: str, payload: list) -> None:
        if op == "upsert":
            self.index(payload)
        elif op == "deactivate":
            self._evict(payload)
        elif op == "delete":
            self._evict(payload)
            for start in range(0, len(payload), 500):
                chunk = payload[start:start + 500]
                self._db.execute(
                    f"DELETE FROM memory_vectors WHERE entry_id IN ({','.join('?' * len(chunk))})", chunk
                )

    def _evict(self, ids: Iterable[str]) -> None:
        with self._lock:
            for entry_id in ids:
                scope = self._scope_of.pop(entry_id, None)
                if scope is not None and scope in self._scopes:
                    self._scopes[scope].remove(entry_id)

    # -- writes -----------------------------------------------------------
    def index(self, entries: Sequence[MemoryEntry]) -> None:
        """Embed and persist ``entries`` in one batch; update loaded scope caches."""
        if not entries:
            return
        vectors = self.embedder.embed([e.content for e in entries])
        self._db.executemany(
            "INSERT OR REPLACE INTO memory_vectors(entry_id, embedder, vector) VALUES (?,?,?)",
            [(e.id, self.embedder.name, v.tobytes()) for e, v in zip(entries, vectors)],
        )
        with self._lock:
            for entry, vector in zip(entries, vectors):
                cache = self._scopes.get(entry.scope)
                if cache is not None:  # unloaded scopes pick the row up from SQLite on first use
                    cache.put(entry.id, vector)
                    self._scope_of[entry.id] = entry.scope

    def invalidate(self, scope: Optional[str] = None) -> None:
        """Drop cached matrices (all, or one scope); they reload from SQLite on next use."""
        with self._lock:
            targets = [scope] if scope is not None else list(self._scopes)
            for name in targets:
                cache = self._scopes.pop(name, None)
                if cache is not None:
                    for entry_id in cache.ids:
                        self._scope_of.pop(entry_id, None)

    # -- reads ------------------------------------------------------------
    def _load(self, scope: str) -> _ScopeMatrix:
        with self._lock:
            cache = self._scopes.get(scope)
            if cache is not None:
                return cache
            rows = self._db.query(
                "SELECT e.id AS id, e.content AS content, v.vector AS vector "
                "FROM memory_entries e LEFT JOIN memory_vectors v "
                "ON v.entry_id = e.id AND v.embedder = ? "
                "WHERE e.scope = ? AND e.superseded_by IS NULL AND (e.expires_at IS NULL OR e.expires_at > ?)",
                (self.embedder.name, scope, time.time()),
            )
            missing = [r for r in rows if r["vector"] is None]
            fresh: Dict[str, np.ndarray] = {}
            if missing:  # first use of this embedder for the scope: re-embed lazily
                vectors = self.embedder.embed([r["content"] for r in missing])
                self._db.executemany(
                    "INSERT OR REPLACE INTO memory_vectors(entry_id, embedder, vector) VALUES (?,?,?)",
                    [(r["id"], self.embedder.name, v.tobytes()) for r, v in zip(missing, vectors)],
                )
                fresh = {r["id"]: v for r, v in zip(missing, vectors)}
            cache = _ScopeMatrix(self.embedder.dim)
            for r in rows:
                vector = fresh.get(r["id"])
                if vector is None:
                    vector = np.frombuffer(r["vector"], dtype=np.float32)
                cache.put(r["id"], vector)
                self._scope_of[r["id"]] = scope
            self._scopes[scope] = cache
            return cache

    def embed_query(self, text: str) -> np.ndarray:
        return self.embedder.embed([text])[0]

    def search(self, query_vector: np.ndarray, scopes: Sequence[str], top_k: int) -> List[Tuple[str, float]]:
        """Top ``top_k`` ``(entry_id, cosine)`` pairs across ``scopes``, best first."""
        hits: List[Tuple[str, float]] = []
        with self._lock:
            for scope in scopes:
                cache = self._load(scope)
                if not cache.ids:
                    continue
                scores = cache.view() @ query_vector
                k = min(top_k, len(cache.ids))
                # argpartition keeps this O(n) instead of sorting the whole scope.
                best = np.argpartition(-scores, k - 1)[:k]
                hits.extend((cache.ids[i], float(scores[i])) for i in best)
        hits.sort(key=lambda pair: -pair[1])
        return hits[:top_k]

    def search_text(self, text: str, scopes: Sequence[str], top_k: int) -> Tuple[np.ndarray, List[Tuple[str, float]]]:
        vector = self.embed_query(text)
        return vector, self.search(vector, scopes, top_k)

    def vector(self, entry_id: str, scope: str) -> Optional[np.ndarray]:
        """The cached vector of a searchable entry, or None."""
        with self._lock:
            cache = self._load(scope)
            row = cache.rows.get(entry_id)
            return None if row is None else cache.matrix[row].copy()

    def stats(self) -> dict:
        with self._lock:
            cached = {scope: len(cache.ids) for scope, cache in self._scopes.items()}
        stored = self._db.query_one(
            "SELECT COUNT(*) AS n FROM memory_vectors WHERE embedder = ?", (self.embedder.name,)
        )["n"]
        return {"embedder": self.embedder.name, "dim": self.embedder.dim, "stored": stored, "cached_scopes": cached}
