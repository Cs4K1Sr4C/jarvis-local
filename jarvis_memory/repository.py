"""SQLite persistence for memory entries.

The repository knows nothing about embeddings or ranking. Indexes that must
stay in step with it (vector cache, keyword index) register a listener and are
told which entries became searchable, stopped being searchable, or were
deleted — so there is exactly one place where an entry's lifecycle changes.
"""

import json
import time
from typing import Callable, Dict, Iterable, List, Optional, Sequence

from jarvis_core.db import Database
from jarvis_core.errors import NotFound, SchemaValidationError
from jarvis_core.ids import new_id
from jarvis_memory.models import KINDS, MemoryEntry
from jarvis_memory.text import estimate_tokens

_MIGRATIONS = [
    """
    CREATE TABLE memory_entries (
        id TEXT PRIMARY KEY,
        kind TEXT NOT NULL,
        scope TEXT NOT NULL,
        thread_id TEXT,
        topic TEXT,
        agent_id TEXT,
        role TEXT,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL,
        importance REAL NOT NULL,
        level INTEGER NOT NULL,
        parent_id TEXT,
        source_ids TEXT NOT NULL,
        provenance TEXT NOT NULL,
        created_at REAL NOT NULL,
        updated_at REAL NOT NULL,
        expires_at REAL,
        version INTEGER NOT NULL,
        superseded_by TEXT,
        tokens INTEGER NOT NULL,
        archived INTEGER NOT NULL
    );
    CREATE INDEX memory_scope_kind ON memory_entries(scope, kind, archived);
    CREATE INDEX memory_thread ON memory_entries(thread_id, kind, archived, created_at);
    CREATE INDEX memory_parent ON memory_entries(parent_id);
    CREATE INDEX memory_expiry ON memory_entries(expires_at) WHERE expires_at IS NOT NULL;
    CREATE INDEX memory_updated ON memory_entries(updated_at);
    CREATE TABLE memory_versions (
        entry_id TEXT NOT NULL,
        version INTEGER NOT NULL,
        content TEXT NOT NULL,
        metadata TEXT NOT NULL,
        importance REAL NOT NULL,
        updated_at REAL NOT NULL,
        PRIMARY KEY (entry_id, version)
    )
    """
]

_COLUMNS = (
    "id, kind, scope, thread_id, topic, agent_id, role, content, metadata, importance, level, "
    "parent_id, source_ids, provenance, created_at, updated_at, expires_at, version, "
    "superseded_by, tokens, archived"
)

# Eviction order when the store exceeds ``max_entries``: lower rank goes first.
# Standing commitments come last so a flood of chat cannot push out a constraint.
_EVICTION_RANK = (
    "CASE "
    "WHEN archived = 1 AND kind IN ('message', 'tool_result') THEN 0 "
    "WHEN superseded_by IS NOT NULL THEN 1 "
    "WHEN archived = 1 THEN 2 "
    "WHEN kind IN ('message', 'tool_result') THEN 3 "
    "WHEN kind IN ('entity', 'relation', 'note') THEN 4 "
    "WHEN kind IN ('fact', 'summary') THEN 5 "
    "ELSE 6 END"
)

Listener = Callable[[str, list], None]


def _row_to_entry(row) -> MemoryEntry:
    return MemoryEntry(
        id=row["id"], kind=row["kind"], scope=row["scope"], content=row["content"],
        thread_id=row["thread_id"], topic=row["topic"], agent_id=row["agent_id"], role=row["role"],
        metadata=json.loads(row["metadata"]), importance=row["importance"], level=row["level"],
        parent_id=row["parent_id"], source_ids=json.loads(row["source_ids"]),
        provenance=json.loads(row["provenance"]), created_at=row["created_at"],
        updated_at=row["updated_at"], expires_at=row["expires_at"], version=row["version"],
        superseded_by=row["superseded_by"], tokens=row["tokens"], archived=bool(row["archived"]),
    )


def _marks(n: int) -> str:
    return ",".join("?" * n)


class MemoryRepository:
    def __init__(self, db: Database):
        self._db = db
        self._listeners: List[Listener] = []
        db.migrate("memory", _MIGRATIONS)

    @property
    def db(self) -> Database:
        return self._db

    def subscribe(self, listener: Listener) -> None:
        """Register ``listener(op, payload)``.

        ``op`` is ``"upsert"`` (payload: entries that are now searchable),
        ``"deactivate"`` (ids superseded: rows kept, no longer searchable) or
        ``"delete"`` (ids removed from the database). Archiving is not
        reported — archived entries remain searchable.
        """
        self._listeners.append(listener)

    def _notify(self, op: str, payload: list) -> None:
        if payload:
            for listener in self._listeners:
                listener(op, payload)

    # -- writes -----------------------------------------------------------
    def add(self, entry: MemoryEntry) -> MemoryEntry:
        return self.add_many([entry])[0]

    def add_many(self, entries: Sequence[MemoryEntry]) -> List[MemoryEntry]:
        now = time.time()
        rows = []
        for e in entries:
            if e.kind not in KINDS:
                raise SchemaValidationError(f"unknown memory kind '{e.kind}'")
            if not e.content or not e.content.strip():
                raise SchemaValidationError("memory content may not be empty")
            e.id = e.id or new_id("mem")
            e.created_at = e.created_at or now
            e.updated_at = e.updated_at or e.created_at
            e.importance = min(1.0, max(0.0, float(e.importance)))
            e.tokens = estimate_tokens(e.content)
            rows.append(self._params(e))
        self._db.executemany(f"INSERT INTO memory_entries ({_COLUMNS}) VALUES ({_marks(21)})", rows)
        self._notify("upsert", [e for e in entries if e.is_searchable(now)])
        return list(entries)

    @staticmethod
    def _params(e: MemoryEntry) -> tuple:
        return (
            e.id, e.kind, e.scope, e.thread_id, e.topic, e.agent_id, e.role, e.content,
            json.dumps(e.metadata, default=str), e.importance, e.level, e.parent_id,
            json.dumps(e.source_ids), json.dumps(e.provenance, default=str), e.created_at,
            e.updated_at, e.expires_at, e.version, e.superseded_by, e.tokens, int(e.archived),
        )

    def update(self, entry_id: str, **changes) -> MemoryEntry:
        """Change ``content``/``metadata``/``importance``/``topic``/``expires_at``/``source_ids``.

        The previous content, metadata and importance are copied to
        ``memory_versions`` first, so every earlier state stays retrievable.
        """
        allowed = {"content", "metadata", "importance", "topic", "expires_at", "source_ids"}
        unknown = set(changes) - allowed
        if unknown:
            raise SchemaValidationError(f"cannot update field(s) {sorted(unknown)}")
        with self._db.transaction():
            entry = self.get(entry_id)
            if entry is None:
                raise NotFound(f"memory entry '{entry_id}' not found")
            self._db.execute(
                "INSERT INTO memory_versions VALUES (?,?,?,?,?,?)",
                (entry.id, entry.version, entry.content, json.dumps(entry.metadata, default=str),
                 entry.importance, entry.updated_at),
            )
            for name, value in changes.items():
                setattr(entry, name, value)
            entry.importance = min(1.0, max(0.0, float(entry.importance)))
            entry.version += 1
            entry.updated_at = time.time()
            entry.tokens = estimate_tokens(entry.content)
            self._db.execute(
                "UPDATE memory_entries SET content=?, metadata=?, importance=?, topic=?, expires_at=?, "
                "source_ids=?, version=?, updated_at=?, tokens=? WHERE id=?",
                (entry.content, json.dumps(entry.metadata, default=str), entry.importance, entry.topic,
                 entry.expires_at, json.dumps(entry.source_ids), entry.version, entry.updated_at,
                 entry.tokens, entry.id),
            )
        if entry.is_searchable(time.time()):
            self._notify("upsert", [entry])
        return entry

    def versions(self, entry_id: str) -> List[dict]:
        """Earlier states of an entry, oldest first (the current state is not included)."""
        rows = self._db.query(
            "SELECT * FROM memory_versions WHERE entry_id = ? ORDER BY version", (entry_id,)
        )
        return [
            {"version": r["version"], "content": r["content"], "metadata": json.loads(r["metadata"]),
             "importance": r["importance"], "updated_at": r["updated_at"]}
            for r in rows
        ]

    def archive(self, ids: Sequence[str], *, parent_id: Optional[str] = None) -> int:
        """Fold entries out of the active set, optionally under the summary that subsumes them."""
        ids = list(ids)
        if not ids:
            return 0
        sql = "UPDATE memory_entries SET archived = 1"
        params: list = []
        if parent_id is not None:
            sql += ", parent_id = ?"
            params.append(parent_id)
        return self._db.execute(f"{sql} WHERE id IN ({_marks(len(ids))})", params + ids)

    def supersede(self, old_id: str, new_id_: str) -> None:
        self._db.execute(
            "UPDATE memory_entries SET superseded_by = ?, updated_at = ? WHERE id = ?",
            (new_id_, time.time(), old_id),
        )
        self._notify("deactivate", [old_id])

    # -- reads ------------------------------------------------------------
    def get(self, entry_id: str) -> Optional[MemoryEntry]:
        row = self._db.query_one(f"SELECT {_COLUMNS} FROM memory_entries WHERE id = ?", (entry_id,))
        return _row_to_entry(row) if row else None

    def get_many(self, ids: Iterable[str]) -> Dict[str, MemoryEntry]:
        ids = list(ids)
        out: Dict[str, MemoryEntry] = {}
        for start in range(0, len(ids), 500):  # stay under SQLite's bound-variable limit
            chunk = ids[start:start + 500]
            rows = self._db.query(
                f"SELECT {_COLUMNS} FROM memory_entries WHERE id IN ({_marks(len(chunk))})", chunk
            )
            out.update((r["id"], _row_to_entry(r)) for r in rows)
        return out

    def query(
        self,
        *,
        scopes: Optional[Sequence[str]] = None,
        kinds: Optional[Sequence[str]] = None,
        thread_id: Optional[str] = None,
        topic: Optional[str] = None,
        agent_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        level: Optional[int] = None,
        active_only: bool = True,
        searchable_only: bool = False,
        newest_first: bool = False,
        limit: Optional[int] = None,
    ) -> List[MemoryEntry]:
        where, params = [], []
        if scopes is not None:
            if not scopes:
                return []
            where.append(f"scope IN ({_marks(len(scopes))})")
            params.extend(scopes)
        if kinds:
            where.append(f"kind IN ({_marks(len(kinds))})")
            params.extend(kinds)
        for column, value in (("thread_id", thread_id), ("topic", topic), ("agent_id", agent_id), ("level", level)):
            if value is not None:
                where.append(f"{column} = ?")
                params.append(value)
        if since is not None:
            where.append("created_at >= ?")
            params.append(since)
        if until is not None:
            where.append("created_at <= ?")
            params.append(until)
        if active_only:
            where.append("archived = 0 AND superseded_by IS NULL AND (expires_at IS NULL OR expires_at > ?)")
            params.append(time.time())
        elif searchable_only:
            where.append("superseded_by IS NULL AND (expires_at IS NULL OR expires_at > ?)")
            params.append(time.time())
        direction = "DESC" if newest_first else "ASC"
        sql = f"SELECT {_COLUMNS} FROM memory_entries"
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += f" ORDER BY created_at {direction}, rowid {direction}"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(limit)
        return [_row_to_entry(r) for r in self._db.query(sql, params)]

    def children(self, parent_id: str) -> List[MemoryEntry]:
        rows = self._db.query(
            f"SELECT {_COLUMNS} FROM memory_entries WHERE parent_id = ? ORDER BY created_at, rowid",
            (parent_id,),
        )
        return [_row_to_entry(r) for r in rows]

    def list_scopes(self) -> List[str]:
        return [r["scope"] for r in self._db.query("SELECT DISTINCT scope FROM memory_entries ORDER BY scope")]

    def list_threads(self) -> List[dict]:
        rows = self._db.query(
            "SELECT thread_id, COUNT(*) AS entries, "
            "SUM(kind = 'message') AS messages, "
            "SUM(kind = 'message' AND archived = 0) AS active_messages, "
            "SUM(kind = 'summary' AND archived = 0) AS active_summaries, "
            "MAX(level) AS max_level, MIN(created_at) AS first_at, MAX(created_at) AS last_at, "
            "SUM(tokens) AS tokens "
            "FROM memory_entries WHERE thread_id IS NOT NULL GROUP BY thread_id ORDER BY last_at DESC"
        )
        return [dict(r) for r in rows]

    def stats(self) -> dict:
        by_kind = {
            r["kind"]: {"total": r["total"], "active": r["active"], "tokens": r["tokens"]}
            for r in self._db.query(
                "SELECT kind, COUNT(*) AS total, "
                "SUM(archived = 0 AND superseded_by IS NULL) AS active, SUM(tokens) AS tokens "
                "FROM memory_entries GROUP BY kind"
            )
        }
        by_scope = {
            r["scope"]: r["n"]
            for r in self._db.query("SELECT scope, COUNT(*) AS n FROM memory_entries GROUP BY scope")
        }
        return {
            "entries": sum(v["total"] for v in by_kind.values()),
            "active": sum(v["active"] for v in by_kind.values()),
            "by_kind": by_kind,
            "by_scope": by_scope,
        }

    # -- deletion and retention -------------------------------------------
    def delete(self, ids: Sequence[str]) -> int:
        """Hard-delete entries together with their version history."""
        ids = list(ids)
        if not ids:
            return 0
        count = 0
        with self._db.transaction():
            for start in range(0, len(ids), 500):
                chunk = ids[start:start + 500]
                marks = _marks(len(chunk))
                count += self._db.execute(f"DELETE FROM memory_entries WHERE id IN ({marks})", chunk)
                self._db.execute(f"DELETE FROM memory_versions WHERE entry_id IN ({marks})", chunk)
                # Do not leave dangling hierarchy links behind.
                self._db.execute(f"UPDATE memory_entries SET parent_id = NULL WHERE parent_id IN ({marks})", chunk)
        self._notify("delete", ids)
        return count

    def _ids(self, where: str, params: Sequence = ()) -> List[str]:
        return [r["id"] for r in self._db.query(f"SELECT id FROM memory_entries WHERE {where}", params)]

    def delete_scope(self, scope: str) -> int:
        return self.delete(self._ids("scope = ?", (scope,)))

    def delete_thread(self, thread_id: str) -> int:
        return self.delete(self._ids("thread_id = ?", (thread_id,)))

    def purge_expired(self, now: Optional[float] = None) -> int:
        return self.delete(self._ids("expires_at IS NOT NULL AND expires_at <= ?", (now or time.time(),)))

    def enforce_retention(self, *, retention_days: Optional[float], max_entries: Optional[int]) -> int:
        """Apply the age and size limits; returns how many entries were deleted.

        ``retention_days`` is a privacy bound and is absolute: anything not
        touched for that long is deleted, whatever its kind. ``max_entries`` is
        a capacity bound and evicts by value: archived raw messages first, then
        superseded items, … and standing decisions/constraints/tasks last,
        lowest importance and oldest first within each class.
        """
        removed = 0
        if retention_days is not None:
            cutoff = time.time() - retention_days * 86400.0
            removed += self.delete(self._ids("updated_at < ?", (cutoff,)))
        if max_entries is not None:
            total = self._db.query_one("SELECT COUNT(*) AS n FROM memory_entries")["n"]
            if total > max_entries:
                rows = self._db.query(
                    f"SELECT id FROM memory_entries ORDER BY {_EVICTION_RANK}, importance, created_at, rowid LIMIT ?",
                    (total - max_entries,),
                )
                removed += self.delete([r["id"] for r in rows])
        return removed
