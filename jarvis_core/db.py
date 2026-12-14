"""SQLite access shared by every repository.

One :class:`Database` owns one connection guarded by a re-entrant lock, which
is the simplest arrangement that is correct when repositories are called from
the asyncio loop, the TTS worker thread and the control-API thread at once.
Each module registers its own ordered migrations under a namespace, so
packages can evolve their tables independently.
"""

import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, Iterator, Optional, Sequence


class Database:
    def __init__(self, path: str = ":memory:"):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._depth = 0
        with self._lock:
            if self.path != ":memory:":
                self._conn.execute("PRAGMA journal_mode=WAL")
                self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS schema_migrations ("
                "namespace TEXT PRIMARY KEY, version INTEGER NOT NULL)"
            )

    def migrate(self, namespace: str, migrations: Sequence[str]) -> int:
        """Apply the migrations of ``namespace`` that have not run yet.

        ``migrations[i]`` upgrades the namespace from version ``i`` to ``i + 1``
        and may contain several statements. Returns the resulting version.
        """
        with self.transaction():
            row = self._conn.execute(
                "SELECT version FROM schema_migrations WHERE namespace = ?", (namespace,)
            ).fetchone()
            current = row["version"] if row else 0
            for index in range(current, len(migrations)):
                for statement in _split_statements(migrations[index]):
                    self._conn.execute(statement)
            if current != len(migrations):
                self._conn.execute(
                    "INSERT INTO schema_migrations(namespace, version) VALUES(?, ?) "
                    "ON CONFLICT(namespace) DO UPDATE SET version = excluded.version",
                    (namespace, len(migrations)),
                )
        return len(migrations)

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Run a block atomically. Nested use joins the outer transaction."""
        with self._lock:
            outermost = self._depth == 0
            if outermost:
                self._conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self._conn
            except BaseException:
                self._depth -= 1
                if outermost:
                    self._conn.execute("ROLLBACK")
                raise
            else:
                self._depth -= 1
                if outermost:
                    self._conn.execute("COMMIT")

    def execute(self, sql: str, params: Iterable = ()) -> int:
        with self._lock:
            cursor = self._conn.execute(sql, tuple(params))
            return cursor.rowcount

    def executemany(self, sql: str, rows: Iterable[Iterable]) -> None:
        with self.transaction() as conn:
            conn.executemany(sql, [tuple(r) for r in rows])

    def query(self, sql: str, params: Iterable = ()) -> list:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    def query_one(self, sql: str, params: Iterable = ()) -> Optional[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchone()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def _split_statements(script: str) -> list:
    return [s.strip() for s in script.split(";") if s.strip()]
