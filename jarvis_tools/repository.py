"""Persistence for dynamic tool definitions (every version is kept)."""

import json
import time
from typing import Optional

from jarvis_core.db import Database
from jarvis_core.errors import NotFound

STATUSES = ("draft", "published", "superseded", "deactivated", "rejected")


class ToolRepository:
    _MIGRATIONS = [
        """
        CREATE TABLE tool_definitions (
            name TEXT NOT NULL,
            version INTEGER NOT NULL,
            definition TEXT NOT NULL,
            status TEXT NOT NULL,
            created_by TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            approved_by TEXT,
            test_report TEXT,
            note TEXT,
            PRIMARY KEY (name, version)
        );
        CREATE INDEX tool_definitions_status ON tool_definitions(status)
        """
    ]

    def __init__(self, db: Database):
        self._db = db
        db.migrate("tools", self._MIGRATIONS)

    @staticmethod
    def _row(row) -> dict:
        record = dict(row)
        record["definition"] = json.loads(record["definition"])
        record["test_report"] = json.loads(record["test_report"]) if record["test_report"] else None
        return record

    def add_version(self, definition: dict, *, created_by: str, note: Optional[str] = None) -> dict:
        """Store ``definition`` as the next version of its tool, in status ``draft``."""
        with self._db.transaction():
            row = self._db.query_one(
                "SELECT COALESCE(MAX(version), 0) AS v FROM tool_definitions WHERE name = ?", (definition["name"],)
            )
            version = row["v"] + 1
            now = time.time()
            self._db.execute(
                "INSERT INTO tool_definitions(name, version, definition, status, created_by, created_at, updated_at, note) "
                "VALUES (?,?,?,?,?,?,?,?)",
                (definition["name"], version, json.dumps(definition, sort_keys=True), "draft", created_by, now, now, note),
            )
        return self.get(definition["name"], version)

    def get(self, name: str, version: Optional[int] = None) -> dict:
        """A specific version, or the newest one when ``version`` is None."""
        if version is None:
            row = self._db.query_one(
                "SELECT * FROM tool_definitions WHERE name = ? ORDER BY version DESC LIMIT 1", (name,)
            )
        else:
            row = self._db.query_one(
                "SELECT * FROM tool_definitions WHERE name = ? AND version = ?", (name, version)
            )
        if row is None:
            raise NotFound(f"no definition for tool '{name}'" + (f" version {version}" if version else ""))
        return self._row(row)

    def published(self, name: Optional[str] = None) -> list:
        if name is None:
            rows = self._db.query("SELECT * FROM tool_definitions WHERE status = 'published' ORDER BY name")
        else:
            rows = self._db.query(
                "SELECT * FROM tool_definitions WHERE status = 'published' AND name = ?", (name,)
            )
        return [self._row(r) for r in rows]

    def versions(self, name: str) -> list:
        rows = self._db.query("SELECT * FROM tool_definitions WHERE name = ? ORDER BY version", (name,))
        return [self._row(r) for r in rows]

    def list_latest(self) -> list:
        rows = self._db.query(
            "SELECT t.* FROM tool_definitions t JOIN (SELECT name, MAX(version) AS v FROM tool_definitions GROUP BY name) m "
            "ON t.name = m.name AND t.version = m.v ORDER BY t.name"
        )
        return [self._row(r) for r in rows]

    def set_status(self, name: str, version: int, status: str, *, approved_by: Optional[str] = None,
                   note: Optional[str] = None) -> None:
        if status not in STATUSES:
            raise ValueError(f"unknown status '{status}'")
        changed = self._db.execute(
            "UPDATE tool_definitions SET status = ?, updated_at = ?, approved_by = COALESCE(?, approved_by), "
            "note = COALESCE(?, note) WHERE name = ? AND version = ?",
            (status, time.time(), approved_by, note, name, version),
        )
        if not changed:
            raise NotFound(f"no definition for tool '{name}' version {version}")

    def set_test_report(self, name: str, version: int, report: dict) -> None:
        self._db.execute(
            "UPDATE tool_definitions SET test_report = ?, updated_at = ? WHERE name = ? AND version = ?",
            (json.dumps(report, default=str), time.time(), name, version),
        )

    def delete(self, name: str) -> int:
        return self._db.execute("DELETE FROM tool_definitions WHERE name = ?", (name,))
