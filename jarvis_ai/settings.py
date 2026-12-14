"""Operator-changeable AI settings: versioned key/value documents over the static configuration.

Model assignments, the active routing profile and the offline switches live
here so a change takes effect without a restart, is attributable, and can be
rolled back.
"""

import json
import time
from typing import Any, Callable, List, Optional

from jarvis_core.errors import NotFound, PermissionDenied

_MIGRATIONS = ["""
CREATE TABLE ai_settings (key TEXT NOT NULL, version INTEGER NOT NULL, value TEXT NOT NULL, by TEXT NOT NULL, note TEXT,
                          ts REAL NOT NULL, PRIMARY KEY (key, version));
"""]


class AISettings:
    def __init__(self, db, obs, *, is_admin: Callable[[str], bool]):
        self._db, self._obs, self._is_admin = db, obs, is_admin
        self._cache: dict = {}
        db.migrate("ai_settings", _MIGRATIONS)
        for row in db.query("SELECT key, value FROM ai_settings s WHERE version = (SELECT MAX(version) FROM ai_settings WHERE key = s.key)"):
            self._cache[row["key"]] = json.loads(row["value"])

    def get(self, key: str, default: Any = None) -> Any:
        return self._cache.get(key, default)

    def version(self, key: str) -> int:
        row = self._db.query_one("SELECT MAX(version) AS v FROM ai_settings WHERE key = ?", (key,))
        return row["v"] or 0

    def set(self, key: str, value: Any, *, by: str, note: str = "") -> int:
        if by != "system" and not self._is_admin(by):
            raise PermissionDenied("only the operator may change AI settings")
        version = self.version(key) + 1
        self._db.execute("INSERT INTO ai_settings (key, version, value, by, note, ts) VALUES (?,?,?,?,?,?)",
                         (key, version, json.dumps(value), by, note, time.time()))
        self._cache[key] = value
        self._obs.emit("ai.settings.changed", {"key": key, "version": version, "by": by, "note": note})
        return version

    def history(self, key: str, limit: int = 20) -> List[dict]:
        return [{"version": r["version"], "by": r["by"], "note": r["note"], "ts": r["ts"], "value": json.loads(r["value"])}
                for r in self._db.query("SELECT * FROM ai_settings WHERE key = ? ORDER BY version DESC LIMIT ?", (key, limit))]

    def rollback(self, key: str, version: int, *, by: str) -> int:
        row = self._db.query_one("SELECT value FROM ai_settings WHERE key = ? AND version = ?", (key, version))
        if row is None:
            raise NotFound(f"setting '{key}' has no version {version}")
        return self.set(key, json.loads(row["value"]), by=by, note=f"rolled back to version {version}")

    def snapshot(self) -> dict:
        return dict(self._cache)
