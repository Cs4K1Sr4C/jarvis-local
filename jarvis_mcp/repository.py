"""Persistence for MCP server definitions and capability groups."""

import json
import time
from typing import Optional

from jarvis_core.db import Database
from jarvis_core.errors import NotFound


class MCPRepository:
    _MIGRATIONS = [
        """
        CREATE TABLE mcp_servers (
            name TEXT NOT NULL,
            version INTEGER NOT NULL,
            definition TEXT NOT NULL,
            created_by TEXT NOT NULL,
            created_at REAL NOT NULL,
            approved_by TEXT,
            PRIMARY KEY (name, version)
        );
        CREATE TABLE mcp_state (
            name TEXT PRIMARY KEY,
            active_version INTEGER NOT NULL,
            enabled INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE mcp_groups (
            name TEXT PRIMARY KEY,
            definition TEXT NOT NULL,
            updated_at REAL NOT NULL
        )
        """
    ]

    def __init__(self, db: Database):
        self._db = db
        db.migrate("mcp", self._MIGRATIONS)

    def add_version(self, definition: dict, *, created_by: str, approved_by: Optional[str]) -> dict:
        name = definition["name"]
        with self._db.transaction():
            row = self._db.query_one("SELECT COALESCE(MAX(version), 0) AS v FROM mcp_servers WHERE name = ?", (name,))
            version = row["v"] + 1
            self._db.execute(
                "INSERT INTO mcp_servers(name, version, definition, created_by, created_at, approved_by) VALUES (?,?,?,?,?,?)",
                (name, version, json.dumps(definition, sort_keys=True), created_by, time.time(), approved_by),
            )
            self._db.execute(
                "INSERT INTO mcp_state(name, active_version, enabled) VALUES (?, ?, 0) "
                "ON CONFLICT(name) DO UPDATE SET active_version = excluded.active_version",
                (name, version),
            )
        return self.get(name)

    def get(self, name: str, version: Optional[int] = None) -> dict:
        state = self._db.query_one("SELECT * FROM mcp_state WHERE name = ?", (name,))
        if state is None:
            raise NotFound(f"no MCP server named '{name}'")
        row = self._db.query_one(
            "SELECT * FROM mcp_servers WHERE name = ? AND version = ?", (name, version or state["active_version"])
        )
        if row is None:
            raise NotFound(f"MCP server '{name}' has no version {version}")
        record = dict(row)
        record["definition"] = json.loads(record["definition"])
        record["enabled"] = bool(state["enabled"])
        record["active_version"] = state["active_version"]
        return record

    def list(self) -> list:
        return [self.get(r["name"]) for r in self._db.query("SELECT name FROM mcp_state ORDER BY name")]

    def versions(self, name: str) -> list:
        rows = self._db.query(
            "SELECT version, created_by, created_at, approved_by FROM mcp_servers WHERE name = ? ORDER BY version", (name,)
        )
        return [dict(r) for r in rows]

    def set_enabled(self, name: str, enabled: bool) -> None:
        if not self._db.execute("UPDATE mcp_state SET enabled = ? WHERE name = ?", (int(enabled), name)):
            raise NotFound(f"no MCP server named '{name}'")

    def set_active_version(self, name: str, version: int) -> None:
        self.get(name, version)
        self._db.execute("UPDATE mcp_state SET active_version = ? WHERE name = ?", (version, name))

    def approve(self, name: str, version: int, by: str) -> None:
        self._db.execute("UPDATE mcp_servers SET approved_by = ? WHERE name = ? AND version = ?", (by, name, version))

    def delete(self, name: str) -> None:
        with self._db.transaction():
            self._db.execute("DELETE FROM mcp_servers WHERE name = ?", (name,))
            self._db.execute("DELETE FROM mcp_state WHERE name = ?", (name,))

    # -- capability groups -------------------------------------------------
    def save_group(self, group: dict) -> None:
        self._db.execute(
            "INSERT INTO mcp_groups(name, definition, updated_at) VALUES (?,?,?) "
            "ON CONFLICT(name) DO UPDATE SET definition = excluded.definition, updated_at = excluded.updated_at",
            (group["name"], json.dumps(group, sort_keys=True), time.time()),
        )

    def get_group(self, name: str) -> dict:
        row = self._db.query_one("SELECT definition FROM mcp_groups WHERE name = ?", (name,))
        if row is None:
            raise NotFound(f"no capability group named '{name}'")
        return json.loads(row["definition"])

    def list_groups(self) -> list:
        return [json.loads(r["definition"]) for r in self._db.query("SELECT definition FROM mcp_groups ORDER BY name")]

    def delete_group(self, name: str) -> None:
        self._db.execute("DELETE FROM mcp_groups WHERE name = ?", (name,))
