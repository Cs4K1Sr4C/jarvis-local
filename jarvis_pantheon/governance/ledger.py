"""Append-only, tamper-evident audit ledger.

Every record carries the hash of the one before it, so changing or removing a
record breaks the chain from that point on and :meth:`verify` says where.
Database triggers additionally refuse UPDATE and DELETE. This makes tampering
*evident*, not impossible: someone who can rewrite the whole file can rebuild
the chain — export the head hash somewhere else if that matters to you.
"""

import hashlib
import json
import threading
import time
from typing import Optional

GENESIS = "0" * 64


class AuditLedger:
    _MIGRATIONS = [
        "CREATE TABLE pantheon_ledger (seq INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, kind TEXT NOT NULL, "
        "actor TEXT NOT NULL, mission_id TEXT, correlation_id TEXT, data TEXT NOT NULL, prev_hash TEXT NOT NULL, "
        "hash TEXT NOT NULL);"
        "CREATE INDEX pantheon_ledger_mission ON pantheon_ledger(mission_id, seq)"
    ]

    def __init__(self, db, obs):
        self._db, self._obs = db, obs
        self._lock = threading.Lock()
        db.migrate("pantheon_ledger", self._MIGRATIONS)
        for op in ("UPDATE", "DELETE"):
            db.execute(f"CREATE TRIGGER IF NOT EXISTS pantheon_ledger_no_{op.lower()} BEFORE {op} ON pantheon_ledger "
                       "BEGIN SELECT RAISE(ABORT, 'the audit ledger is append-only'); END")

    @staticmethod
    def _hash(prev: str, ts: float, kind: str, actor: str, mission_id, correlation_id, data: str) -> str:
        body = json.dumps([prev, repr(ts), kind, actor, mission_id, correlation_id, data])
        return hashlib.sha256(body.encode()).hexdigest()

    def append(self, kind: str, actor: str, data: dict, *, mission_id: Optional[str] = None,
               correlation_id: Optional[str] = None) -> dict:
        payload = json.dumps(self._obs.redactor.redact(data), sort_keys=True, default=str)
        with self._lock, self._db.transaction():
            head = self._db.query_one("SELECT hash FROM pantheon_ledger ORDER BY seq DESC LIMIT 1")
            prev, ts = (head["hash"] if head else GENESIS), time.time()
            digest = self._hash(prev, ts, kind, actor, mission_id, correlation_id, payload)
            self._db.execute("INSERT INTO pantheon_ledger(ts, kind, actor, mission_id, correlation_id, data, prev_hash, hash) "
                             "VALUES(?,?,?,?,?,?,?,?)", (ts, kind, actor, mission_id, correlation_id, payload, prev, digest))
        return {"kind": kind, "actor": actor, "hash": digest, "ts": ts}

    def query(self, *, kind: Optional[str] = None, mission_id: Optional[str] = None, actor: Optional[str] = None,
              correlation_id: Optional[str] = None, since_seq: int = 0, limit: int = 200) -> list:
        sql, params = "SELECT * FROM pantheon_ledger WHERE seq > ?", [since_seq]
        for column, value in (("mission_id", mission_id), ("actor", actor), ("correlation_id", correlation_id)):
            if value:
                sql, params = sql + f" AND {column} = ?", params + [value]
        if kind:
            sql, params = sql + " AND (kind = ? OR kind LIKE ?)", params + [kind, kind + ".%"]
        rows = self._db.query(sql + " ORDER BY seq DESC LIMIT ?", params + [limit])
        return [{"seq": r["seq"], "ts": r["ts"], "kind": r["kind"], "actor": r["actor"], "missionId": r["mission_id"],
                 "correlationId": r["correlation_id"], "data": json.loads(r["data"]), "hash": r["hash"]} for r in rows]

    def verify(self) -> dict:
        """Walk the chain. ``ok`` is False at the first record whose hash does not follow."""
        prev, count = GENESIS, 0
        for r in self._db.query("SELECT * FROM pantheon_ledger ORDER BY seq"):
            expected = self._hash(prev, r["ts"], r["kind"], r["actor"], r["mission_id"], r["correlation_id"], r["data"])
            if r["prev_hash"] != prev or r["hash"] != expected:
                return {"ok": False, "records": count, "broken_at": r["seq"], "head": prev}
            prev, count = r["hash"], count + 1
        return {"ok": True, "records": count, "broken_at": None, "head": prev}
