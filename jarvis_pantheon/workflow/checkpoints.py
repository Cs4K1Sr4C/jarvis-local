"""Checkpoints: durable snapshots a mission can be resumed, replayed or rolled back from.

Two things live here. *Snapshots* are full copies of mission state taken at
stage boundaries and after every branch. The *effects journal* remembers the
result of each completed branch under an idempotency key, so resuming a
mission reuses finished work instead of doing it — and its side effects —
a second time.
"""

import json
import time
from typing import Optional

from jarvis_core.errors import JarvisError, NotFound, PermissionDenied
from jarvis_core.ids import new_id


class CheckpointStore:
    _MIGRATIONS = [
        "CREATE TABLE pantheon_checkpoints (id TEXT PRIMARY KEY, mission_id TEXT NOT NULL, state_version INTEGER NOT NULL, "
        "stage TEXT NOT NULL, note TEXT, snapshot TEXT NOT NULL, ts REAL NOT NULL);"
        "CREATE INDEX pantheon_checkpoints_mission ON pantheon_checkpoints(mission_id, ts);"
        "CREATE TABLE pantheon_effects (key TEXT PRIMARY KEY, mission_id TEXT NOT NULL, node TEXT NOT NULL, "
        "result TEXT NOT NULL, ts REAL NOT NULL)"
    ]

    def __init__(self, db, obs, *, keep: int = 40):
        self._db, self._obs, self._keep = db, obs, keep
        db.migrate("pantheon_checkpoints", self._MIGRATIONS)

    # -- snapshots --------------------------------------------------------
    def save(self, mission: dict, note: str = "") -> str:
        checkpoint_id = new_id("ckpt")
        self._db.execute("INSERT INTO pantheon_checkpoints VALUES(?,?,?,?,?,?,?)",
                         (checkpoint_id, mission["missionId"], mission["version"], mission["stage"], note,
                          json.dumps(mission, default=str), time.time()))
        self._db.execute("DELETE FROM pantheon_checkpoints WHERE mission_id = ? AND id NOT IN (SELECT id FROM "
                         "pantheon_checkpoints WHERE mission_id = ? ORDER BY ts DESC LIMIT ?)",
                         (mission["missionId"], mission["missionId"], self._keep))
        self._obs.emit("pantheon.checkpoint.saved", {"missionId": mission["missionId"], "checkpoint": checkpoint_id,
                                                     "stage": mission["stage"], "stateVersion": mission["version"], "note": note})
        return checkpoint_id

    def list(self, mission_id: str) -> list:
        rows = self._db.query("SELECT id, state_version, stage, note, ts FROM pantheon_checkpoints WHERE mission_id = ? ORDER BY ts", (mission_id,))
        return [{"id": r["id"], "stateVersion": r["state_version"], "stage": r["stage"], "note": r["note"], "ts": r["ts"]} for r in rows]

    def get(self, checkpoint_id: str) -> dict:
        row = self._db.query_one("SELECT snapshot FROM pantheon_checkpoints WHERE id = ?", (checkpoint_id,))
        if row is None:
            raise NotFound(f"no checkpoint '{checkpoint_id}'")
        return json.loads(row["snapshot"])

    def latest(self, mission_id: str) -> Optional[dict]:
        row = self._db.query_one("SELECT snapshot FROM pantheon_checkpoints WHERE mission_id = ? ORDER BY ts DESC LIMIT 1", (mission_id,))
        return json.loads(row["snapshot"]) if row else None

    # -- effects journal --------------------------------------------------
    def recall(self, key: str) -> Optional[dict]:
        row = self._db.query_one("SELECT result FROM pantheon_effects WHERE key = ?", (key,))
        return json.loads(row["result"]) if row else None

    def remember(self, key: str, mission_id: str, node: str, result: dict) -> None:
        self._db.execute("INSERT OR IGNORE INTO pantheon_effects VALUES(?,?,?,?,?)",
                         (key, mission_id, node, json.dumps(result, default=str), time.time()))

    def forget(self, mission_id: str, nodes: list) -> None:
        for node in nodes:
            self._db.execute("DELETE FROM pantheon_effects WHERE mission_id = ? AND node = ?", (mission_id, node))

    # -- rollback ---------------------------------------------------------
    def rollback(self, store, mission_id: str, checkpoint_id: str, *, by: str, is_admin, force: bool = False) -> dict:
        """Return a suspended mission's tasks and plan to a checkpoint.

        Branches that finished after the checkpoint will run again. If one of
        them had side effects, that cannot be undone from here, so the
        rollback is refused unless the operator forces it knowingly.
        """
        if not is_admin(by):
            raise PermissionDenied("only the operator may roll a mission back")
        snapshot = self.get(checkpoint_id)
        if snapshot["missionId"] != mission_id:
            raise JarvisError("that checkpoint belongs to another mission")
        mission = store.get(mission_id)
        if mission["status"] != "suspended":
            raise JarvisError("pause the mission before rolling it back")
        redo = [k for k, t in mission["tasks"].items()
                if t["status"] == "completed" and snapshot["tasks"].get(k, {}).get("status") != "completed"]
        effects = [k for k in redo if mission["tasks"][k].get("side_effects") in ("write", "external")]
        if effects and not force:
            raise JarvisError(f"branches {effects} had side effects that a rollback cannot undo; "
                              "confirm with force to run them again")

        def mutate(m):
            m["tasks"], m["plan"], m["stage"] = snapshot["tasks"], snapshot["plan"], snapshot["stage"]
            m["result"], m["evaluation"] = None, None
        self.forget(mission_id, redo)
        return store.apply(mission_id, mutate, actor=by, events=[("mission.rolled_back", {"checkpoint": checkpoint_id, "redo": redo, "forced": force})])
