"""Versioned mission state, the transition validator and the durable event log.

One SQLite transaction writes the new state version *and* the domain events it
caused (a transactional outbox). Events are dispatched to subscribers only
after the commit, in order, so a subscriber never sees an event for a state
that was rolled back. State is the current truth, events are the immutable
history, checkpoints (``workflow.checkpoints``) are recovery snapshots — three
different things kept in three different tables.
"""

import json
import threading
import time
from typing import Callable, Iterable, Optional

from jarvis_agents.agent import InvalidTransition
from jarvis_core.errors import JarvisError, NotFound
from jarvis_core.ids import new_id

MISSION_TRANSITIONS = {
    "created": {"planning", "cancelled", "failed"},
    "planning": {"executing", "waiting", "suspended", "failed", "cancelled"},
    "executing": {"evaluating", "waiting", "planning", "suspended", "failed", "cancelled"},
    "waiting": {"planning", "executing", "evaluating", "suspended", "failed", "cancelled"},
    "evaluating": {"completed", "executing", "planning", "waiting", "suspended", "failed", "cancelled"},
    "suspended": {"planning", "executing", "evaluating", "waiting", "cancelled", "failed"},
    "completed": set(), "failed": set(), "cancelled": set(),
}
TASK_TRANSITIONS = {
    "created": {"ready", "blocked", "skipped", "cancelled"},
    "blocked": {"ready", "skipped", "cancelled", "failed"},
    "ready": {"running", "waiting", "blocked", "skipped", "cancelled", "escalated"},
    "waiting": {"ready", "running", "cancelled", "failed", "escalated"},
    "running": {"completed", "failed", "retrying", "suspended", "cancelled", "escalated", "waiting"},
    "retrying": {"running", "failed", "cancelled"},
    "suspended": {"ready", "running", "cancelled"},
    "escalated": {"ready", "completed", "failed", "cancelled"},
    "failed": {"retrying", "ready"},  # recovery may reopen a failed task
    "completed": set(), "cancelled": set(), "skipped": set(),
}
TERMINAL = ("completed", "failed", "cancelled")


class ConcurrencyConflict(JarvisError):
    code = "invalid_transition"


class StateTransitionEngine:
    """The only place that decides whether a state change is legal (HECATE's rulebook)."""

    def check(self, kind: str, current: str, target: str) -> None:
        table = MISSION_TRANSITIONS if kind == "mission" else TASK_TRANSITIONS
        if target not in table.get(current, ()):
            raise InvalidTransition(f"{kind} cannot go from '{current}' to '{target}'")


class MissionStateStore:
    _MIGRATIONS = [
        "CREATE TABLE pantheon_missions (id TEXT PRIMARY KEY, version INTEGER NOT NULL, status TEXT NOT NULL, "
        "doc TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL);"
        "CREATE TABLE pantheon_events (seq INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT NOT NULL, type TEXT NOT NULL, "
        "mission_id TEXT, task_id TEXT, actor TEXT, data TEXT NOT NULL, state_version INTEGER, "
        "correlation_id TEXT, causation_id TEXT, ts REAL NOT NULL, dispatched INTEGER NOT NULL DEFAULT 0);"
        "CREATE INDEX pantheon_events_mission ON pantheon_events(mission_id, seq)"
    ]

    def __init__(self, db, obs, *, transitions: Optional[StateTransitionEngine] = None):
        self._db, self._obs = db, obs
        db.migrate("pantheon_state", self._MIGRATIONS)
        self.transitions = transitions or StateTransitionEngine()
        self._subs: list = []
        self._lock = threading.Lock()

    # -- reads ------------------------------------------------------------
    def get(self, mission_id: str) -> dict:
        row = self._db.query_one("SELECT doc FROM pantheon_missions WHERE id = ?", (mission_id,))
        if row is None:
            raise NotFound(f"no mission '{mission_id}'")
        return json.loads(row["doc"])

    def list(self, *, limit: int = 50, status: Optional[Iterable[str]] = None) -> list:
        rows = self._db.query("SELECT doc FROM pantheon_missions ORDER BY created_at DESC LIMIT ?", (limit,))
        docs = [json.loads(r["doc"]) for r in rows]
        return [d for d in docs if not status or d["status"] in set(status)]

    def events(self, mission_id: Optional[str] = None, *, since_seq: int = 0, types: Optional[Iterable[str]] = None,
               limit: int = 500) -> list:
        """The immutable history, replayable in order."""
        sql, params = "SELECT * FROM pantheon_events WHERE seq > ?", [since_seq]
        if mission_id:
            sql, params = sql + " AND mission_id = ?", params + [mission_id]
        rows = self._db.query(sql + " ORDER BY seq LIMIT ?", params + [limit])
        prefixes = tuple(types) if types else None
        return [self._event(r) for r in rows
                if prefixes is None or any(r["type"] == p or r["type"].startswith(p + ".") for p in prefixes)]

    @staticmethod
    def _event(row) -> dict:
        return {"seq": row["seq"], "id": row["id"], "type": row["type"], "missionId": row["mission_id"],
                "taskId": row["task_id"], "actor": row["actor"], "data": json.loads(row["data"]),
                "stateVersion": row["state_version"], "correlationId": row["correlation_id"],
                "causationId": row["causation_id"], "ts": row["ts"]}

    # -- writes -----------------------------------------------------------
    def create(self, objective: dict, *, actor: str, budget: Optional[dict] = None, correlation_id: Optional[str] = None) -> dict:
        now = time.time()
        mission = {
            "missionId": new_id("mission"), "version": 1, "objective": objective, "status": "created",
            "stage": "objective", "tasks": {}, "participants": [], "decisions": [], "contextRefs": [],
            "pendingEvents": [], "budget": budget or {}, "evaluation": None, "plan": None, "selection": None,
            "risk": objective.get("risk", "low"), "result": None, "checkpoint": None,
            "correlationId": correlation_id or new_id("corr"), "createdBy": actor,
            "createdAt": now, "updatedAt": now, "endedAt": None,
        }
        with self._db.transaction():
            self._db.execute("INSERT INTO pantheon_missions VALUES(?,?,?,?,?,?)",
                             (mission["missionId"], 1, "created", json.dumps(mission), now, now))
            self._append(mission, "mission.created", actor, {"objective": objective.get("intent", "")})
        self.dispatch()
        return mission

    def update(self, mission_id: str, expected_version: int, mutate: Callable[[dict], None], *, actor: str,
               events: Iterable[tuple] = ()) -> dict:
        """Apply ``mutate`` if the stored version is still ``expected_version`` (optimistic concurrency)."""
        with self._db.transaction():
            mission = self.get(mission_id)
            if mission["version"] != expected_version:
                raise ConcurrencyConflict(f"mission {mission_id} is at version {mission['version']}, "
                                          f"not {expected_version}; re-read and retry")
            before = mission["status"]
            mutate(mission)
            if mission["status"] != before:
                self.transitions.check("mission", before, mission["status"])
            mission["version"] += 1
            mission["updatedAt"] = time.time()
            if mission["status"] in TERMINAL and not mission["endedAt"]:
                mission["endedAt"] = mission["updatedAt"]
            self._db.execute("UPDATE pantheon_missions SET version=?, status=?, doc=?, updated_at=? WHERE id=? AND version=?",
                             (mission["version"], mission["status"], json.dumps(mission, default=str),
                              mission["updatedAt"], mission_id, expected_version))
            if mission["status"] != before:
                self._append(mission, f"mission.{mission['status']}", actor, {"from": before})
            for type, data, *task in events:
                self._append(mission, type, actor, data, task_id=task[0] if task else None)
            self._append(mission, "state.changed", actor, {"status": mission["status"], "stage": mission["stage"]})
        self.dispatch()
        return mission

    def apply(self, mission_id: str, mutate: Callable[[dict], None], *, actor: str, events: Iterable[tuple] = (),
              attempts: int = 8) -> dict:
        """Read-modify-write with retry: the helper every component uses to change shared state."""
        events = list(events)
        for _ in range(attempts):
            version = self.get(mission_id)["version"]
            try:
                return self.update(mission_id, version, mutate, actor=actor, events=events)
            except ConcurrencyConflict:
                continue
        raise ConcurrencyConflict(f"mission {mission_id}: could not apply the change after {attempts} attempts")

    def transition(self, mission_id: str, status: str, *, actor: str, stage: Optional[str] = None, **fields) -> dict:
        def mutate(m):
            m["status"] = status
            if stage:
                m["stage"] = stage
            m.update(fields)
        return self.apply(mission_id, mutate, actor=actor)

    def task(self, mission_id: str, task_id: str, status: Optional[str] = None, *, actor: str, **fields) -> dict:
        """Create or change one task inside the mission, validating its transition."""
        emitted = []

        def mutate(m):
            emitted.clear()
            task = m["tasks"].get(task_id)
            if task is None:
                task = m["tasks"][task_id] = {"id": task_id, "status": "created", "attempts": 0, "createdAt": time.time()}
                emitted.append(("task.created", {"task": task_id, "agent": fields.get("agent")}, task_id))
            if status and status != task["status"]:
                self.transitions.check("task", task["status"], status)
                emitted.append((f"task.{status}", {"task": task_id, "from": task["status"],
                                                   "agent": fields.get("agent", task.get("agent"))}, task_id))
                task["status"] = status
            task.update(fields)
            task["updatedAt"] = time.time()

        for _ in range(8):
            version = self.get(mission_id)["version"]
            try:
                return self.update(mission_id, version, mutate, actor=actor, events=emitted)
            except ConcurrencyConflict:
                continue
        raise ConcurrencyConflict(f"mission {mission_id}: task {task_id} could not be updated")

    def record(self, mission_id: Optional[str], type: str, data: dict, *, actor: str, task_id: Optional[str] = None,
               causation_id: Optional[str] = None) -> None:
        """Append a domain event that does not change mission state (a message, a tool call)."""
        mission = {"missionId": mission_id, "version": None, "correlationId": None}
        if mission_id:
            try:
                current = self.get(mission_id)
                mission = {"missionId": mission_id, "version": current["version"], "correlationId": current["correlationId"]}
            except NotFound:
                pass
        self._append(mission, type, actor, data, task_id=task_id, causation_id=causation_id)
        self.dispatch()

    def _append(self, mission: dict, type: str, actor: str, data: dict, *, task_id: Optional[str] = None,
                causation_id: Optional[str] = None) -> None:
        self._db.execute(
            "INSERT INTO pantheon_events(id, type, mission_id, task_id, actor, data, state_version, correlation_id, "
            "causation_id, ts) VALUES(?,?,?,?,?,?,?,?,?,?)",
            (new_id("evt"), type, mission.get("missionId"), task_id, actor,
             json.dumps(self._obs.redactor.redact(data), default=str), mission.get("version"),
             mission.get("correlationId"), causation_id, time.time()))

    # -- reactive subscriptions ------------------------------------------
    def subscribe(self, callback: Callable[[dict], None], *, mission_id: Optional[str] = None,
                  types: Optional[Iterable[str]] = None, agent: Optional[str] = None) -> Callable[[], None]:
        """Call ``callback`` for matching events only — nobody gets a broadcast of everything.

        ``agent`` narrows to events that name that agent (as actor or in the payload).
        """
        sub = (callback, mission_id, tuple(types) if types else None, agent)
        with self._lock:
            self._subs.append(sub)

        def close():
            with self._lock:
                if sub in self._subs:
                    self._subs.remove(sub)
        return close

    def dispatch(self) -> int:
        """Deliver committed-but-undispatched events in order (the outbox relay)."""
        if self._db._depth:  # still inside a transaction: the outermost writer dispatches
            return 0
        rows = self._db.query("SELECT * FROM pantheon_events WHERE dispatched = 0 ORDER BY seq LIMIT 500")
        if not rows:
            return 0
        self._db.execute("UPDATE pantheon_events SET dispatched = 1 WHERE seq <= ? AND dispatched = 0", (rows[-1]["seq"],))
        with self._lock:
            subs = list(self._subs)
        for row in rows:
            event = self._event(row)
            self._obs.bus.publish("pantheon." + event["type"], dict(event["data"], missionId=event["missionId"],
                                  taskId=event["taskId"], actor=event["actor"], stateVersion=event["stateVersion"]))
            for callback, mission_id, prefixes, agent in subs:
                if mission_id and event["missionId"] != mission_id:
                    continue
                if prefixes and not any(event["type"] == p or event["type"].startswith(p + ".") for p in prefixes):
                    continue
                if agent and agent != event["actor"] and agent not in (event["data"].get("agent"), event["data"].get("to")):
                    continue
                try:
                    callback(event)
                except Exception:  # a broken subscriber must not break the store
                    import logging

                    logging.getLogger(__name__).exception("mission subscriber failed for %s", event["type"])
        return len(rows)
