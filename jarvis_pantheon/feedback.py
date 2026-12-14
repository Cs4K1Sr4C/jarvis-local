"""Adaptive feedback: what a mission taught, kept as *candidate* lessons.

Outcomes change agent reliability immediately (that is a measurement). Lessons
— "this routing did not work", "this agent pair disagrees often" — change
nothing by themselves: they are stored as candidates with their provenance and
only become trusted, shared knowledge when the operator validates them.
"""

import json
import time
from typing import Optional

from jarvis_core.errors import JarvisError, NotFound, PermissionDenied
from jarvis_core.ids import new_id
from jarvis_pantheon.relevance import words


class FeedbackLoop:
    _MIGRATIONS = ["CREATE TABLE pantheon_lessons (id TEXT PRIMARY KEY, mission_id TEXT, owner TEXT NOT NULL, kind TEXT NOT NULL, "
                   "text TEXT NOT NULL, evidence TEXT NOT NULL, status TEXT NOT NULL, version INTEGER NOT NULL, "
                   "created_at REAL NOT NULL, decided_by TEXT, decided_at REAL)"]

    def __init__(self, runtime, ledger):
        self._rt, self._db, self._ledger = runtime, runtime.db, ledger
        self._db.migrate("pantheon_feedback", self._MIGRATIONS)

    def _add(self, mission_id: str, owner: str, kind: str, text: str, evidence: dict) -> None:
        self._db.execute("INSERT INTO pantheon_lessons VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                         (new_id("lesson"), mission_id, owner, kind, text, json.dumps(evidence, default=str), "candidate", 1,
                          time.time(), None, None))

    def learn(self, mission: dict) -> list:
        """Derive candidate lessons from a finished mission. Each names the agent that owns the improvement."""
        mission_id, tasks, before = mission["missionId"], mission["tasks"], len(self.list())
        intent = mission["objective"]["intent"][:120]
        for node_id, task in tasks.items():
            if task.get("reassigned"):
                self._add(mission_id, "zeus", "routing", f"'{node_id}' had to be reassigned to {str(task.get('agent')).upper()} "
                          f"for objectives like: {intent}", {"task": node_id, "attempts": task.get("attempts")})
            if task["status"] == "failed":
                owner = "ares" if task.get("quarantined") else "athena"
                self._add(mission_id, owner, "security" if task.get("quarantined") else "planning",
                          f"Branch '{node_id}' ({str(task.get('agent')).upper()}) failed: {task.get('error')}",
                          {"task": node_id, "error": task.get("error")})
            if task.get("dissent"):
                self._add(mission_id, "hera", "collaboration", f"Replicas of '{node_id}' disagreed",
                          {"task": node_id, "dissent": task["dissent"][:2]})
        result = mission.get("result") or {}
        if result.get("confidence") is not None and result["confidence"] < 0.5:
            self._add(mission_id, "apollo", "evaluation", f"Low-confidence outcome ({result['confidence']}) for: {intent}",
                      {"uncertainties": result.get("uncertainties", [])[:5]})
        if mission["status"] == "completed" and result.get("confidence", 0) >= 0.7 and len(mission["participants"]) > 1:
            self._add(mission_id, "zeus", "routing", f"Council {', '.join(p.upper() for p in mission['participants'])} "
                      f"completed '{mission['objective'].get('mission_type') or 'general'}' work with confidence "
                      f"{result['confidence']}", {"plan_source": (mission.get("plan") or {}).get("source")})
        return self.list()[: max(0, len(self.list()) - before)]

    def list(self, *, status: Optional[str] = None, limit: int = 100) -> list:
        rows = self._db.query("SELECT * FROM pantheon_lessons ORDER BY created_at DESC LIMIT ?", (limit,))
        out = [{"id": r["id"], "missionId": r["mission_id"], "owner": r["owner"], "kind": r["kind"], "text": r["text"],
                "evidence": json.loads(r["evidence"]), "status": r["status"], "version": r["version"],
                "createdAt": r["created_at"], "decidedBy": r["decided_by"]} for r in rows]
        return [o for o in out if not status or o["status"] == status]

    async def decide(self, lesson_id: str, *, validate: bool, by: str) -> dict:
        """Operator validation: only now does a lesson enter shared Pantheon knowledge."""
        if not self._rt.permissions.is_admin(by):
            raise PermissionDenied("only the operator may validate or reject a lesson")
        row = self._db.query_one("SELECT * FROM pantheon_lessons WHERE id = ?", (lesson_id,))
        if row is None:
            raise NotFound(f"no lesson '{lesson_id}'")
        if row["status"] != "candidate":
            raise JarvisError(f"lesson {lesson_id} is already {row['status']}")
        status = "validated" if validate else "rejected"
        self._db.execute("UPDATE pantheon_lessons SET status=?, decided_by=?, decided_at=? WHERE id=?", (status, by, time.time(), lesson_id))
        self._ledger.append(f"lesson.{status}", by, {"lesson": lesson_id, "owner": row["owner"], "text": row["text"]}, mission_id=row["mission_id"])
        if validate and self._rt.memory is not None:
            self._rt.memory.policy.grant(by, read=["pantheon:knowledge"], write=["pantheon:knowledge"])
            await self._rt.memory.remember(row["text"], kind="note", scope="pantheon:knowledge", principal=by, topic=row["kind"],
                                           provenance={"lesson": lesson_id, "mission": row["mission_id"], "validated_by": by,
                                                       "owner": row["owner"], "version": row["version"]})
        return next(l for l in self.list(limit=500) if l["id"] == lesson_id)

    def relevant(self, objective: str, limit: int = 3) -> list:
        """Validated lessons that share words with the objective (for the planner's context)."""
        tokens = set(words(objective))
        scored = [(len(tokens & set(words(l["text"]))), l) for l in self.list(status="validated")]
        return [l for score, l in sorted(scored, key=lambda p: -p[0]) if score >= 2][:limit]
