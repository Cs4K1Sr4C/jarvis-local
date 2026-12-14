"""Human-in-the-loop gate.

An approval approves *one thing*: the contract's binding is a hash of the
operation, actor, resource, inputs, state version and permission scope. When
the approval is used, the binding is recomputed; if anything changed in
between, the approval no longer applies. Nobody connected, or no answer before
the timeout, counts as a rejection.
"""

import asyncio
import json
import time
from typing import Optional

from jarvis_core.errors import JarvisError, NotFound, PermissionDenied
from jarvis_core.ids import new_id
from jarvis_pantheon.contracts import ExecutionContract

DECISIONS = ("approve", "reject", "modify", "pause", "request_info")
BOUNDARIES = ("plan_approval", "high_risk_tool", "sensitive_data", "policy_override", "irreversible",
              "production_release", "final_acceptance", "merge_escalation")


class HITLGate:
    _MIGRATIONS = ["CREATE TABLE pantheon_hitl (id TEXT PRIMARY KEY, boundary TEXT NOT NULL, binding TEXT NOT NULL, "
                   "contract TEXT NOT NULL, summary TEXT NOT NULL, risk TEXT, reasons TEXT, mission_id TEXT, "
                   "state_version INTEGER, status TEXT NOT NULL, decision TEXT, decided_by TEXT, note TEXT, changes TEXT, "
                   "question TEXT, answer TEXT, created_at REAL NOT NULL, decided_at REAL)"]

    def __init__(self, db, obs, ledger, *, is_admin, timeout_s: float):
        self._db, self._obs, self._ledger, self._is_admin, self.timeout_s = db, obs, ledger, is_admin, timeout_s
        db.migrate("pantheon_hitl", self._MIGRATIONS)
        self._waiters: dict = {}
        # Requests left pending by a previous process can no longer be answered by anyone waiting.
        db.execute("UPDATE pantheon_hitl SET status='expired' WHERE status IN ('pending','info_requested','paused')")

    def _row(self, row) -> dict:
        return {"id": row["id"], "boundary": row["boundary"], "binding": row["binding"], "summary": row["summary"],
                "contract": self._obs.redactor.redact(json.loads(row["contract"])), "risk": row["risk"],
                "reasons": json.loads(row["reasons"] or "[]"), "missionId": row["mission_id"],
                "stateVersion": row["state_version"], "status": row["status"], "decision": row["decision"],
                "decidedBy": row["decided_by"], "note": row["note"], "changes": json.loads(row["changes"] or "null"),
                "question": row["question"], "answer": row["answer"], "createdAt": row["created_at"],
                "decidedAt": row["decided_at"]}

    def get(self, request_id: str) -> dict:
        row = self._db.query_one("SELECT * FROM pantheon_hitl WHERE id = ?", (request_id,))
        if row is None:
            raise NotFound(f"no approval request '{request_id}'")
        return self._row(row)

    def list(self, *, pending_only: bool = False, limit: int = 100) -> list:
        rows = self._db.query("SELECT * FROM pantheon_hitl ORDER BY created_at DESC LIMIT ?", (limit,))
        items = [self._row(r) for r in rows]
        return [i for i in items if not pending_only or i["status"] in ("pending", "info_requested", "paused")]

    async def request(self, contract: ExecutionContract, *, boundary: str, summary: str, risk: str = "low",
                      reasons: Optional[list] = None, timeout_s: Optional[float] = None) -> dict:
        """Ask a human and wait. Returns the resolved request; ``status`` is the outcome."""
        request_id = new_id("hitl")
        self._db.execute(
            "INSERT INTO pantheon_hitl(id, boundary, binding, contract, summary, risk, reasons, mission_id, state_version, "
            "status, created_at) VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (request_id, boundary, contract.binding, json.dumps(contract.to_dict(), default=str), summary, risk,
             json.dumps(reasons or []), contract.mission_id, contract.state_version, "pending", time.time()))
        future = asyncio.get_running_loop().create_future()
        self._waiters[request_id] = (asyncio.get_running_loop(), future)
        self._ledger.append("approval.requested", contract.actor, {"id": request_id, "boundary": boundary,
                            "binding": contract.binding, "operation": contract.operation, "risk": risk},
                            mission_id=contract.mission_id, correlation_id=contract.correlation_id)
        self._obs.emit("pantheon.hitl.requested", {"id": request_id, "boundary": boundary, "summary": summary,
                                                   "risk": risk, "missionId": contract.mission_id})
        try:
            await asyncio.wait_for(future, timeout_s or self.timeout_s)
        except asyncio.TimeoutError:
            self._finish(request_id, "expired", "reject", "system", "no decision before the timeout")
        finally:
            self._waiters.pop(request_id, None)
        return self.get(request_id)

    def _finish(self, request_id: str, status: str, decision: str, by: str, note: str, changes=None) -> None:
        self._db.execute("UPDATE pantheon_hitl SET status=?, decision=?, decided_by=?, note=?, changes=?, decided_at=? WHERE id=?",
                         (status, decision, by, note, json.dumps(changes) if changes is not None else None, time.time(), request_id))
        request = self.get(request_id)
        self._ledger.append("approval." + status, by, {"id": request_id, "decision": decision, "binding": request["binding"],
                            "note": note, "changes": changes}, mission_id=request["missionId"])
        self._obs.emit("pantheon.hitl.resolved", {"id": request_id, "status": status, "decision": decision, "by": by,
                                                  "missionId": request["missionId"]})

    def resolve(self, request_id: str, decision: str, *, by: str, note: str = "", changes: Optional[dict] = None,
                question: Optional[str] = None) -> dict:
        """Record a human decision. Thread-safe: called from the control API."""
        if decision not in DECISIONS:
            raise JarvisError(f"decision must be one of {DECISIONS}")
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may decide an approval request")
        request = self.get(request_id)
        if request["status"] not in ("pending", "info_requested", "paused"):
            raise JarvisError(f"request {request_id} is already {request['status']}")
        if decision == "request_info":
            self._db.execute("UPDATE pantheon_hitl SET status='info_requested', question=? WHERE id=?", (question or note, request_id))
            self._obs.emit("pantheon.hitl.info_requested", {"id": request_id, "question": question or note})
            return self.get(request_id)
        if decision == "pause":
            self._db.execute("UPDATE pantheon_hitl SET status='paused', note=? WHERE id=?", (note, request_id))
            self._obs.emit("pantheon.hitl.paused", {"id": request_id, "missionId": request["missionId"]})
            return self.get(request_id)
        if decision == "modify" and not isinstance(changes, dict):
            raise JarvisError("a 'modify' decision needs the changed inputs")
        status = {"approve": "approved", "reject": "rejected", "modify": "modified"}[decision]
        self._finish(request_id, status, decision, by, note, changes)
        waiter = self._waiters.get(request_id)
        if waiter is not None:
            loop, future = waiter
            loop.call_soon_threadsafe(lambda: future.done() or future.set_result(status))
        return self.get(request_id)

    def answer(self, request_id: str, answer: str, *, by: str) -> dict:
        """The requester supplies the information a human asked for; the request is pending again."""
        self._db.execute("UPDATE pantheon_hitl SET status='pending', answer=? WHERE id=? AND status='info_requested'", (answer, request_id))
        self._obs.emit("pantheon.hitl.requested", {"id": request_id, "answer": True, "by": by})
        return self.get(request_id)

    def covers(self, request: dict, contract: ExecutionContract) -> bool:
        """Is this approval for exactly this operation, context version and scope?"""
        return request["status"] in ("approved", "modified") and request["binding"] == contract.binding \
            and request["stateVersion"] == contract.state_version

    def cancel_mission(self, mission_id: str, reason: str) -> int:
        """THANATOS: a terminated mission's open requests are closed, not left to be approved later."""
        rows = self._db.query("SELECT id FROM pantheon_hitl WHERE mission_id = ? AND status IN ('pending','info_requested','paused')", (mission_id,))
        for row in rows:
            self._finish(row["id"], "cancelled", "reject", "thanatos", reason)
            waiter = self._waiters.get(row["id"])
            if waiter is not None:
                loop, future = waiter
                loop.call_soon_threadsafe(lambda f=future: f.done() or f.set_result("cancelled"))
        return len(rows)
