"""The guardian mechanisms: HYPNOS, HECATE, NEMESIS and THANATOS.

These are control services, not agents — they hold no model, take no tasks
and are not in the agent registry. (THEMIS, the fifth guardian, is the policy
engine in ``policy.py``.)
"""

import time
from collections import deque
from typing import Optional

from jarvis_core.errors import BudgetExceeded, PermissionDenied
from jarvis_pantheon.contracts import ExecutionContract, PantheonMessage

PROTECTED_MESSAGES = ("decision.approved", "decision.rejected", "mission.completed", "mission.cancelled",
                      "policy.", "grant.", "quarantine.released")
AUTHORISED_SOURCES = ("workflow", "governance", "operator", "pantheon")


class Hypnos:
    """Rest & throttling: rate limits, cooldowns and per-mission execution budgets."""

    def __init__(self, obs, *, rate_per_minute: int):
        self._obs, self.rate = obs, rate_per_minute
        self._calls: dict = {}
        self._cooldowns: dict = {}
        self._budgets: dict = {}

    def admit(self, contract: ExecutionContract) -> None:
        """Raise :class:`BudgetExceeded` when the actor must rest or the mission has spent its budget."""
        now = time.monotonic()
        until = self._cooldowns.get(contract.actor, 0)
        if until > now:
            raise BudgetExceeded(f"{contract.actor} is cooling down for another {until - now:.1f}s")
        window = self._calls.setdefault(contract.actor, deque())
        while window and now - window[0] > 60.0:
            window.popleft()
        if len(window) >= self.rate:
            raise BudgetExceeded(f"{contract.actor} exceeded {self.rate} governed operations per minute")
        window.append(now)
        budget = self._budgets.get(contract.mission_id or "")
        if budget:
            if budget.get("deadline") and time.time() > budget["deadline"]:
                raise BudgetExceeded("the mission deadline has passed")
            for key in ("operations", "tool_calls", "tokens"):
                limit = budget.get("max_" + key)
                if limit is not None and budget["used"].get(key, 0) >= limit:
                    raise BudgetExceeded(f"the mission spent its {key.replace('_', ' ')} budget ({limit})")
            budget["used"]["operations"] = budget["used"].get("operations", 0) + 1
            if contract.operation == "tool.invoke":
                budget["used"]["tool_calls"] = budget["used"].get("tool_calls", 0) + 1

    def cooldown(self, actor: str, seconds: float, reason: str = "") -> None:
        self._cooldowns[actor] = time.monotonic() + seconds
        self._obs.emit("pantheon.guardian.hypnos", {"actor": actor, "cooldown_s": seconds, "reason": reason})

    def budget(self, mission_id: str, **limits) -> dict:
        self._budgets[mission_id] = dict(limits, used={})
        return self._budgets[mission_id]

    def charge(self, mission_id: str, **amounts) -> None:
        budget = self._budgets.get(mission_id)
        if budget:
            for key, value in amounts.items():
                budget["used"][key] = budget["used"].get(key, 0) + (value or 0)

    def usage(self, mission_id: str) -> dict:
        budget = self._budgets.get(mission_id, {})
        return {"limits": {k: v for k, v in budget.items() if k != "used"}, "used": dict(budget.get("used", {}))}

    def release(self, mission_id: str) -> None:
        self._budgets.pop(mission_id, None)


class Hecate:
    """Boundaries & transitions: who may say what across a trust boundary."""

    def __init__(self, shield, quarantine, nemesis, risk):
        self._shield, self._quarantine, self._nemesis, self._risk = shield, quarantine, nemesis, risk

    def cross(self, message: PantheonMessage) -> None:
        """Bus inspector. Raises :class:`PermissionDenied` to stop a message at the boundary."""
        source = message.source["agentId"]
        if any(message.type == p or message.type.startswith(p) for p in PROTECTED_MESSAGES) and source not in AUTHORISED_SOURCES:
            self._nemesis.violation(source, "protected_message", f"tried to publish '{message.type}'", mission_id=message.missionId)
            raise PermissionDenied(f"'{message.type}' can only be published by an authorised component, not by {source}")
        findings = self._shield.inspect(message.payload, origin=f"message:{source}")
        untrusted = message.security["trustLevel"] == "untrusted"
        if findings and (untrusted or any(f["kind"] == "secret_leak" for f in findings)):
            if self._shield.worst(findings) == "high":
                self._quarantine.hold("message", message.id, "the message failed the prompt shield", findings=findings,
                                      content=message.to_dict(), mission_id=message.missionId, by="hecate")
                self._risk.taint(message.missionId, 0.3, "a message was quarantined")
                raise PermissionDenied(f"message {message.id} was quarantined: " + ", ".join(sorted({f['kind'] for f in findings})))
        if untrusted:
            self._risk.taint(message.missionId, 0.1, "untrusted content entered the mission")

    def handoff(self, text: str, *, source: str, trusted: bool) -> str:
        """Prepare content for another agent's context: untrusted text is fenced and labelled."""
        return text if trusted else self._shield.wrap(text, source=source)


class Nemesis:
    """Accountability & sanctions: violations are recorded, counted and answered."""

    def __init__(self, obs, ledger, registry, hypnos: Hypnos, *, limit: int):
        self._obs, self._ledger, self._registry, self._hypnos, self.limit = obs, ledger, registry, hypnos, limit
        self._violations: dict = {}
        self.sanctions: list = []

    def count(self, actor: str) -> int:
        return len(self._violations.get(actor, ()))

    def violation(self, actor: str, kind: str, detail: str, *, mission_id: Optional[str] = None, severity: str = "medium") -> dict:
        record = {"actor": actor, "kind": kind, "detail": detail, "severity": severity, "missionId": mission_id, "ts": time.time()}
        self._violations.setdefault(actor, []).append(record)
        self._ledger.append("violation", "nemesis", record, mission_id=mission_id)
        self._obs.emit("pantheon.guardian.nemesis", record)
        if actor in self._registry.ids() and (self.count(actor) >= self.limit or severity == "critical"):
            self.sanction(actor, f"{self.count(actor)} violations (limit {self.limit})" if severity != "critical" else detail)
        return record

    def sanction(self, actor: str, reason: str) -> None:
        """Revoke the agent's ability to act until the operator reviews it."""
        if self._registry.health(actor).quarantined:
            return
        self._registry.quarantine(actor, True, reason=reason)
        self._hypnos.cooldown(actor, 60.0, reason)
        sanction = {"actor": actor, "action": "quarantined", "reason": reason, "ts": time.time()}
        self.sanctions.append(sanction)
        self._ledger.append("sanction", "nemesis", sanction)
        self._obs.emit("pantheon.security.threat.detected", {"agent": actor, "reason": reason, "escalated": True})

    def pardon(self, actor: str, *, by: str, is_admin) -> None:
        if not is_admin(by):
            raise PermissionDenied("only the operator may lift a sanction")
        self._violations.pop(actor, None)
        self._registry.quarantine(actor, False, reason=f"pardoned by {by}")
        self._ledger.append("sanction.lifted", by, {"actor": actor})

    def findings(self, limit: int = 100) -> list:
        records = [r for items in self._violations.values() for r in items]
        return sorted(records, key=lambda r: -r["ts"])[:limit]


class Thanatos:
    """Termination & finality: stop everything a mission owns, release it, and seal the record."""

    def __init__(self, obs, ledger):
        self._obs, self._ledger = obs, ledger
        self._cleanups: dict = {}
        self._sealed: set = set()

    def on_end(self, mission_id: str, cleanup) -> None:
        """Register something that must be released when the mission ends, however it ends."""
        self._cleanups.setdefault(mission_id, []).append(cleanup)

    def release(self, mission_id: str, *, outcome: str, actor: str, reason: str = "", result_digest: Optional[str] = None) -> dict:
        """Run every registered cleanup exactly once and write the final ledger entry."""
        if mission_id in self._sealed:
            return {"mission": mission_id, "already_sealed": True}
        self._sealed.add(mission_id)
        errors = []
        for cleanup in reversed(self._cleanups.pop(mission_id, [])):
            try:
                cleanup()
            except Exception as exc:  # cleanup must finish even if one step fails
                errors.append(f"{type(exc).__name__}: {exc}")
        record = {"mission": mission_id, "outcome": outcome, "reason": reason, "result": result_digest, "cleanup_errors": errors}
        self._ledger.append("mission.sealed", actor, record, mission_id=mission_id)
        self._obs.emit("pantheon.guardian.thanatos", record)
        return record
