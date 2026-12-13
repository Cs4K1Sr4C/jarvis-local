"""Risk Guard: contextual, continuously recalculated execution risk.

Risk is not a property of a tool; it is a property of *this* call, by *this*
actor, with *these* inputs, in a mission that has *this* history. The guard
adds up explainable factors, maps the total onto four levels and names the
safeguards each level demands:

====== ==========================================
low    continue and monitor
medium add safeguards and verification
high   require human approval (configurable)
critical block, isolate and escalate
====== ==========================================
"""

import time
from collections import deque
from typing import Optional

from jarvis_pantheon.contracts import RISK_LEVELS, ExecutionContract

_SIDE = {"none": 0.0, "read": 0.08, "write": 0.32, "external": 0.45}
_CLASS = {"public": 0.0, "internal": 0.0, "confidential": 0.12, "secret": 0.28}
_BASE = {"low": 0.0, "medium": 0.12, "high": 0.3, "critical": 0.5}
THRESHOLDS = ((0.85, "critical"), (0.55, "high"), (0.3, "medium"))
SAFEGUARDS = {
    "low": ["monitor"],
    "medium": ["monitor", "checkpoint_before", "verify_result"],
    "high": ["monitor", "checkpoint_before", "verify_result", "human_approval"],
    "critical": ["block", "isolate", "escalate"],
}


def level_of(score: float) -> str:
    return next((name for floor, name in THRESHOLDS if score >= floor), "low")


def at_least(level: str, floor: str) -> bool:
    return RISK_LEVELS.index(level) >= RISK_LEVELS.index(floor)


class RiskGuard:
    def __init__(self, obs, *, violations=None, health=None):
        self._obs = obs
        self._violations = violations or (lambda actor: 0)
        self._health = health or (lambda actor: "active")
        self._missions: dict = {}  # mission id → {"taint": float, "history": deque, "writers": {resource: branch}}

    def _mission(self, mission_id: Optional[str]) -> dict:
        return self._missions.setdefault(mission_id or "-", {"taint": 0.0, "history": deque(maxlen=50), "writers": {},
                                                             "base": "low", "uncertainty": 0.0})

    # -- signals that change later assessments ---------------------------
    def set_base(self, mission_id: str, level: str) -> None:
        self._mission(mission_id)["base"] = level if level in RISK_LEVELS else "low"

    def taint(self, mission_id: Optional[str], amount: float, reason: str) -> None:
        """Untrusted or suspicious material entered the mission: later side effects get riskier."""
        state = self._mission(mission_id)
        state["taint"] = min(0.6, state["taint"] + amount)
        self._obs.emit("pantheon.risk.changed", {"missionId": mission_id, "reason": reason, "taint": state["taint"]})

    def uncertainty(self, mission_id: Optional[str], value: float) -> None:
        self._mission(mission_id)["uncertainty"] = max(0.0, min(1.0, value))

    def writing(self, mission_id: Optional[str], resource: str, branch: Optional[str], active: bool) -> None:
        writers = self._mission(mission_id)["writers"]
        if active:
            writers.setdefault(resource, set()).add(branch)
        else:
            writers.get(resource, set()).discard(branch)

    def forget(self, mission_id: str) -> None:
        self._missions.pop(mission_id, None)

    # -- assessment -------------------------------------------------------
    def assess(self, contract: ExecutionContract, *, findings: Optional[list] = None) -> dict:
        state = self._mission(contract.mission_id)
        factors = []

        def add(name: str, weight: float) -> None:
            if weight > 0:
                factors.append({"factor": name, "weight": round(weight, 3)})

        add(f"side effects: {contract.side_effects}", _SIDE.get(contract.side_effects, 0.3))
        add("irreversible", 0.4 if contract.irreversible else 0.0)
        add(f"classification: {contract.classification}", _CLASS.get(contract.classification, 0.0))
        add(f"mission risk class: {state['base']}", _BASE[state["base"]])
        acts = contract.side_effects in ("write", "external")
        add("untrusted material in this mission", state["taint"] if acts else state["taint"] * 0.25)
        add("uncertain upstream results", 0.15 * state["uncertainty"] if acts else 0.0)
        for finding in findings or ():
            add(f"shield: {finding['kind']}", {"high": 0.6, "medium": 0.25, "low": 0.1}[finding["severity"]])
        add("actor has prior violations", min(0.3, 0.1 * self._violations(contract.actor)))
        add("actor is degraded", 0.1 if self._health(contract.actor) == "degraded" else 0.0)
        others = {b for b in state["writers"].get(contract.resource or "", ()) if b != contract.branch_id}
        add("conflicting concurrent writer", 0.3 if acts and others else 0.0)
        add("declared risk: " + contract.risk, _BASE.get(contract.risk, 0.0) if contract.risk != state["base"] else 0.0)

        score = min(1.0, sum(f["weight"] for f in factors))
        level = level_of(score)
        state["history"].append((time.time(), score))
        return {"score": round(score, 3), "level": level, "factors": factors, "safeguards": SAFEGUARDS[level]}

    def mission_level(self, mission_id: str) -> str:
        """The mission's current risk: the worst of its recent operations and its standing signals."""
        state = self._mission(mission_id)
        recent = max((s for _, s in list(state["history"])[-10:]), default=0.0)
        return level_of(max(recent, _BASE[state["base"]] + state["taint"]))
