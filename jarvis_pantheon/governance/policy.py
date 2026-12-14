"""THEMIS — the policy engine.

A policy is an ordered, versioned list of rules. A rule matches attributes of
an :class:`ExecutionContract` (who, what operation, which resource, what side
effects, how risky, how sensitive) and says allow, deny or require_approval.
Role-based control comes from matching the actor's role or layer; attribute-
based control from everything else. Deny beats require_approval beats allow,
so adding a rule can only tighten a decision unless it is an explicit override.

Inheritance: global rules apply to everything; a mission may add rules of its
own, but mission rules may only deny or require approval — a mission cannot
talk itself into more authority than the global policy gives.
"""

import fnmatch
import json
import time
from typing import Optional

from jarvis_core.errors import JarvisError, PermissionDenied
from jarvis_core.schema import validate
from jarvis_pantheon.contracts import CLASSIFICATIONS, RISK_LEVELS, ExecutionContract

RULE_SCHEMA = {
    "type": "object", "required": ["id", "effect", "reason"], "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "minLength": 2}, "effect": {"enum": ["allow", "deny", "require_approval"]},
        "reason": {"type": "string", "minLength": 4}, "override": {"type": "boolean", "default": False},
        "match": {"type": "object", "default": {}, "additionalProperties": False, "properties": {
            "operation": {"type": "string"}, "actor": {"type": "string"}, "role": {"type": "string"},
            "resource": {"type": "string"}, "side_effects": {"type": "array", "items": {"type": "string"}},
            "risk_at_least": {"enum": list(RISK_LEVELS)}, "classification_at_least": {"enum": list(CLASSIFICATIONS)},
            "irreversible": {"type": "boolean"}, "self_approval": {"type": "boolean"}}},
    },
}

DEFAULT_RULES = [
    {"id": "governance-is-not-self-service", "effect": "deny", "match": {"operation": "policy.*", "role": "agent"},
     "reason": "No agent may alter governance policy; only the operator can."},
    {"id": "no-self-granted-privilege", "effect": "deny", "match": {"operation": "grant.*", "role": "agent"},
     "reason": "No agent may grant itself or another agent additional privileges."},
    {"id": "separation-of-duties", "effect": "deny", "match": {"self_approval": True},
     "reason": "The author of an operation cannot be the one who approves it."},
    {"id": "publishing-tools-is-the-operators-call", "effect": "deny",
     "match": {"operation": "tool.invoke", "resource": "forge_publish_tool", "role": "agent"},
     "reason": "Agents may draft and test tools; publishing needs the operator."},
    {"id": "trusted-knowledge-is-promoted-not-written", "effect": "deny",
     "match": {"operation": "memory.write", "resource": "pantheon:*", "role": "agent"},
     "reason": "Shared Pantheon knowledge is written only through governed promotion."},
    {"id": "irreversible-needs-a-human", "effect": "require_approval", "match": {"irreversible": True},
     "reason": "Irreversible operations require human approval."},
    {"id": "production-release-needs-a-human", "effect": "require_approval", "match": {"operation": "release.*"},
     "reason": "Production releases require human approval."},
    {"id": "secret-data-needs-a-human", "effect": "require_approval",
     "match": {"classification_at_least": "secret", "side_effects": ["write", "external"]},
     "reason": "Acting on secret-classified data requires human approval."},
    {"id": "policy-override-needs-a-human", "effect": "require_approval", "match": {"operation": "override.*"},
     "reason": "Overriding a policy decision requires human approval."},
]


def _at_least(scale: tuple, value: str, floor: str) -> bool:
    return scale.index(value if value in scale else scale[0]) >= scale.index(floor)


class PolicyEngine:
    _MIGRATIONS = ["CREATE TABLE pantheon_policies (version INTEGER PRIMARY KEY, rules TEXT NOT NULL, "
                   "created_by TEXT NOT NULL, note TEXT, ts REAL NOT NULL)"]

    def __init__(self, db, *, is_admin, role_of):
        self._db, self._is_admin, self._role_of = db, is_admin, role_of
        db.migrate("pantheon_policy", self._MIGRATIONS)
        self._mission_rules: dict = {}
        row = db.query_one("SELECT version, rules FROM pantheon_policies ORDER BY version DESC LIMIT 1")
        if row is None:
            self._store(DEFAULT_RULES, "system", "default policy")
        else:
            self.version, self.rules = row["version"], json.loads(row["rules"])

    def _store(self, rules: list, by: str, note: str) -> None:
        clean = [validate(dict(r), RULE_SCHEMA, path="rule", coerce=True) for r in rules]
        ids = [r["id"] for r in clean]
        if len(set(ids)) != len(ids):
            raise JarvisError("policy rule ids must be unique")
        row = self._db.query_one("SELECT MAX(version) AS v FROM pantheon_policies")
        self.version = (row["v"] or 0) + 1
        self.rules = clean
        self._db.execute("INSERT INTO pantheon_policies VALUES(?,?,?,?,?)", (self.version, json.dumps(clean), by, note, time.time()))

    # -- administration ---------------------------------------------------
    def update(self, rules: list, *, by: str, note: str = "") -> int:
        """Publish a new policy version. Operator only — this is the rule agents cannot reach."""
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may change governance policy")
        self._store(rules, by, note)
        return self.version

    def rollback(self, version: int, *, by: str) -> int:
        row = self._db.query_one("SELECT rules FROM pantheon_policies WHERE version = ?", (version,))
        if row is None:
            raise JarvisError(f"no policy version {version}")
        return self.update(json.loads(row["rules"]), by=by, note=f"rollback to version {version}")

    def versions(self) -> list:
        return [{"version": r["version"], "by": r["created_by"], "note": r["note"], "ts": r["ts"],
                 "rules": len(json.loads(r["rules"]))}
                for r in self._db.query("SELECT * FROM pantheon_policies ORDER BY version DESC LIMIT 50")]

    def constrain(self, mission_id: str, rules: list) -> None:
        """Mission-level rules: they inherit the global policy and may only tighten it."""
        clean = [validate(dict(r), RULE_SCHEMA, path="rule", coerce=True) for r in rules]
        if any(r["effect"] == "allow" for r in clean):
            raise PermissionDenied("a mission may add restrictions, not permissions")
        self._mission_rules[mission_id] = clean

    def release(self, mission_id: str) -> None:
        self._mission_rules.pop(mission_id, None)

    # -- evaluation -------------------------------------------------------
    def _matches(self, match: dict, contract: ExecutionContract, role: str, risk: str) -> bool:
        if "operation" in match and not fnmatch.fnmatchcase(contract.operation, match["operation"]):
            return False
        if "actor" in match and not fnmatch.fnmatchcase(contract.actor, match["actor"]):
            return False
        if "role" in match and match["role"] != role:
            return False
        if "resource" in match and not fnmatch.fnmatchcase(contract.resource or "", match["resource"]):
            return False
        if "side_effects" in match and contract.side_effects not in match["side_effects"]:
            return False
        if "risk_at_least" in match and not _at_least(RISK_LEVELS, risk, match["risk_at_least"]):
            return False
        if "classification_at_least" in match and not _at_least(CLASSIFICATIONS, contract.classification, match["classification_at_least"]):
            return False
        if "irreversible" in match and contract.irreversible != match["irreversible"]:
            return False
        if "self_approval" in match:
            author = contract.inputs.get("author") if isinstance(contract.inputs, dict) else None
            is_self = contract.operation.endswith((".approve", ".accept")) and author is not None and author == contract.actor
            if is_self != match["self_approval"]:
                return False
        return True

    def evaluate(self, contract: ExecutionContract, *, risk: str = "low") -> dict:
        """Decide and explain. Returns ``{decision, matched: [{id, effect, reason, scope}], policy_version}``."""
        role = self._role_of(contract.actor)
        matched = []
        scoped = [(r, "global") for r in self.rules] + [(r, "mission") for r in self._mission_rules.get(contract.mission_id or "", ())]
        for rule, scope in scoped:
            if self._matches(rule.get("match", {}), contract, role, risk):
                matched.append({"id": rule["id"], "effect": rule["effect"], "reason": rule["reason"], "scope": scope,
                                "override": rule.get("override", False)})
        override = next((m for m in matched if m["override"] and m["scope"] == "global"), None)
        if override:
            decision = override["effect"]
        elif any(m["effect"] == "deny" for m in matched):
            decision = "deny"
        elif any(m["effect"] == "require_approval" for m in matched):
            decision = "require_approval"
        else:
            decision = "allow"
        return {"decision": decision, "matched": matched, "policy_version": self.version, "role": role,
                "reasons": [m["reason"] for m in matched if m["effect"] == decision] or ["no rule restricts this operation"]}
