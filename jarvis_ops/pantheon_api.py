"""Control API routes for the Pantheon Control Center.

Reads return what the Pantheon's own stores hold; every write goes through the
same services agents and the workflow use, as the ``operator`` principal, and
is recorded in the audit ledger before it takes effect.
"""

from jarvis_core.errors import JarvisError, NotFound, SchemaValidationError
from jarvis_agents.runtime import OPERATOR


class Unavailable(JarvisError):
    code = "unavailable"


def _need(body: dict, *names: str) -> list:
    missing = [n for n in names if body.get(n) in (None, "")]
    if missing:
        raise SchemaValidationError(f"missing field(s): {', '.join(missing)}")
    return [body[n] for n in names]


class PantheonAPI:
    def __init__(self, api):
        self.rt = api.rt
        r = api._route
        r("GET", "/api/pantheon", self.overview)
        r("POST", "/api/pantheon/relevance", self.relevance)
        r("POST", "/api/pantheon/agents", self.register_agent)
        r("GET", "/api/pantheon/agents/{id}", self.agent)
        r("POST", "/api/pantheon/agents/{id}/{verb}", self.agent_action)
        r("GET", "/api/pantheon/missions", self.missions)
        r("POST", "/api/pantheon/missions", self.start_mission)
        r("GET", "/api/pantheon/missions/{id}", self.mission)
        r("POST", "/api/pantheon/missions/{id}/{verb}", self.mission_action)
        r("GET", "/api/pantheon/messages", self.messages)
        r("POST", "/api/pantheon/messages/{id}/redeliver", self.redeliver)
        r("GET", "/api/pantheon/governance", self.governance)
        r("GET", "/api/pantheon/ledger", self.ledger)
        r("GET", "/api/pantheon/hitl", self.hitl)
        r("POST", "/api/pantheon/hitl/{id}", self.decide)
        r("GET", "/api/pantheon/quarantine/{id}", self.quarantined)
        r("POST", "/api/pantheon/quarantine/{id}", self.resolve_quarantine)
        r("POST", "/api/pantheon/policy", self.update_policy)
        r("POST", "/api/pantheon/policy/rollback", self.rollback_policy)
        r("POST", "/api/pantheon/secrets", self.put_secret)
        r("DELETE", "/api/pantheon/secrets/{id}", self.revoke_secret)
        r("POST", "/api/pantheon/lessons/{id}", self.decide_lesson)

    @property
    def p(self):
        if self.rt.pantheon is None:
            raise Unavailable("the Pantheon is disabled (pantheon.enabled = false)")
        return self.rt.pantheon

    def _audit(self, action: str, **detail) -> None:
        """Every manual intervention is written down before it happens."""
        self.p.governance.ledger.append("operator.action", OPERATOR, dict(detail, action=action),
                                        mission_id=detail.get("mission"))

    # -- mesh ------------------------------------------------------------
    async def overview(self, q, b):
        return self.p.snapshot()

    async def relevance(self, q, b):
        (objective,) = _need(b, "objective")
        return self.p.relevance.select(objective, required=b.get("required", ()), exclude=b.get("exclude", ()),
                                       include=b.get("include", ())).to_dict()

    async def register_agent(self, q, b):
        self._audit("agent.register", agent=b.get("id"))
        return self.p.register_agent(b, by=OPERATOR).to_dict()

    async def agent(self, q, b, id):
        p = self.p
        manifest = p.registry.get(id)
        data = next(a for a in p.snapshot()["agents"] if a["id"] == manifest.id)
        data["ledger"] = p.governance.ledger.query(actor=manifest.id, limit=30)
        data["violations"] = [v for v in p.governance.nemesis.findings(200) if v["actor"] == manifest.id]
        data["missions"] = [{"missionId": m["missionId"], "intent": m["objective"]["intent"], "status": m["status"],
                             "tasks": [t for t in m["tasks"].values() if t.get("agent") == manifest.id]}
                            for m in p.store.list(limit=30) if manifest.id in m["participants"]][:10]
        data["messages"] = [m for m in p.bus.history(limit=200)
                            if manifest.id in (m["consumer"], m["envelope"]["source"]["agentId"])][:30]
        return data

    async def agent_action(self, q, b, id, verb):
        p = self.p
        self._audit(f"agent.{verb}", agent=id, reason=b.get("reason"))
        if verb in ("enable", "degrade", "disable"):
            status = {"enable": "active", "degrade": "degraded", "disable": "disabled"}[verb]
            p.registry.set_status(id, status, by=OPERATOR, reason=b.get("reason", "set by operator"))
        elif verb == "quarantine":
            p.governance.quarantine.hold("agent", p.registry.get(id).id, b.get("reason") or "quarantined by operator", by=OPERATOR)
            p.registry.quarantine(id, True, reason=b.get("reason", "quarantined by operator"))
        elif verb == "pardon":
            p.governance.nemesis.pardon(id, by=OPERATOR, is_admin=self.rt.permissions.is_admin)
        else:
            raise NotFound(f"unknown agent action '{verb}'")
        return await self.agent(q, b, id)

    # -- missions --------------------------------------------------------
    async def missions(self, q, b):
        return {"missions": self.p.snapshot()["missions"]}

    async def start_mission(self, q, b):
        _need(b, "intent")
        self._audit("mission.start", intent=b["intent"][:200])
        mission = self.p.workflow.start(b, by=OPERATOR)
        return {"missionId": mission["missionId"], "status": mission["status"]}

    async def mission(self, q, b, id):
        return self.p.mission_view(id)

    async def mission_action(self, q, b, id, verb):
        p = self.p
        self._audit(f"mission.{verb}", mission=id, detail={k: v for k, v in b.items() if k != "changes"})
        if verb == "pause":
            p.workflow.pause(id, by=OPERATOR)
        elif verb == "resume":
            p.workflow.resume(id, by=OPERATOR)
        elif verb == "cancel":
            p.workflow.cancel(id, by=OPERATOR, reason=b.get("reason") or "cancelled by operator")
        elif verb == "replan":
            p.workflow.replan(id, _need(b, "changes")[0], by=OPERATOR)
        elif verb == "rollback":
            p.workflow.rollback(id, _need(b, "checkpoint")[0], by=OPERATOR, force=bool(b.get("force")))
        elif verb == "deliberate":
            return await p.council.deliberate(p.store.get(id), _need(b, "question")[0])
        else:
            raise NotFound(f"unknown mission action '{verb}'")
        return p.mission_view(id)

    # -- communication ---------------------------------------------------
    async def messages(self, q, b):
        p = self.p
        return {"messages": p.bus.history(mission_id=q.get("mission"), correlation_id=q.get("correlation"),
                                          status=q.get("status"), limit=min(int(q.get("limit", 100)), 500)),
                "dead": p.bus.dead_letters(50), "stats": p.bus.snapshot()}

    async def redeliver(self, q, b, id):
        (consumer,) = _need(b, "consumer")
        self._audit("message.redeliver", message=id, consumer=consumer)
        await self.p.bus.redeliver(id, consumer)

    # -- governance ------------------------------------------------------
    async def governance(self, q, b):
        p = self.p
        snapshot = p.governance.snapshot()
        snapshot["policy"]["versions"] = p.governance.themis.versions()
        snapshot["quarantine_history"] = p.governance.quarantine.list(limit=50)
        snapshot["hitl_history"] = p.governance.hitl.list(limit=50)
        snapshot["lessons"] = p.feedback.list(limit=50)
        return snapshot

    async def ledger(self, q, b):
        ledger = self.p.governance.ledger
        return {"records": ledger.query(kind=q.get("kind"), mission_id=q.get("mission"), actor=q.get("actor"),
                                        limit=min(int(q.get("limit", 100)), 500)), "integrity": ledger.verify()}

    async def hitl(self, q, b):
        return {"pending": self.p.governance.hitl.list(pending_only=True), "history": self.p.governance.hitl.list(limit=50)}

    async def decide(self, q, b, id):
        (decision,) = _need(b, "decision")
        return self.p.governance.hitl.resolve(id, decision, by=OPERATOR, note=b.get("note", ""),
                                              changes=b.get("changes"), question=b.get("question"))

    async def quarantined(self, q, b, id):
        self._audit("quarantine.inspect", item=id)
        return self.p.governance.quarantine.get(id)

    async def resolve_quarantine(self, q, b, id):
        return self.p.governance.quarantine.resolve(id, release=bool(b.get("release")), by=OPERATOR, note=b.get("note", ""))

    async def update_policy(self, q, b):
        (rules,) = _need(b, "rules")
        self._audit("policy.update", rules=len(rules))
        version = self.p.governance.themis.update(rules, by=OPERATOR, note=b.get("note", ""))
        return {"version": version, "rules": self.p.governance.themis.rules}

    async def rollback_policy(self, q, b):
        (version,) = _need(b, "version")
        self._audit("policy.rollback", version=version)
        return {"version": self.p.governance.themis.rollback(int(version), by=OPERATOR)}

    async def put_secret(self, q, b):
        name, value = _need(b, "name", "value")
        return self.p.governance.vault.put(name, value, by=OPERATOR, agents=tuple(b.get("agents", ())),
                                           tools=tuple(b.get("tools", ())))

    async def revoke_secret(self, q, b, id):
        self.p.governance.vault.revoke(id, by=OPERATOR)

    async def decide_lesson(self, q, b, id):
        return await self.p.feedback.decide(id, validate=bool(b.get("validate")), by=OPERATOR)
