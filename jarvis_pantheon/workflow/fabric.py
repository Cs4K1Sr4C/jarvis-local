"""The Workflow Fabric: the seven-stage mission lifecycle.

    Objective Packet → Council Formation → Plan Graph → Parallel Execute
        → Merge → Govern → Response Synthesis

The fabric owns the order of the stages and nothing else. Each stage is a
separate service; they do not call into one another's internals — they read
and write the versioned mission state and publish typed events. Governance is
not a stage that runs once: every stage asks the Governance Fabric before it
does anything protected, and the tool engine asks again for every tool call.
"""

import asyncio
import time
from typing import Optional

from jarvis_core.errors import Cancelled, JarvisError, PermissionDenied, SchemaValidationError
from jarvis_core.schema import validate
from jarvis_pantheon.contracts import RISK_LEVELS, ExecutionContract, digest
from jarvis_pantheon.governance.risk import at_least
from jarvis_pantheon.state import TERMINAL
from jarvis_pantheon.workflow.branches import MissionControl
from jarvis_pantheon.workflow.plan import PLAN_PROMPT, PlanGraph, derive_plan, parse_plan

PACKET_SCHEMA = {
    "type": "object", "required": ["intent"], "additionalProperties": False,
    "properties": {
        "intent": {"type": "string", "minLength": 2, "maxLength": 8000},
        "constraints": {"type": "array", "items": {"type": "string"}, "default": []},
        "requirements": {"type": "array", "items": {"type": "string"}, "default": []},
        "success_criteria": {"type": "array", "items": {"type": "string"}, "default": []},
        "context": {"type": "string", "default": ""},
        "risk": {"enum": list(RISK_LEVELS) + [None], "default": None},
        "required_capabilities": {"type": "array", "items": {"type": "string"}, "default": []},
        "include": {"type": "array", "items": {"type": "string"}, "default": []},
        "exclude": {"type": "array", "items": {"type": "string"}, "default": []},
        "mission_type": {"type": ["string", "null"], "default": None},
        "merge": {"enum": ["exact", "smart", "reviewer", "escalation", None], "default": None},
        "plan": {"type": ["array", "null"], "default": None},
        "policy": {"type": "array", "default": []},
        "plan_approval": {"type": "boolean", "default": False},
        "requires_acceptance": {"type": "boolean", "default": False},
        "deliberate": {"type": "boolean", "default": False},
        "thread_id": {"type": ["string", "null"], "default": None},
        "budget": {"type": "object", "default": {}},
    },
}
_RISKY = (("high", ("delete", "drop ", "wipe", "production", "deploy", "payment", "transfer", "credential", "password")),
          ("medium", ("send", "publish", "install", "modify", "change", "update", "email", "write to")))


class WorkflowFabric:
    def __init__(self, runtime, *, store, registry, relevance, council, runner, governance, checkpoints, branches, merge,
                 synthesizer, feedback, config):
        self._rt, self.store, self.registry, self.relevance, self.council = runtime, store, registry, relevance, council
        self.runner, self.governance, self.checkpoints, self.branches = runner, governance, checkpoints, branches
        self.merge, self.synthesizer, self.feedback, self.config = merge, synthesizer, feedback, config
        self._controls: dict = {}
        self._runners: dict = {}
        governance.on_wait.append(self._on_wait)

    # -- stage 1: objective packet ---------------------------------------
    def packet(self, objective) -> dict:
        """Normalise free text or a dict into a validated Objective Packet with a risk class."""
        packet = validate({"intent": objective} if isinstance(objective, str) else dict(objective), PACKET_SCHEMA,
                          path="objective", coerce=True)
        packet["intent"] = packet["intent"].strip()
        if packet["risk"] is None:
            text = packet["intent"].lower()
            packet["risk"] = next((level for level, hints in _RISKY if any(h in text for h in hints)), "low")
            if self.governance.shield.inspect(packet["intent"] + "\n" + packet["context"], origin="objective"):
                packet["risk"] = max(packet["risk"], "medium", key=RISK_LEVELS.index)
        packet["mission_type"] = packet["mission_type"] or self.relevance.mission_type(packet["intent"])
        return packet

    # -- entry points ----------------------------------------------------
    def create(self, objective, *, by: str) -> dict:
        packet = self.packet(objective)
        deadline = time.time() + float(packet["budget"].get("deadline_s", self.config.mission_deadline_s))
        mission = self.store.create(packet, actor=by, budget=dict(packet["budget"], deadline=deadline))
        mission_id = mission["missionId"]
        self.governance.ledger.append("mission.created", by, {"objective": packet["intent"], "risk": packet["risk"],
                                                              "type": packet["mission_type"]},
                                      mission_id=mission_id, correlation_id=mission["correlationId"])
        self.governance.hypnos.budget(mission_id, deadline=deadline, max_tool_calls=packet["budget"].get("max_tool_calls"),
                                      max_tokens=packet["budget"].get("max_tokens"),
                                      max_operations=packet["budget"].get("max_operations"))
        self.governance.risk.set_base(mission_id, packet["risk"])
        if packet["policy"]:
            self.governance.themis.constrain(mission_id, packet["policy"])
        self._controls[mission_id] = MissionControl()
        thanatos = self.governance.thanatos
        thanatos.on_end(mission_id, lambda: self.governance.hypnos.release(mission_id))
        thanatos.on_end(mission_id, lambda: self.governance.themis.release(mission_id))
        thanatos.on_end(mission_id, lambda: self.governance.risk.forget(mission_id))
        thanatos.on_end(mission_id, lambda: self.runner.cancel(mission_id, "mission ended"))
        thanatos.on_end(mission_id, lambda: self.runner.bus._groups.pop(f"mission:{mission_id}", None))
        thanatos.on_end(mission_id, lambda: self.governance.hitl.cancel_mission(mission_id, "mission ended"))
        thanatos.on_end(mission_id, lambda: self._controls.pop(mission_id, None))
        return mission

    def start(self, objective, *, by: str) -> dict:
        """Create a mission and run it in the background."""
        mission = self.create(objective, by=by)
        self._spawn(mission["missionId"])
        return mission

    def _spawn(self, mission_id: str) -> None:
        runner = asyncio.ensure_future(self.run(mission_id))
        self._runners[mission_id] = runner
        runner.add_done_callback(lambda _t: self._runners.pop(mission_id, None))

    async def wait(self, mission_id: str, timeout: Optional[float] = None) -> dict:
        runner = self._runners.get(mission_id)
        if runner is not None:
            await asyncio.wait([runner], timeout=timeout)
        return self.store.get(mission_id)

    def active(self) -> list:
        return list(self._runners)

    # -- the lifecycle ---------------------------------------------------
    async def run(self, mission_id: str) -> dict:
        control = self._controls.setdefault(mission_id, MissionControl())
        outcome, reason = "failed", ""
        with self._rt.obs.span("mission", "mission", new_trace=True, mission_id=mission_id) as scope:
            try:
                mission = self.store.get(mission_id)
                if mission["stage"] in ("objective", "council"):
                    await self._council(mission_id)
                    await control.gate()
                if self.store.get(mission_id)["stage"] in ("council", "plan"):
                    await self._plan(mission_id)
                await control.gate()
                await self._execute(mission_id, control)
                canonical = await self._merge(mission_id)
                await self._govern(mission_id, canonical)
                mission = await self._synthesize(mission_id, canonical)
                outcome = "completed"
                return mission
            except (Cancelled, asyncio.CancelledError) as exc:
                outcome, reason = "cancelled", str(exc) or "cancelled"
                self._end(mission_id, "cancelled", reason)
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return self.store.get(mission_id)
            except Exception as exc:
                reason = f"{type(exc).__name__}: {exc}" if not isinstance(exc, JarvisError) else str(exc)
                scope.fail(reason)
                self._end(mission_id, "failed", reason)
                return self.store.get(mission_id)
            finally:
                mission = self.store.get(mission_id)
                self.checkpoints.save(mission, note=f"final: {mission['status']}")
                self.feedback.learn(mission)
                self.governance.thanatos.release(mission_id, outcome=mission["status"], actor="workflow", reason=reason,
                                                 result_digest=digest(mission.get("result")) if mission.get("result") else None)

    def _end(self, mission_id: str, status: str, reason: str) -> None:
        mission = self.store.get(mission_id)
        if mission["status"] in TERMINAL:
            return

        def mutate(m):
            m["status"], m["error"] = status, reason
            for task in m["tasks"].values():
                if task["status"] in ("running", "ready", "retrying", "waiting", "suspended", "created", "blocked", "escalated"):
                    task["status"], task["error"] = "cancelled", task.get("error") or reason
        self.store.apply(mission_id, mutate, actor="workflow")

    def _on_wait(self, mission_id: str, waiting: bool) -> None:
        """Governance is waiting for a human: the mission says so, and says when it stops waiting."""
        try:
            mission = self.store.get(mission_id)
        except JarvisError:
            return
        if waiting and mission["status"] in ("planning", "executing", "evaluating"):
            self.store.apply(mission_id, lambda m: m.update(status="waiting", resumeTo=mission["status"]), actor="governance")
        elif not waiting and mission["status"] == "waiting" and not any(
                r["missionId"] == mission_id for r in self.governance.hitl.list(pending_only=True)):
            self.store.apply(mission_id, lambda m: m.update(status=m.pop("resumeTo", "executing")), actor="governance")

    # -- stage 2: council formation --------------------------------------
    async def _council(self, mission_id: str) -> None:
        mission = self.store.transition(mission_id, "planning", actor="zeus", stage="council")
        packet = mission["objective"]
        selection = self.relevance.select(packet["intent"], required=packet["required_capabilities"],
                                          include=packet["include"], exclude=packet["exclude"],
                                          mission_type=packet["mission_type"], max_agents=self.config.max_council)
        if not selection.agents:
            selection.mandatory.append("zeus")
            selection.explanation.append("ZEUS takes the objective: no specialist has a claim on it")
        mission = self.store.apply(mission_id, lambda m: m.update(participants=list(selection.agents),
                                                                  selection=selection.to_dict()), actor="zeus")
        council = self.council.form(mission, selection)
        self.runner.bus.group(f"mission:{mission_id}", selection.agents)
        self.store.apply(mission_id, lambda m: m.update(council=council), actor="zeus")
        if packet["deliberate"]:
            await self.council.deliberate(self.store.get(mission_id), packet["intent"])
        self.checkpoints.save(self.store.get(mission_id), note="council formed")

    # -- stage 3: plan graph ---------------------------------------------
    async def _plan(self, mission_id: str) -> None:
        mission = self.store.apply(mission_id, lambda m: m.update(stage="plan"), actor="athena")
        packet, agents = mission["objective"], mission["participants"]
        plan, note = None, None
        if packet["plan"]:
            plan = PlanGraph(packet["plan"], author=mission["createdBy"], source="provided")
            plan.validate(agents=self.registry.ids(), max_nodes=self.config.max_plan_nodes)
        elif self.config.llm_planning and len(agents) > 1 and self.registry.discover(capability="strategy.planning"):
            roster = "\n".join(f"- {a}: {self.registry.get(a).description}" for a in agents)
            lessons = self.feedback.relevant(packet["intent"])
            prompt = PLAN_PROMPT.format(agents=", ".join(agents), max_nodes=self.config.max_plan_nodes, roster=roster,
                                        intent=packet["intent"], constraints="; ".join(packet["constraints"]) or "none",
                                        criteria="; ".join(packet["success_criteria"]) or "none")
            if lessons:
                prompt += "\nValidated lessons from earlier missions:\n" + "\n".join("- " + l["text"] for l in lessons)
            try:
                reply = await self.runner.ask(prompt, capability="strategy.planning", context=packet["context"],
                                              mission_id=mission_id, task_id="plan", timeout=self.config.branch_deadline_s,
                                              key=f"{mission_id}:plan")
                plan = parse_plan(reply.get("text", ""), agents, max_nodes=self.config.max_plan_nodes)
            except (SchemaValidationError, JarvisError) as exc:
                note = f"the planner's answer was not a usable plan ({exc}); derived from the council instead"
        if plan is None:
            plan = derive_plan(packet, agents, max_nodes=self.config.max_plan_nodes)

        contract = ExecutionContract(operation="plan.approve", actor="workflow", mission_id=mission_id,
                                     state_version=mission["version"], inputs={"plan": digest(plan.to_dict()), "author": plan.author},
                                     risk=mission["risk"], resource="plan", correlation_id=mission["correlationId"])
        verdict = await self.governance.review(contract, boundary="plan_approval", summary=f"Approve the plan for: {packet['intent'][:80]}")
        if not verdict.allowed:
            raise PermissionDenied("the plan was not approved: " + "; ".join(verdict.reasons))
        if (self.config.plan_approval or packet["plan_approval"]) and not verdict.approved_by_human:
            request = await self._ask_human(mission_id, contract, "plan_approval",
                                            f"Approve the plan ({len(plan.nodes)} steps) for: {packet['intent'][:80]}",
                                            extra={"plan": plan.to_dict()})
            if request["status"] == "modified" and isinstance((request["changes"] or {}).get("nodes"), list):
                plan = PlanGraph(request["changes"]["nodes"], version=plan.version + 1, author=request["decidedBy"], source="modified")
                plan.validate(agents=self.registry.ids(), max_nodes=self.config.max_plan_nodes)
            elif request["status"] != "approved":
                raise PermissionDenied(f"the plan was {request['status']}" + (f": {request['note']}" if request["note"] else ""))
        self.store.apply(mission_id, lambda m: m.update(plan=plan.to_dict(), planNote=note), actor=plan.author if plan.author in self.registry.ids() else "workflow",
                         events=[("mission.planned", {"nodes": len(plan.nodes), "source": plan.source, "levels": plan.levels(),
                                                      "criticalPath": plan.critical_path(), "note": note})])
        self.checkpoints.save(self.store.get(mission_id), note="plan ready")

    async def _ask_human(self, mission_id: str, contract: ExecutionContract, boundary: str, summary: str, extra: Optional[dict] = None) -> dict:
        if extra:
            contract.provenance.update(extra)
        self._on_wait(mission_id, True)
        try:
            return await self.governance.hitl.request(contract, boundary=boundary, summary=summary,
                                                      risk=self.store.get(mission_id)["risk"])
        finally:
            self._on_wait(mission_id, False)

    def replan(self, mission_id: str, changes: list, *, by: str) -> dict:
        """Change the plan while the mission runs. Started work cannot be rewritten."""
        if not self._rt.permissions.is_admin(by) and by not in ("athena", "zeus", "workflow"):
            raise PermissionDenied("only the operator, ZEUS or ATHENA may change a plan")
        mission = self.store.get(mission_id)
        if not mission.get("plan") or mission["status"] in TERMINAL:
            raise JarvisError("this mission has no plan that can still change")
        statuses = {k: t["status"] for k, t in mission["tasks"].items()}
        plan = PlanGraph.from_dict(mission["plan"]).modify(changes, statuses=statuses, by=by)
        plan.validate(agents=self.registry.ids(), max_nodes=self.config.max_plan_nodes)
        self.governance.ledger.append("plan.modified", by, {"version": plan.version, "changes": changes}, mission_id=mission_id)
        return self.store.apply(mission_id, lambda m: m.update(plan=plan.to_dict()), actor=by,
                                events=[("mission.replanned", {"version": plan.version, "changes": len(changes)})])

    # -- stage 4: parallel execute ---------------------------------------
    async def _execute(self, mission_id: str, control: MissionControl) -> None:
        mission = self.store.get(mission_id)
        if mission["status"] != "executing":
            self.store.transition(mission_id, "executing", actor="zeus", stage="execute")
        await self.branches.execute(mission_id, control)

    # -- stage 5: merge ---------------------------------------------------
    async def _merge(self, mission_id: str) -> dict:
        mission = self.store.transition(mission_id, "evaluating", actor="workflow", stage="merge")
        canonical = await self.merge.canonical(mission, PlanGraph.from_dict(mission["plan"]))
        self.governance.risk.uncertainty(mission_id, 1.0 - min((i["confidence"] for i in canonical["items"]), default=0.0))
        summary = {k: canonical[k] for k in ("strategy", "status", "missing", "conflicts", "skipped", "review")}
        summary["arbitration"] = canonical.get("arbitration")
        self.store.apply(mission_id, lambda m: m.update(evaluation=summary), actor="workflow",
                         events=[("evaluation.completed", {"strategy": canonical["strategy"], "status": canonical["status"],
                                                           "conflicts": len(canonical["conflicts"]), "missing": len(canonical["missing"])})])
        if canonical["status"] != "ok":
            failed = ", ".join(f"{m['node']} ({m.get('error') or m['status']})" for m in canonical["missing"]) or "no usable results"
            raise JarvisError(f"the branch results could not be merged: {failed}")
        return canonical

    # -- stage 6: govern --------------------------------------------------
    async def _govern(self, mission_id: str, canonical: dict) -> None:
        mission = self.store.apply(mission_id, lambda m: m.update(stage="govern", risk=self.governance.risk.mission_level(mission_id)), actor="governance")
        findings = [f for item in canonical["items"] for f in self.governance.shield.inspect(item["text"], origin=f"branch:{item['node']}")]
        contract = ExecutionContract(
            operation="mission.complete", actor="workflow", mission_id=mission_id, state_version=mission["version"],
            inputs={"items": [i["digest"] for i in canonical["items"]], "strategy": canonical["strategy"]},
            risk=mission["risk"], resource="mission_result", correlation_id=mission["correlationId"])
        verdict = await self.governance.review(contract, boundary="final_acceptance", findings=findings,
                                               summary=f"Release the result of: {mission['objective']['intent'][:80]}")
        if not verdict.allowed:
            raise PermissionDenied("the result was not released: " + "; ".join(verdict.reasons))
        integrity = self.governance.ledger.verify()
        if not integrity["ok"]:
            raise JarvisError(f"the audit ledger failed verification at record {integrity['broken_at']}")
        if mission["objective"]["requires_acceptance"] and not verdict.approved_by_human:
            request = await self._ask_human(mission_id, contract, "final_acceptance",
                                            f"Accept the result of: {mission['objective']['intent'][:80]}",
                                            extra={"preview": canonical["items"][-1]["text"][:600]})
            if request["status"] not in ("approved", "modified"):
                raise PermissionDenied(f"the result was {request['status']}" + (f": {request['note']}" if request["note"] else ""))
        self.store.apply(mission_id, lambda m: m["evaluation"].update(governance={
            "decision": verdict.decision, "risk": verdict.risk, "safeguards": verdict.safeguards,
            "policy_version": verdict.policy_version, "ledger": integrity, "findings": len(findings)}), actor="governance")

    # -- stage 7: response synthesis -------------------------------------
    async def _synthesize(self, mission_id: str, canonical: dict) -> dict:
        mission = self.store.apply(mission_id, lambda m: m.update(stage="synthesis"), actor="workflow")
        result = await self.synthesizer.synthesize(mission, canonical)
        result["usage"] = self.governance.hypnos.usage(mission_id)["used"]
        return self.store.apply(mission_id, lambda m: m.update(status="completed", stage="done", result=result), actor="zeus")

    # -- operator controls -----------------------------------------------
    def _control(self, mission_id: str) -> MissionControl:
        control = self._controls.get(mission_id)
        if control is None or mission_id not in self._runners:
            raise JarvisError(f"mission {mission_id} is not running")
        return control

    def pause(self, mission_id: str, *, by: str) -> dict:
        control = self._control(mission_id)
        control.pause()
        self.runner.suspend(mission_id, True)
        mission = self.store.get(mission_id)
        self.governance.ledger.append("mission.paused", by, {}, mission_id=mission_id)
        return self.store.apply(mission_id, lambda m: m.update(status="suspended", resumeTo=mission["status"]), actor=by)

    def resume(self, mission_id: str, *, by: str) -> dict:
        mission = self.store.get(mission_id)
        if mission["status"] != "suspended":
            raise JarvisError(f"mission {mission_id} is {mission['status']}, not suspended")
        self.governance.ledger.append("mission.resumed", by, {}, mission_id=mission_id)
        mission = self.store.apply(mission_id, lambda m: m.update(status=m.pop("resumeTo", "executing")), actor=by)
        if mission_id in self._runners:
            self.runner.suspend(mission_id, False)
            self._controls[mission_id].resume()
        else:  # paused in an earlier process: pick the lifecycle up where the state says it was
            self._spawn(mission_id)
        return mission

    def rollback(self, mission_id: str, checkpoint_id: str, *, by: str, force: bool = False) -> dict:
        """Return a paused mission to a checkpoint; work in flight is stopped, not left to land on old state."""
        mission = self.checkpoints.rollback(self.store, mission_id, checkpoint_id, by=by,
                                            is_admin=self._rt.permissions.is_admin, force=force)
        self.governance.ledger.append("mission.rolled_back", by, {"checkpoint": checkpoint_id, "forced": force}, mission_id=mission_id)
        control = self._controls.get(mission_id)
        if control is not None:
            control.reset()
        self.runner.cancel(mission_id, "rolled back")
        return mission

    def cancel(self, mission_id: str, *, by: str, reason: str = "cancelled by operator") -> dict:
        """THANATOS: stop the work, release everything, seal the record."""
        mission = self.store.get(mission_id)
        if mission["status"] in TERMINAL:
            return mission
        self.governance.ledger.append("mission.cancel", by, {"reason": reason}, mission_id=mission_id)
        control = self._controls.get(mission_id)
        if control is not None and mission_id in self._runners:
            control.cancel(reason)
            self.runner.cancel(mission_id, reason)
            self.governance.hitl.cancel_mission(mission_id, reason)
            return mission
        self._end(mission_id, "cancelled", reason)
        self.governance.thanatos.release(mission_id, outcome="cancelled", actor=by, reason=reason)
        return self.store.get(mission_id)

    async def recover(self) -> list:
        """After a restart: missions that were mid-flight are suspended for the operator to resume.

        Branches that were running when the process died have unknown side
        effects, so they are not silently re-run: read-only ones go back to
        ready, the others are escalated and wait for a human.
        """
        recovered = []
        for mission in self.store.list(limit=200, status=("planning", "executing", "evaluating", "waiting")):
            mission_id = mission["missionId"]
            if mission_id in self._runners:
                continue

            def mutate(m):
                for task in m["tasks"].values():
                    if task["status"] in ("running", "retrying"):
                        safe = task.get("side_effects", "read") in ("none", "read")
                        task["status"] = "ready" if safe else "escalated"
                        task["recovered"] = True
                if m["status"] in ("evaluating", "waiting"):
                    m["stage"] = "execute"
                m["resumeTo"] = "executing" if m.get("plan") else "planning"
                m["status"] = "suspended"
            self.store.apply(mission_id, mutate, actor="workflow", events=[("mission.recovered", {})])
            recovered.append(mission_id)
        return recovered
