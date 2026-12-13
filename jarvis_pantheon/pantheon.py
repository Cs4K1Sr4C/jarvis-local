"""Composition root of the Pantheon.

One object wires the registry, the relevance engine, the communication fabric,
the mission state store, the Workflow Hexagon and the Governance Triangle onto
the existing JARVIS runtime — the same tool engine, scheduler, agent loop,
event bus and database. Nothing here is a second execution engine.
"""

import asyncio
from typing import AsyncIterator, Optional

from jarvis_core.errors import PermissionDenied
from jarvis_pantheon.agents import AgentRunner
from jarvis_pantheon.communication import MessageBus
from jarvis_pantheon.council import CouncilManager
from jarvis_pantheon.feedback import FeedbackLoop
from jarvis_pantheon.governance.fabric import AresGuard, GovernanceFabric
from jarvis_pantheon.manifests import GUARDIANS
from jarvis_pantheon.registry import PantheonRegistry
from jarvis_pantheon.relevance import AgentRelevanceEngine
from jarvis_pantheon.state import TERMINAL, MissionStateStore
from jarvis_pantheon.workflow.branches import BranchExecutor, CapacityScheduler
from jarvis_pantheon.workflow.checkpoints import CheckpointStore
from jarvis_pantheon.workflow.fabric import WorkflowFabric
from jarvis_pantheon.workflow.merge import CanonicalMerge
from jarvis_pantheon.workflow.synthesis import ResponseSynthesizer
from jarvis_tools.registry import tool

STAGES = ("objective", "council", "plan", "execute", "merge", "govern", "synthesis")


class Pantheon:
    def __init__(self, runtime):
        self._rt = runtime
        self.config = cfg = runtime.config.pantheon
        db, obs = runtime.db, runtime.obs
        self.registry = PantheonRegistry(runtime)
        self.store = MissionStateStore(db, obs)
        self.governance = GovernanceFabric(runtime, self.registry, cfg, store=self.store)
        self.bus = MessageBus(db, obs, self.registry, cfg, store=self.store)
        self.bus.inspectors.append(self.governance.hecate.cross)
        self.runner = AgentRunner(runtime, self.registry, self.bus, self.governance)
        self.relevance = AgentRelevanceEngine(self.registry, threshold=cfg.mission_threshold, max_council=cfg.max_council)
        self.council = CouncilManager(self.registry, self.relevance, self.runner, self.store, self.governance.ledger)
        self.checkpoints = CheckpointStore(db, obs)
        self.merge = CanonicalMerge(self.runner, self.governance, default=cfg.default_merge)
        self.capacity = CapacityScheduler(self.registry, runtime.scheduler, max_branches=cfg.max_branches)
        self.branches = BranchExecutor(self.store, self.runner, self.governance, self.checkpoints, self.registry,
                                       self.merge, self.capacity, cfg)
        self.synthesizer = ResponseSynthesizer(self.runner, self.governance)
        self.feedback = FeedbackLoop(runtime, self.governance.ledger)
        self.workflow = WorkflowFabric(
            runtime, store=self.store, registry=self.registry, relevance=self.relevance, council=self.council,
            runner=self.runner, governance=self.governance, checkpoints=self.checkpoints, branches=self.branches,
            merge=self.merge, synthesizer=self.synthesizer, feedback=self.feedback, config=cfg)
        # ARES sits in the tool engine: every call by every principal passes it.
        self.guard = AresGuard(self.governance, runtime)
        runtime.engine.guards.append(self.guard)
        runtime.registry.register(self._convene_tool().tool_spec, self._convene)
        self._heartbeat: Optional[asyncio.Task] = None

    # -- the assistant's way in -------------------------------------------
    def _convene_tool(self):
        @tool("convene_pantheon",
              "Hand a complex objective to the Pantheon: several specialist agents plan it, work on it in parallel, "
              "and return one verified answer. Use for multi-step research, analysis, engineering or security work.",
              {"type": "object", "required": ["objective"], "properties": {
                  "objective": {"type": "string", "minLength": 8},
                  "success_criteria": {"type": "array", "items": {"type": "string"}}}},
              side_effects="external", capabilities={"pantheon.convene"}, source="mesh", orchestrates=True,
              requires_approval=False, timeout_s=self.config.mission_deadline_s, idempotent=False)
        async def convene_pantheon(objective, success_criteria=None, ctx=None):  # pragma: no cover - replaced below
            raise NotImplementedError
        return convene_pantheon

    async def _convene(self, objective: str, success_criteria=None, ctx=None) -> dict:
        mission = await self.mission({"intent": objective, "success_criteria": success_criteria or []},
                                     by=ctx.principal if ctx else "jarvis")
        result = mission.get("result") or {}
        return {"mission": mission["missionId"], "status": mission["status"], "answer": result.get("text"),
                "confidence": result.get("confidence"), "uncertainties": result.get("uncertainties", []),
                "error": mission.get("error")}

    # -- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        await self.bus.recover()
        await self.workflow.recover()
        if self._heartbeat is None and self.config.heartbeat_s > 0:
            self._heartbeat = asyncio.ensure_future(self._beat())

    async def _beat(self) -> None:
        while True:
            await asyncio.sleep(self.config.heartbeat_s)
            self.registry.heartbeat()
            self.governance.vault.expire()

    async def close(self) -> None:
        if self._heartbeat is not None:
            self._heartbeat.cancel()
        for mission_id in self.workflow.active():
            self.workflow.cancel(mission_id, by="system", reason="shutting down")
        runners = list(self.workflow._runners.values())
        if runners:
            await asyncio.wait(runners, timeout=5)
        await self.bus.transport.drain(2.0)

    # -- missions ---------------------------------------------------------
    def route(self, text: str):
        """Relevance-driven routing of a user turn: ``direct`` or ``council``."""
        return self.relevance.select(text)

    async def mission(self, objective, *, by: str) -> dict:
        """Run a mission to its end and return the final mission state."""
        mission = self.workflow.create(objective, by=by)
        return await self.workflow.run(mission["missionId"])

    async def stream(self, objective, *, by: str) -> AsyncIterator[dict]:
        """Run a mission, yielding its domain events as they are committed, then the final state."""
        mission = self.workflow.create(objective, by=by)
        mission_id = mission["missionId"]
        queue: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        close = self.store.subscribe(lambda e: loop.call_soon_threadsafe(queue.put_nowait, e), mission_id=mission_id)
        runner = asyncio.ensure_future(self.workflow.run(mission_id))
        try:
            while not runner.done() or not queue.empty():
                try:
                    yield await asyncio.wait_for(queue.get(), 0.25)
                except asyncio.TimeoutError:
                    continue
            final = await runner
            await asyncio.sleep(0)  # let the last committed events reach the queue
            while not queue.empty():
                yield queue.get_nowait()
            yield {"type": "mission.final", "missionId": mission_id, "data": final}
        finally:
            close()
            if not runner.done():
                self.workflow.cancel(mission_id, by=by, reason="the requester stopped listening")
                await asyncio.wait([runner], timeout=5)

    def register_agent(self, manifest, *, by: str):
        """Add an agent beyond the canonical ten. Nothing in the core runtime changes."""
        registered = self.registry.register(manifest, by=by)
        self.registry.validate()
        self.runner.attach(registered.id)
        self.governance.ledger.append("agent.registered", by, {"agent": registered.id, "capabilities": list(registered.capabilities)})
        return registered

    def operator_only(self, by: str, action: str) -> None:
        if not self._rt.permissions.is_admin(by):
            raise PermissionDenied(f"only the operator may {action}")
        self.governance.ledger.append("operator.action", by, {"action": action})

    # -- views ------------------------------------------------------------
    def mission_view(self, mission_id: str) -> dict:
        mission = self.store.get(mission_id)
        return dict(mission, events=self.store.events(mission_id, limit=400), checkpoints=self.checkpoints.list(mission_id),
                    messages=self.bus.history(mission_id=mission_id, limit=100),
                    ledger=self.governance.ledger.query(mission_id=mission_id, limit=100),
                    usage=self.governance.hypnos.usage(mission_id), running=mission_id in self.workflow.active(),
                    activeTasks=self.runner.active(mission_id))

    def snapshot(self) -> dict:
        missions = self.store.list(limit=20)
        active = [m for m in missions if m["status"] not in TERMINAL]
        working: dict = {}
        for mission in active:
            for task in mission["tasks"].values():
                if task["status"] in ("running", "retrying") and task.get("agent"):
                    working.setdefault(task["agent"], []).append({"mission": mission["missionId"], "task": task["id"]})
        agents = self.registry.snapshot()
        for agent in agents:
            agent["working"] = working.get(agent["id"], [])
        return {
            "agents": agents, "guardians": GUARDIANS, "stages": STAGES,
            "missions": [{"missionId": m["missionId"], "intent": m["objective"]["intent"], "status": m["status"],
                          "stage": m["stage"], "risk": m["risk"], "participants": m["participants"],
                          "version": m["version"], "createdAt": m["createdAt"], "endedAt": m["endedAt"],
                          "tasks": {k: {"status": t["status"], "agent": t.get("agent")} for k, t in m["tasks"].items()},
                          "plan": {"levels": (m.get("plan") or {}).get("levels", []),
                                   "edges": [[d, n["id"]] for n in (m.get("plan") or {}).get("nodes", []) for d in n["depends_on"]]},
                          "confidence": (m.get("result") or {}).get("confidence")} for m in missions],
            "communication": self.bus.snapshot(), "capacity": self.capacity.snapshot(),
            "governance": self.governance.snapshot(), "lessons": self.feedback.list(limit=20),
            "routing": self.config.routing,
        }
