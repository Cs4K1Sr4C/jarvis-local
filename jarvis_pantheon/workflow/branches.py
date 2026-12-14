"""Parallel Branches: plan nodes executed concurrently, each in its own context.

A branch has its own worker agent (so its own conversation and private
memory), its own execution contract (so its own permissions and risk
assessment), its own retries and its own entry in the effects journal.
Independent branches run at the same time, bounded by POSEIDON's capacity
scheduler; the plan is re-read every round, so it can change shape while
execution is under way.
"""

import asyncio
import time
from contextlib import asynccontextmanager
from typing import Optional

from jarvis_core.errors import Cancelled
from jarvis_pantheon.contracts import ExecutionContract
from jarvis_pantheon.manifests import category
from jarvis_pantheon.workflow.plan import PlanGraph

OUTPUT_LIMIT = 12000


class MissionControl:
    """Pause, resume and cancel signals for one running mission."""

    def __init__(self):
        self._go = asyncio.Event()
        self._go.set()
        self.cancelled: Optional[str] = None
        self.epoch = 0  # bumped by a rollback: in-flight branches belong to a state that no longer exists

    @property
    def paused(self) -> bool:
        return not self._go.is_set()

    def pause(self) -> None:
        self._go.clear()

    def resume(self) -> None:
        self._go.set()

    def cancel(self, reason: str) -> None:
        self.cancelled = reason
        self._go.set()

    def reset(self) -> None:
        self.epoch += 1

    async def gate(self) -> None:
        await self._go.wait()
        if self.cancelled:
            raise Cancelled(self.cancelled)


class CapacityScheduler:
    """POSEIDON's mechanism: how many branches may run, overall and per agent."""

    def __init__(self, registry, scheduler, *, max_branches: int):
        self.registry, self._scheduler, self.max_branches = registry, scheduler, max_branches
        self._global = asyncio.Semaphore(max_branches)
        self._agents: dict = {}
        self.running = 0
        self.peak = 0
        self.waited_ms = 0.0
        self.throttle = None  # optional () -> int: fewer branches while the GPU is under pressure

    @asynccontextmanager
    async def slot(self, agent_id: str):
        started = time.monotonic()
        per_agent = self._agents.setdefault(agent_id, asyncio.Semaphore(self.registry.get(agent_id).max_concurrency))
        async with self._global, per_agent:
            while self.throttle is not None and self.running >= max(1, self.throttle()):
                await asyncio.sleep(0.05)  # hold new work back; what is running is left to finish
            self.waited_ms += (time.monotonic() - started) * 1000.0
            self.running += 1
            self.peak = max(self.peak, self.running)
            try:
                yield
            finally:
                self.running -= 1

    def snapshot(self) -> dict:
        return {"max_branches": self.max_branches, "effective": self.throttle() if self.throttle else self.max_branches, "running": self.running, "peak": self.peak,
                "waited_ms": round(self.waited_ms, 1),
                "agents": {m.id: {"limit": m.max_concurrency, "active": self.registry.health(m.id).active}
                           for m in self.registry.manifests()}}


class BranchExecutor:
    def __init__(self, store, runner, governance, checkpoints, registry, merge, capacity: CapacityScheduler, config):
        self.store, self.runner, self.governance, self.checkpoints = store, runner, governance, checkpoints
        self.registry, self.merge, self.capacity, self.config = registry, merge, capacity, config

    async def execute(self, mission_id: str, control: MissionControl) -> None:
        """Run the plan to quiescence: until nothing is running and nothing more can start."""
        running: dict = {}
        epoch = control.epoch
        try:
            while True:
                await control.gate()
                if control.epoch != epoch:  # rolled back while paused: drop what was in flight
                    epoch = control.epoch
                    for task in running.values():
                        task.cancel()
                    await asyncio.gather(*running.values(), return_exceptions=True)
                    running.clear()
                mission = self.store.get(mission_id)
                plan = PlanGraph.from_dict(mission["plan"])
                statuses = {k: t["status"] for k, t in mission["tasks"].items()}
                outputs = {k: t.get("output", "") for k, t in mission["tasks"].items()}
                for node in plan.doomed(statuses, outputs):
                    failed = [d for d in node["depends_on"] if statuses.get(d) in ("failed", "cancelled")]
                    reason = f"prerequisite {failed} did not complete" if failed else "condition not met"
                    self.store.task(mission_id, node["id"], "skipped", actor="workflow", agent=node["agent"], reason=reason,
                                    error=reason if failed else None)
                    statuses[node["id"]] = "skipped"
                if not control.paused:
                    for node in plan.ready(statuses, outputs):
                        if node["id"] in running:
                            continue
                        self.store.task(mission_id, node["id"], "ready", actor="workflow", agent=node["agent"],
                                        mode=node["mode"], side_effects=node["side_effects"], title=node.get("title"))
                        context = self._context(plan, node, mission)
                        running[node["id"]] = asyncio.ensure_future(self._branch(mission_id, node, context, control))
                if not running:
                    return
                done, _ = await asyncio.wait(running.values(), return_when=asyncio.FIRST_COMPLETED, timeout=0.5)
                for node_id in [k for k, t in running.items() if t in done]:
                    task = running.pop(node_id)
                    if not task.cancelled() and task.exception() is not None:
                        exc = task.exception()
                        self._fail(mission_id, node_id, str(exc) if isinstance(exc, Cancelled) else f"{type(exc).__name__}: {exc}",
                                   status="cancelled" if isinstance(exc, Cancelled) else "failed")
                    self.checkpoints.save(self.store.get(mission_id), note=f"after {node_id}")
        except BaseException:
            for task in running.values():
                task.cancel()
            if running:
                await asyncio.gather(*running.values(), return_exceptions=True)
            raise

    def _context(self, plan: PlanGraph, node: dict, mission: dict) -> str:
        parts = []
        for dep in node["depends_on"]:
            task = mission["tasks"].get(dep, {})
            if task.get("status") == "completed":
                header = f"[result of '{dep}' by {(task.get('agent') or '?').upper()}]\n{task.get('output', '')}"
                parts.append(self.governance.hecate.handoff(header, source=f"branch:{dep}", trusted=not task.get("untrusted")))
        return "\n\n".join(parts)

    def _fail(self, mission_id: str, node_id: str, error: str, status: str = "failed") -> None:
        task = self.store.get(mission_id)["tasks"].get(node_id, {})
        if task.get("status") in ("running", "retrying", "ready"):
            if task["status"] == "retrying" and status == "failed":
                self.store.task(mission_id, node_id, "running", actor="workflow")
            self.store.task(mission_id, node_id, status, actor="workflow", error=error)

    def _fallback(self, agent_id: str, tried: set) -> Optional[str]:
        """Another available agent in the same field, for reassignment."""
        for cap in self.registry.get(agent_id).capabilities:
            for m in self.registry.discover(capability_category=category(cap)):
                if m.id not in tried:
                    return m.id
        return None

    async def _branch(self, mission_id: str, node: dict, context: str, control: MissionControl) -> None:
        node_id, key = node["id"], f"{mission_id}:{node['id']}"
        agent = node["agent"] or (self.registry.discover(capability=node["capability"]) or
                                  self.registry.discover(capability_category=node["capability"]) or [None])[0]
        agent = getattr(agent, "id", agent)
        if agent is None or not self.registry.available(agent):
            replacement = self._fallback(agent, {agent}) if agent else None
            if replacement is None:
                self.store.task(mission_id, node_id, "blocked", actor="workflow", error="no available agent")
                self.store.task(mission_id, node_id, "failed", actor="workflow", error=f"no available agent for '{node_id}'")
                return
            self.store.record(mission_id, "agent.delegated", {"task": node_id, "from": agent, "agent": replacement,
                                                              "reason": "assigned agent unavailable"}, actor="zeus", task_id=node_id)
            agent = replacement

        cached = self.checkpoints.recall(key)
        if cached is not None:  # finished before a restart: reuse, never redo
            self.store.task(mission_id, node_id, "running", actor="workflow", agent=cached.get("agent", agent))
            self.store.task(mission_id, node_id, "completed", actor="workflow", resumed=True, **cached)
            return

        mission = self.store.get(mission_id)
        contract = ExecutionContract(
            operation="branch.execute", actor=agent, authority="zeus", mission_id=mission_id, task_id=node_id,
            branch_id=node_id, state_version=mission["version"], inputs={"goal": node["goal"], "mode": node["mode"]},
            dependencies=tuple(node["depends_on"]), deadline=time.time() + self.config.branch_deadline_s,
            risk=node["risk"], side_effects=node["side_effects"], resource=f"branch:{node_id}",
            checkpoint_ref=mission.get("checkpoint"), correlation_id=mission["correlationId"],
            permissions=tuple(self.registry.get(agent).permissions))
        verdict = await self.governance.review(contract, boundary="high_risk_tool",
                                               summary=f"{agent.upper()} is about to run branch '{node_id}'")
        if not verdict.allowed:
            self.store.task(mission_id, node_id, "escalated" if verdict.approval else "blocked", actor="governance",
                            agent=agent, error="; ".join(verdict.reasons), risk=verdict.risk)
            self.store.task(mission_id, node_id, "failed", actor="governance")
            return

        self.store.task(mission_id, node_id, "running", actor="workflow", agent=agent, risk=verdict.risk,
                        safeguards=verdict.safeguards, execution=contract.execution_id, startedAt=time.time())
        tried, attempt, outcome, results = {agent}, 0, None, []
        while True:
            attempt += 1
            await control.gate()
            results = await asyncio.gather(*(self._replica(mission_id, node, agent, context, attempt, r, mission, control.epoch)
                                             for r in range(node["replicas"])))
            outcome = self.merge.replicas(node, results)
            if outcome["ok"]:
                findings = self.governance.shield.inspect(outcome["text"], origin=f"branch:{node_id}")
                if findings and self.governance.shield.worst(findings) == "high":
                    item = self.governance.quarantine.hold("branch_output", key, f"output of branch '{node_id}' failed the prompt shield",
                                                           findings=findings, content=outcome["text"], mission_id=mission_id)
                    self.governance.risk.taint(mission_id, 0.3, f"branch '{node_id}' was quarantined")
                    outcome = {"ok": False, "error": f"output quarantined ({item['id']})", "conflicts": [], "quarantined": True}
                    break
                break
            if attempt <= self.config.branch_retries:
                self.store.task(mission_id, node_id, "retrying", actor="workflow", attempts=attempt, error=outcome.get("error"))
                self.store.task(mission_id, node_id, "running", actor="workflow")
                continue
            replacement = self._fallback(agent, tried)
            if replacement is None or len(tried) > 1:
                break
            self.store.record(mission_id, "agent.delegated", {"task": node_id, "from": agent, "agent": replacement,
                                                              "reason": outcome.get("error")}, actor="zeus", task_id=node_id)
            agent = replacement
            tried.add(agent)
            self.store.task(mission_id, node_id, "retrying", actor="workflow", attempts=attempt, agent=agent, reassigned=True)
            self.store.task(mission_id, node_id, "running", actor="workflow")

        if not outcome["ok"]:
            self.store.task(mission_id, node_id, "failed", actor="workflow", error=outcome.get("error"), attempts=attempt,
                            conflicts=outcome.get("conflicts"), quarantined=outcome.get("quarantined", False),
                            optional=bool(node.get("optional")))
            return
        chosen = outcome.get("chosen") or {}
        manifest = self.registry.get(agent)
        record = {
            "output": outcome["text"][:OUTPUT_LIMIT], "agent": agent, "confidence": outcome["confidence"] * (0.8 if len(tried) > 1 else 1.0),
            "merge": outcome["strategy"], "conflicts": outcome.get("conflicts") or [], "dissent": outcome.get("dissent") or [],
            "mesh_task": chosen.get("mesh_task"), "replicas": len(results), "attempts": attempt,
            "untrusted": bool({"network", "mcp:*"} & set(manifest.permissions)),
            "tokens": sum((r.get("tokens") or 0) for r in results), "endedAt": time.time(),
        }
        self.checkpoints.remember(key, mission_id, node_id, record)
        self.store.task(mission_id, node_id, "completed", actor=agent, **record)

    async def _replica(self, mission_id: str, node: dict, agent: str, context: str, attempt: int, replica: int,
                       mission: dict, epoch: int = 0) -> dict:
        goal = node["goal"]
        if node["mode"] == "divergent":
            goal += f"\nYou are exploring alternative {replica + 1} of {node['replicas']}: take an approach the others would not."
        try:
            async with self.capacity.slot(agent):
                return await self.runner.ask(
                    goal, agent=agent, context=context, mission_id=mission_id, task_id=node["id"],
                    timeout=self.config.branch_deadline_s, key=f"{mission_id}:{node['id']}:{replica}:{attempt}:{agent}:{epoch}",
                    correlation_id=mission["correlationId"], state_version=mission["version"])
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            return {"status": "failed", "agent": agent, "text": "", "error": f"{type(exc).__name__}: {exc}"}
