"""Running work on Pantheon agents.

``ask`` is the only way the workflow gives an agent work: it publishes a
``task.assign`` message through the communication fabric and waits for the
correlated reply. The consumer side (``handle``) creates an isolated worker
for the agent, runs the task on the existing agent loop and reports back.
"""

import time
from typing import Optional

from jarvis_core.errors import JarvisError
from jarvis_pantheon.contracts import PantheonMessage


class AgentRunner:
    def __init__(self, runtime, registry, bus, governance):
        self._rt, self.registry, self.bus, self.governance = runtime, registry, bus, governance
        self._running: dict = {}
        for agent_id in registry.ids():
            self.attach(agent_id)

    def attach(self, agent_id: str) -> None:
        async def consumer(message: PantheonMessage, _agent=agent_id):
            return await self.handle(_agent, message)
        self.bus.register(agent_id, consumer)

    async def ask(self, goal: str, *, agent: Optional[str] = None, capability: Optional[str] = None, context: str = "",
                  mission_id: Optional[str] = None, task_id: Optional[str] = None, source: str = "zeus",
                  timeout: float = 120.0, key: Optional[str] = None, correlation_id: Optional[str] = None,
                  state_version: Optional[int] = None, priority: str = "normal") -> dict:
        """Assign ``goal`` to an agent (by id or by capability) and wait for its result."""
        message = PantheonMessage(
            type="task.assign", source={"agentId": source, "role": "orchestrator"},
            target={"agentId": agent, "capability": None if agent else capability, "groupId": None},
            payload={"goal": goal, "context": context}, missionId=mission_id, taskId=task_id, idempotencyKey=key,
            conversationId=task_id, priority=priority, expiresAt=time.time() + timeout,
            context={"stateVersion": state_version, "tenantId": None, "projectId": None, "traceId": correlation_id},
            security={"classification": "internal", "permissions": [], "trustLevel": "internal"})
        return await self.bus.request(message, timeout=timeout + 5.0)

    async def handle(self, agent_id: str, message: PantheonMessage) -> dict:
        if message.type != "task.assign":
            return {"status": "ignored", "agent": agent_id}
        rt, mission_id = self._rt, message.missionId or "adhoc"
        started = time.time()
        try:
            worker = self.registry.worker(agent_id, mission_id)
        except JarvisError as exc:
            return {"status": "failed", "agent": agent_id, "text": "", "error": str(exc), "retryable": True}
        if rt.memory is not None and message.missionId:
            scope = f"mission:{mission_id}"
            rt.memory.policy.grant(worker.id, read=[f"agent:{worker.id}", scope, "pantheon:knowledge"],
                                   write=[f"agent:{worker.id}", scope])
        task = rt.task_executor.create(worker, message.payload["goal"], context=message.payload.get("context", ""))
        self._running.setdefault(mission_id, {})[task.id] = task
        crash = None
        try:
            await rt.task_executor.run(task)
        except Exception as exc:  # the agent failing is a result to report, not a delivery to retry
            crash = f"{type(exc).__name__}: {exc}"
        finally:
            self._running.get(mission_id, {}).pop(task.id, None)
            self.registry.release(agent_id, worker)
        result = task.result or {}
        ok = task.status == "completed" and crash is None
        self.registry.record(agent_id, ok, (time.time() - started) * 1000.0, crash or task.error)
        if message.missionId:
            self.governance.hypnos.charge(mission_id, tokens=result.get("tokens") or 0)
        return {"status": task.status if crash is None else "failed", "agent": agent_id,
                "text": self.governance.vault.scrub(task.text) if ok else "",
                "error": crash or task.error or (None if ok else task.stop_reason), "mesh_task": task.id, "worker": worker.id,
                "tokens": result.get("tokens"), "tool_calls": result.get("tool_calls"),
                "duration_ms": round((time.time() - started) * 1000.0, 1)}

    def cancel(self, mission_id: str, reason: str) -> int:
        """Stop every agent task a mission is running (THANATOS calls this)."""
        tasks = list(self._running.get(mission_id, {}).values())
        for task in tasks:
            task.control.stop(reason)
        return len(tasks)

    def suspend(self, mission_id: str, suspended: bool) -> int:
        tasks = list(self._running.get(mission_id, {}).values())
        for task in tasks:
            (task.control.suspend if suspended else task.control.resume)()
        return len(tasks)

    def active(self, mission_id: Optional[str] = None) -> list:
        missions = [mission_id] if mission_id else list(self._running)
        return [t.to_dict(with_result=False) for m in missions for t in self._running.get(m, {}).values()]
