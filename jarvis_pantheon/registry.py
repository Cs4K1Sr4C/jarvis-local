"""The Pantheon agent registry: manifests, discovery, health and lazy instances.

Canonical agents are permanent identities. An identity costs nothing until it
is used: its mesh agent is created on first use, and each branch of work runs
on a short-lived *worker* derived from it, so two branches for APOLLO never
share a context and a worker can never hold more than its canonical agent.
"""

import fnmatch
import threading
import time
from dataclasses import dataclass
from typing import Iterable, Optional

from jarvis_agents.templates import AgentTemplate
from jarvis_core.errors import JarvisError, NotFound, PermissionDenied, SchemaValidationError
from jarvis_pantheon.manifests import AgentManifest, canonical_manifests, category, manifest_from_dict


@dataclass
class AgentHealth:
    status: str = "active"  # active | degraded | disabled
    runs: int = 0
    failures: int = 0
    consecutive_failures: int = 0
    total_ms: float = 0.0
    active: int = 0
    last_heartbeat: float = 0.0
    last_error: Optional[str] = None
    quarantined: bool = False

    @property
    def reliability(self) -> float:
        # Laplace-smoothed success rate: an unused agent starts at 0.8, not 1.0.
        return (self.runs - self.failures + 4) / (self.runs + 5)

    @property
    def avg_ms(self) -> float:
        return self.total_ms / self.runs if self.runs else 0.0

    def to_dict(self) -> dict:
        return {"status": self.status, "runs": self.runs, "failures": self.failures, "active": self.active,
                "reliability": round(self.reliability, 3), "avg_ms": round(self.avg_ms, 1),
                "last_heartbeat": self.last_heartbeat, "last_error": self.last_error, "quarantined": self.quarantined}


class PantheonRegistry:
    DEGRADE_AFTER = 3

    def __init__(self, runtime, *, manifests: Optional[Iterable[AgentManifest]] = None):
        self._rt = runtime
        self._lock = threading.RLock()
        self._manifests: dict = {}
        self._health: dict = {}
        self._workers: dict = {}
        for manifest in (canonical_manifests() if manifests is None else manifests):
            self.register(manifest, by="system")
        self.validate()

    # -- registration -----------------------------------------------------
    def register(self, manifest, *, by: str) -> AgentManifest:
        """Add an agent. ``by`` must be ``system`` (start-up) or an administrator."""
        if by != "system" and not self._rt.permissions.is_admin(by):
            raise PermissionDenied("only the operator may register Pantheon agents")
        if isinstance(manifest, dict):
            manifest = manifest_from_dict(manifest)
        else:
            manifest = manifest_from_dict(manifest.to_dict())  # manifests are validated however they arrive
        profile = manifest.modelProfile
        template = AgentTemplate(
            name=manifest.id, role=manifest.name, description=manifest.description,
            system_prompt=manifest.system_prompt(), strategy=profile.get("strategy", "react"),
            model=profile.get("model") or (f"@agent/{manifest.id}" if getattr(self._rt, "ai", None) is not None else None), tools=manifest.tools, capabilities=manifest.permissions,
            can_delegate=False, verify=bool(profile.get("verify", False)), memory="shared",
            deadline_s=manifest.timeout_s, builtin=True,
        )
        with self._lock:
            self._manifests[manifest.id] = manifest
            self._health.setdefault(manifest.id, AgentHealth()).status = manifest.lifecycle.get("status", "active")
            self._rt.agent_templates.register_builtin(template)
            # A root grant scoped to exactly what the manifest declares. Never admin.
            self._rt.permissions.grant(manifest.id, tools=manifest.tools, capabilities=manifest.permissions)
        if self._rt.memory is not None:
            own = [f"agent:{manifest.id}"]
            shared = [s for s in manifest.memoryScopes if s.startswith("pantheon:")]
            self._rt.memory.policy.grant(manifest.id, read=own + shared, write=own)
        self._rt.obs.emit("agent.registered", {"agent": manifest.id, "name": manifest.name, "domain": manifest.domain,
                                               "by": by, "version": manifest.lifecycle.get("version")})
        return manifest

    def validate(self) -> None:
        """Cross-manifest checks that a single manifest cannot make about itself."""
        for manifest in self._manifests.values():
            missing = [d for d in manifest.dependencies if d not in self._manifests]
            if missing:
                raise SchemaValidationError(f"manifest {manifest.id}: unknown dependencies {missing}")

    # -- lookup -----------------------------------------------------------
    def get(self, agent_id: str) -> AgentManifest:
        try:
            return self._manifests[agent_id.lower()]
        except KeyError:
            raise NotFound(f"no Pantheon agent '{agent_id}' (registered: {', '.join(self._manifests)})") from None

    def ids(self) -> list:
        return list(self._manifests)

    def manifests(self) -> list:
        return list(self._manifests.values())

    def health(self, agent_id: str) -> AgentHealth:
        self.get(agent_id)
        return self._health[agent_id]

    def available(self, agent_id: str) -> bool:
        h = self.health(agent_id)
        return h.status != "disabled" and not h.quarantined

    def discover(self, *, capability: Optional[str] = None, capability_category: Optional[str] = None,
                 layer: Optional[str] = None, available_only: bool = True) -> list:
        """Find agents by what they can do — never by name."""
        out = []
        for m in self._manifests.values():
            if available_only and not self.available(m.id):
                continue
            if capability and capability not in m.capabilities:
                continue
            if capability_category and capability_category not in {category(c) for c in m.capabilities}:
                continue
            if layer and m.layer != layer:
                continue
            out.append(m)
        return sorted(out, key=lambda m: (-self._health[m.id].reliability, -m.execution.get("priority", 5)))

    def ontology(self) -> dict:
        """``category → capability → [agents]`` plus tool ownership, for discovery and the UI."""
        caps: dict = {}
        for m in self._manifests.values():
            for c in m.capabilities:
                caps.setdefault(category(c), {}).setdefault(c, []).append(m.id)
        return {"capabilities": caps, "tools": {s.name: self.tool_owners(s.name) for s in self._rt.registry.list()}}

    def tools_for(self, agent_id: str) -> list:
        manifest = self.get(agent_id)
        return [s for s in self._rt.registry.list()
                if any(fnmatch.fnmatchcase(s.name, p) for p in manifest.tools)
                and self._rt.permissions.allowed(agent_id, s)]

    def tool_owners(self, tool_name: str) -> list:
        return [m.id for m in self._manifests.values() if any(fnmatch.fnmatchcase(tool_name, p) for p in m.tools)]

    # -- lifecycle --------------------------------------------------------
    def set_status(self, agent_id: str, status: str, *, by: str, reason: str = "") -> None:
        if status not in ("active", "degraded", "disabled"):
            raise JarvisError(f"unknown agent status '{status}'")
        if by != "system" and not self._rt.permissions.is_admin(by):
            raise PermissionDenied("only the operator may change an agent's status")
        health = self.health(agent_id)
        previous, health.status = health.status, status
        if previous != status:
            event = {"active": "agent.available", "degraded": "agent.degraded", "disabled": "agent.unavailable"}[status]
            self._rt.obs.emit(event, {"agent": agent_id, "from": previous, "reason": reason, "by": by})

    def quarantine(self, agent_id: str, quarantined: bool, *, reason: str = "") -> None:
        health = self.health(agent_id)
        health.quarantined = quarantined
        self._rt.obs.emit("agent.unavailable" if quarantined else "agent.available",
                          {"agent": agent_id, "reason": reason or "quarantine", "quarantined": quarantined})

    def heartbeat(self) -> dict:
        """Refresh liveness: an instantiated agent whose mesh identity died is marked degraded."""
        now, report = time.time(), {}
        for agent_id, health in self._health.items():
            health.last_heartbeat = now
            alive = True
            try:
                agent = self._rt.agents.get(agent_id)
                alive = agent.state != "terminated"
            except NotFound:
                pass  # not instantiated yet: nothing to be unhealthy
            if not alive and health.status == "active":
                self.set_status(agent_id, "degraded", by="system", reason="mesh identity terminated")
            report[agent_id] = health.status
        return report

    def record(self, agent_id: str, ok: bool, duration_ms: float, error: Optional[str] = None) -> None:
        """Feed an outcome back into health and into the relevance engine's reliability term."""
        health = self.health(agent_id)
        health.runs += 1
        health.total_ms += duration_ms
        if ok:
            health.consecutive_failures = 0
            if health.status == "degraded":
                self.set_status(agent_id, "active", by="system", reason="recovered")
        else:
            health.failures += 1
            health.consecutive_failures += 1
            health.last_error = error
            if health.consecutive_failures >= self.DEGRADE_AFTER and health.status == "active":
                self.set_status(agent_id, "degraded", by="system",
                                reason=f"{health.consecutive_failures} consecutive failures")

    # -- instances --------------------------------------------------------
    def instance(self, agent_id: str):
        """The canonical agent's mesh identity, created on first use."""
        manifest = self.get(agent_id)
        with self._lock:
            try:
                agent = self._rt.agents.get(manifest.id)
                if agent.state != "terminated":
                    return agent
            except NotFound:
                pass
            template = self._rt.agent_templates.get(manifest.id)
            policy = self._rt.agent_factory._policy(template, self._rt.policy)
            agent = self._rt.mesh.adopt_root(manifest.id, template, name=manifest.name, policy=policy)
            agent.group = "pantheon"
            return agent

    def worker(self, agent_id: str, mission_id: str, *, tools: Optional[list] = None):
        """A one-branch worker: isolated context, grant derived from (never wider than) its agent."""
        manifest = self.get(agent_id)
        if not self.available(agent_id):
            raise JarvisError(f"{manifest.name} is not available ({self.health(agent_id).status})")
        health = self._health[agent_id]
        if health.active >= manifest.max_concurrency:
            raise JarvisError(f"{manifest.name} is at its concurrency limit ({manifest.max_concurrency})")
        parent = self.instance(agent_id)
        with self._lock:
            n = self._workers[agent_id] = self._workers.get(agent_id, 0) + 1
        worker = self._rt.agent_factory.create(
            manifest.id, parent=parent, granted_by=parent.id, name=f"{manifest.name}·{n}", ephemeral=True,
            group=f"mission:{mission_id}", tools=tools)
        parent.children.append(worker.id) if worker.id not in parent.children else None
        health.active += 1
        return worker

    def release(self, agent_id: str, worker) -> None:
        health = self._health[agent_id]
        health.active = max(0, health.active - 1)
        if worker.state != "terminated":
            self._rt.lifecycle.terminate(worker, reason="branch finished")

    def snapshot(self) -> list:
        out = []
        for m in self._manifests.values():
            data = m.to_dict()
            data["health"] = self._health[m.id].to_dict()
            data["instantiated"] = False
            try:
                agent = self._rt.agents.get(m.id)
                data["instantiated"], data["state"] = agent.state != "terminated", agent.state
            except NotFound:
                data["state"] = "dormant"
            data["resolved_tools"] = [s.name for s in self.tools_for(m.id)]
            out.append(data)
        return out
