"""The control API: every operator action as a route over the one runtime.

Transport-free on purpose — :meth:`ControlAPI.dispatch` takes a method, a
path and a JSON body and returns ``(status, payload)``. The HTTP server is a
thin shell around it, and tests call it directly. Each route calls the same
managers the agents use (there is no second implementation of anything), and
every caller here is the ``operator`` principal.
"""

import asyncio
import dataclasses
import logging
import re
import time
from typing import Any, Awaitable, Callable, Optional

from jarvis_core.errors import JarvisError, NotFound, SchemaValidationError
from jarvis_agents.controller import CONTROLS
from jarvis_agents.runtime import ASSISTANT, OPERATOR, JarvisRuntime

logger = logging.getLogger(__name__)

_STATUS = {"not_found": 404, "permission_denied": 403, "schema_invalid": 400, "config_invalid": 400,
           "budget_exceeded": 429, "unsupported_control": 409, "invalid_transition": 409, "unavailable": 503,
           "offline_violation": 403, "model_unavailable": 503, "insufficient_resources": 503, "runtime_failed": 502}

Handler = Callable[..., Awaitable[Any]]


class Unavailable(JarvisError):
    code = "unavailable"


def _require(body: dict, *names: str) -> list:
    missing = [n for n in names if body.get(n) in (None, "")]
    if missing:
        raise SchemaValidationError(f"missing field(s): {', '.join(missing)}")
    return [body[n] for n in names]


class ControlAPI:
    def __init__(self, runtime: JarvisRuntime):
        self.rt = runtime
        self._routes: list = []
        self._chat: Optional[asyncio.Task] = None
        r = self._route
        r("GET", "/api/state", self.state)
        r("GET", "/api/config", self.config)
        r("POST", "/api/chat", self.chat)
        r("POST", "/api/control", self.control)
        # agents and tasks
        r("GET", "/api/agents", self.agents)
        r("POST", "/api/agents", self.spawn_agent)
        r("GET", "/api/agents/{id}", self.agent)
        r("DELETE", "/api/agents/{id}", self.terminate_agent)
        r("POST", "/api/agents/{id}/tasks", self.assign_task)
        r("POST", "/api/agents/{id}/messages", self.message_agent)
        r("GET", "/api/templates", self.templates)
        r("POST", "/api/templates", self.save_template)
        r("DELETE", "/api/templates/{id}", self.delete_template)
        r("GET", "/api/tasks", self.tasks)
        r("GET", "/api/tasks/{id}", self.task)
        # tools
        r("GET", "/api/tools", self.tools)
        r("GET", "/api/invocations", self.invocations)
        r("GET", "/api/forge", self.forge)
        r("POST", "/api/forge", self.forge_draft)
        r("GET", "/api/forge/{id}", self.forge_describe)
        r("POST", "/api/forge/{id}/{verb}", self.forge_action)
        # MCP
        r("GET", "/api/mcp", self.mcp)
        r("POST", "/api/mcp", self.mcp_create)
        r("DELETE", "/api/mcp/{id}", self.mcp_delete)
        r("POST", "/api/mcp/{id}/{verb}", self.mcp_action)
        # workflows
        r("GET", "/api/workflows", self.workflows)
        r("POST", "/api/workflows", self.save_workflow)
        r("DELETE", "/api/workflows/{id}", self.delete_workflow)
        r("POST", "/api/workflows/{id}/run", self.run_workflow)
        r("GET", "/api/workflow-runs/{id}", self.workflow_run)
        # memory
        r("GET", "/api/memory", self.memory)
        r("GET", "/api/memory/threads/{id}", self.memory_thread)
        r("DELETE", "/api/memory/threads/{id}", self.forget_thread)
        r("POST", "/api/memory/search", self.memory_search)
        r("POST", "/api/memory/entries", self.memory_add)
        r("GET", "/api/memory/entries/{id}", self.memory_entry)
        r("DELETE", "/api/memory/entries/{id}", self.forget_entry)
        # speech
        r("GET", "/api/speech", self.speech)
        r("POST", "/api/speech/interrupt", self.speech_interrupt)
        r("POST", "/api/speech/stages/{id}", self.speech_stage)
        r("POST", "/api/speech/profiles/{id}", self.speech_profile)
        r("POST", "/api/speech/analyze", self.speech_analyze)
        # observability and approvals
        r("GET", "/api/traces", self.traces)
        r("GET", "/api/traces/{id}", self.trace)
        r("GET", "/api/events", self.events)
        r("GET", "/api/approvals", self.approvals)
        r("POST", "/api/approvals/{id}", self.resolve_approval)
        from jarvis_ops.pantheon_api import PantheonAPI

        self.pantheon = PantheonAPI(self)
        from jarvis_ops.ai_api import LocalAIAPI

        self.local_ai = LocalAIAPI(self)

    def _route(self, method: str, pattern: str, handler: Handler) -> None:
        regex = re.compile("^" + re.sub(r"\{(\w+)\}", r"(?P<\1>[^/]+)", pattern) + "$")
        self._routes.append((method, regex, handler))

    async def dispatch(self, method: str, path: str, query: Optional[dict] = None, body: Optional[dict] = None) -> tuple:
        """Run one request. Returns ``(http_status, json_payload)``; never raises."""
        allowed = False
        for route_method, regex, handler in self._routes:
            match = regex.match(path)
            if not match:
                continue
            if route_method != method:
                allowed = True
                continue
            try:
                payload = await handler(query or {}, body or {}, **match.groupdict())
                return 200, payload if payload is not None else {"ok": True}
            except JarvisError as exc:
                return _STATUS.get(exc.code, 400), {"error": exc.to_dict()}
            except Exception:
                logger.exception("control API %s %s failed", method, path)
                return 500, {"error": {"code": "internal_error", "message": "the request failed; see the log"}}
        if allowed:
            return 405, {"error": {"code": "method_not_allowed", "message": f"{method} is not supported here"}}
        return 404, {"error": {"code": "not_found", "message": f"no route {path}"}}

    def _pantheon_stats(self):
        p = self.rt.pantheon
        if p is None:
            return None
        return {"hitl": p.governance.hitl.list(pending_only=True), "active_missions": len(p.workflow.active()),
                "quarantined": len(p.governance.quarantine.list(status="held")), "routing": p.config.routing}

    # -- overview ---------------------------------------------------------
    async def state(self, q, b):
        rt = self.rt
        snapshot = rt.mesh.snapshot()
        running = [dict(rt.engine.invocation(c), call_id=c) for c in rt.engine.running()]
        speech = rt.services.get("speech")
        return {
            "now": time.time(), "last_seq": rt.obs.bus.last_seq,
            "assistant": {"id": ASSISTANT, "model": rt.model, "strategy": rt.policy.strategy},
            "counts": dict(snapshot["counts"], tools=len(rt.registry.list()), running_invocations=len(running),
                           pending_approvals=len(rt.approvals.pending()),
                           mcp_servers=len(rt.mcp.repository.list()),
                           workflows_active=len(rt.workflows.active())),
            "tree": snapshot["tree"], "active_tasks": snapshot["active_tasks"],
            "running_invocations": [{"call_id": i["call_id"], "tool": i["call"]["name"], "principal": i["principal"],
                                     "started": i.get("started"), "group": i["call"].get("group")} for i in running],
            "workflows": [r.to_dict() for r in rt.workflows.active()],
            "approvals": rt.approvals.pending(),
            "metrics": rt.obs.metrics.snapshot(),
            "scheduler": {"max_concurrency": rt.scheduler.global_limiter.limit, "active": rt.scheduler.global_limiter.active,
                          "waiting": rt.scheduler.global_limiter.waiting, "peak_parallel": rt.scheduler.peak_parallel},
            "speech": speech.stats() if speech is not None else None,
            "memory": self._memory_stats(),
            "pantheon": self._pantheon_stats(),
            "ai": self._ai_stats(),
            "controls": {level: list(actions) for level, actions in CONTROLS.items()},
            "approval": {"mode": rt.approvals.mode, "has_approver": rt.approvals.has_approver},
        }

    def _ai_stats(self):
        ai = getattr(self.rt, "ai", None)
        if ai is None:
            return None
        gateway = ai.gateway
        return {"mode": ai.policy.mode(), "profile": ai.router.profile, "pressure": ai.monitor.pressure(), "loaded": ai.resources.loaded(),
                "active": len(gateway.active), "totals": dict(gateway.totals), "models": len(ai.registry.list())}

    def _memory_stats(self):
        if self.rt.memory is None:
            return None
        stats = self.rt.memory.stats()
        out = {k: stats[k] for k in stats if k != "policy"}
        out["entries"] = sum(stats.get("by_scope", {}).values())
        return out

    async def config(self, q, b):
        return self.rt.obs.redactor.redact(self.rt.config.to_dict())

    async def chat(self, q, b):
        """Send the assistant a message. Activity streams over /api/events; the reply is returned."""
        (text,) = _require(b, "text")
        final: dict = {}
        async for event in self.rt.respond(str(text), thread_id=str(b.get("thread_id") or "dashboard")):
            if event.type == "final":
                final = event.data
        return {"text": final.get("text", ""), "stop_reason": final.get("stop_reason"),
                "tokens": final.get("tokens"), "tool_calls": final.get("tool_calls")}

    async def control(self, q, b):
        action, target = _require(b, "action", "target")
        if not isinstance(target, dict):
            raise SchemaValidationError("target must be an object with a level (and an id)")
        params = b.get("params") or {}
        if not isinstance(params, dict):
            raise SchemaValidationError("params must be an object")
        return await self.rt.controller.act(str(action), target, by=OPERATOR, **params)

    # -- agents and tasks -------------------------------------------------
    async def agents(self, q, b):
        agents = self.rt.agents.all() if q.get("all") else self.rt.agents.live()
        return {"agents": [a.to_dict() for a in agents], "tree": self.rt.mesh.tree()}

    async def agent(self, q, b, id):
        return await self.rt.controller.act("observe", {"level": "agent", "id": id}, by=OPERATOR)

    async def spawn_agent(self, q, b):
        (template,) = _require(b, "template")
        agent = self.rt.mesh.spawn(template, by=OPERATOR, parent_id=b.get("parent_id") or None,
                                   name=b.get("name") or None, group=b.get("group") or None)
        return agent.to_dict()

    async def terminate_agent(self, q, b, id):
        if id == ASSISTANT:
            raise SchemaValidationError("the root assistant cannot be terminated")
        return {"terminated": self.rt.mesh.terminate(id, by=OPERATOR)}

    async def assign_task(self, q, b, id):
        (goal,) = _require(b, "goal")
        if id == ASSISTANT:
            raise SchemaValidationError("talk to the assistant through /api/chat")
        return self.rt.mesh.assign(id, str(goal), by=OPERATOR, context=str(b.get("context") or "")).to_dict(with_result=False)

    async def message_agent(self, q, b, id):
        (content,) = _require(b, "content")
        return self.rt.mesh.send(OPERATOR, id, str(content))

    async def templates(self, q, b):
        return {"templates": [t.to_dict() for t in self.rt.agent_templates.list()]}

    async def save_template(self, q, b):
        return self.rt.agent_templates.save(b, created_by=OPERATOR).to_dict()

    async def delete_template(self, q, b, id):
        self.rt.agent_templates.delete(id)

    async def tasks(self, q, b):
        status = q.get("status").split(",") if q.get("status") else None
        records = self.rt.tasks.list(limit=min(int(q.get("limit", 100)), 500), agent_id=q.get("agent_id"), status=status)
        for record in records:  # the list view does not need full transcripts
            result = record.pop("result", None) or {}
            record["summary"] = {"text": (result.get("text") or "")[:300], "tokens": result.get("tokens"),
                                 "tool_calls": result.get("tool_calls"), "iterations": result.get("iterations")}
        return {"tasks": records}

    async def task(self, q, b, id):
        observed = await self.rt.controller.act("observe", {"level": "task", "id": id}, by=OPERATOR, trace=True)
        observed["analysis"] = await self.rt.controller.act("analyze", {"level": "task", "id": id}, by=OPERATOR)
        # A delegated task shares its trace with the whole turn: show only its own subtree.
        stack = list(observed.get("trace") or [])
        while stack:
            node = stack.pop()
            if node.get("kind") == "task" and node.get("task_id") == id:
                observed["trace"] = [node]
                break
            stack.extend(node.get("children") or [])
        return observed

    # -- tools ------------------------------------------------------------
    async def tools(self, q, b):
        rt = self.rt
        specs = rt.registry.list(include_disabled=True)
        return {"tools": [dict(s.to_dict(), needs_approval=rt.approvals.needs_approval(s),
                               assistant_can_use=rt.permissions.allowed(ASSISTANT, s)) for s in specs],
                "grants": rt.permissions.snapshot()}

    async def invocations(self, q, b):
        items = self.rt.engine.invocations(min(int(q.get("limit", 100)), 500), status=q.get("status"))
        return {"invocations": [
            {"call_id": i["call_id"], "tool": i["call"]["name"], "args": self.rt.obs.redactor.redact(i["call"]["args"]),
             "group": i["call"].get("group"), "depends_on": i["call"].get("depends_on", []),
             "principal": i["principal"], "status": i["status"], "started": i.get("started"),
             "ended": (i.get("result") or {}).get("ended"), "duration_ms": (i.get("result") or {}).get("duration_ms"),
             "attempts": (i.get("result") or {}).get("attempts"), "error": (i.get("result") or {}).get("error"),
             "provenance": i.get("provenance")} for i in items]}

    async def forge(self, q, b):
        return {"catalog": self.rt.forge.catalog(), "templates": self.rt.forge.templates()}

    async def forge_describe(self, q, b, id):
        return self.rt.forge.describe(id)

    async def forge_draft(self, q, b):
        """Draft a tool from a definition, a template or a plain-language instruction."""
        forge = self.rt.forge
        if b.get("definition"):
            return forge.draft(b["definition"], created_by=OPERATOR, note=b.get("note"))
        if b.get("template"):
            return forge.from_template(b["template"], b.get("params") or {}, created_by=OPERATOR)
        if b.get("instruction"):
            return await forge.draft_from_instruction(str(b["instruction"]), created_by=OPERATOR)
        raise SchemaValidationError("give one of: definition, template (+params), instruction")

    async def forge_action(self, q, b, id, verb):
        forge = self.rt.forge
        if verb == "test":
            return await forge.test(id, b.get("version"), cases=b.get("cases"))
        if verb == "publish":
            return await forge.publish(id, b.get("version"), requested_by=OPERATOR)
        if verb == "deactivate":
            forge.deactivate(id, by=OPERATOR)
            return forge.describe(id)
        if verb == "rollback":
            (version,) = _require(b, "version")
            return forge.rollback(id, int(version), by=OPERATOR)
        raise NotFound(f"unknown tool action '{verb}'")

    # -- MCP --------------------------------------------------------------
    async def mcp(self, q, b):
        return {"servers": self.rt.obs.redactor.redact(self.rt.mcp.status()),
                "capabilities": self.rt.mcp.discover(),
                "allowed_commands": list(self.rt.config.mcp.allowed_commands)}

    async def mcp_create(self, q, b):
        return self.rt.mcp.create(b, created_by=OPERATOR)

    async def mcp_delete(self, q, b, id):
        await self.rt.mcp.delete(id, by=OPERATOR)

    async def mcp_action(self, q, b, id, verb):
        mcp = self.rt.mcp
        if verb == "enable":
            return await mcp.enable(id, by=OPERATOR)
        if verb == "disable":
            return await mcp.disable(id, by=OPERATOR)
        if verb == "restart":
            return await mcp.restart(id)
        if verb == "refresh":
            return {"tools": await mcp.refresh(id)}
        if verb == "test":
            return await mcp.test(id, by=OPERATOR)
        if verb == "health":
            return {"state": await mcp.check_health(id)}
        raise NotFound(f"unknown MCP action '{verb}'")

    # -- workflows --------------------------------------------------------
    async def workflows(self, q, b):
        runs = self.rt.workflows.repository.runs(min(int(q.get("limit", 30)), 200))
        # Stored records are written at start and end; a run in flight is read live.
        live = {r.id: r.to_dict() for r in self.rt.workflows.active()}
        return {"workflows": self.rt.workflows.repository.list(), "runs": [live.get(r["id"], r) for r in runs]}

    async def save_workflow(self, q, b):
        return self.rt.workflows.repository.save(b, created_by=OPERATOR)

    async def delete_workflow(self, q, b, id):
        self.rt.workflows.repository.delete(id)

    async def run_workflow(self, q, b, id):
        run = self.rt.workflows.start(id, b.get("inputs") or {}, by=OPERATOR, dry_run=bool(b.get("dry_run")))
        return run.to_dict()

    async def workflow_run(self, q, b, id):
        return self.rt.workflows.record(id)

    # -- memory -----------------------------------------------------------
    def _memory(self):
        if self.rt.memory is None:
            raise Unavailable("memory is disabled (memory.enabled)")
        return self.rt.memory

    async def memory(self, q, b):
        memory = self._memory()
        return {"stats": self._memory_stats(), "threads": memory.list_threads(),
                "scopes": memory.repository.list_scopes(), "access": memory.policy.describe()}

    async def memory_thread(self, q, b, id):
        return self._memory().hierarchy(id)

    async def forget_thread(self, q, b, id):
        return {"removed": self._memory().forget(thread_id=id, principal=ASSISTANT)}

    async def memory_search(self, q, b):
        (query,) = _require(b, "query")
        # The operator inspects with the assistant's view of memory: threads, shared scopes and global.
        hits = await self._memory().search(str(query), principal=ASSISTANT, top_k=min(int(b.get("limit", 8)), 50),
                                           scopes=b.get("scopes") or None, thread_id=b.get("thread_id") or None,
                                           min_score=float(b.get("min_score", 0.0)))
        return {"hits": [{"entry": h.entry.to_dict(), "score": round(h.score, 4), "breakdown": h.breakdown} for h in hits]}

    async def memory_add(self, q, b):
        (content,) = _require(b, "content")
        entry = await self._memory().remember(str(content), kind=b.get("kind", "note"), scope=b.get("scope", "global"),
                                              principal=ASSISTANT, topic=b.get("topic") or None,
                                              provenance={"added_by": OPERATOR})
        return entry.to_dict()

    async def memory_entry(self, q, b, id):
        memory = self._memory()
        return {"entry": memory.get_entry(id), "history": memory.history(id)}

    async def forget_entry(self, q, b, id):
        return {"removed": self._memory().forget(entry_id=id, principal=ASSISTANT)}

    # -- speech -----------------------------------------------------------
    def _speech(self):
        speech = self.rt.services.get("speech")
        if speech is None:
            raise Unavailable("voice output is not running (start JARVIS with --output voice)")
        return speech

    async def speech(self, q, b):
        speech = self.rt.services.get("speech")
        config = dataclasses.asdict(self.rt.config.speech)
        if speech is None:
            return {"running": False, "config": config}
        return {"running": True, "config": config, "stats": speech.stats(), "pipeline": speech.describe_pipeline(),
                "profiles": [p.to_dict() for p in speech.profiles.list()]}

    async def speech_interrupt(self, q, b):
        dropped = self._speech().interrupt()
        self.rt.stop_current_turn("interrupted from the dashboard")
        return {"dropped_chunks": len(dropped)}

    async def speech_stage(self, q, b, id):
        speech = self._speech()
        speech.orchestrator.set_enabled(id, bool(b.get("enabled")))
        return {"stages": speech.orchestrator.describe()}

    async def speech_profile(self, q, b, id):
        """Create a profile, or store changes to an existing one as a new version."""
        profiles = self._speech().profiles
        changes = {k: v for k, v in b.items() if k not in ("name", "version", "preset")}
        if profiles.exists(id) and not profiles.get(id).preset:
            return profiles.update(id, **changes).to_dict()
        if profiles.exists(id):
            raise SchemaValidationError(f"'{id}' is a built-in profile; save your changes under another name")
        return profiles.clone(str(b.get("base") or self.rt.config.speech.default_profile), id,
                              **{k: v for k, v in changes.items() if k != "base"}).to_dict()

    async def speech_analyze(self, q, b):
        """Show how a piece of text would be chunked, read for tone and planned — without speaking it."""
        from jarvis_speech.chunking import chunk_text
        from jarvis_speech.emotion import EmotionAnalysisEngine
        from jarvis_speech.profiles import VoiceProfileManager
        from jarvis_speech.prosody import ProsodyPlanner

        (text,) = _require(b, "text")
        speech = self.rt.services.get("speech")
        cfg = self.rt.config.speech
        profiles = speech.profiles if speech is not None else VoiceProfileManager(self.rt.db)
        profile = profiles.get(str(b.get("profile") or cfg.default_profile))
        engine = EmotionAnalysisEngine()
        planner = ProsodyPlanner(profiles, smoothing=cfg.transition_smoothing, enabled=cfg.prosody_enabled)
        out, previous = [], []
        for chunk in chunk_text(str(text)[:4000]):
            estimate = engine.analyze(chunk.display_text, user_text=str(b.get("user_text") or ""), previous=previous[-3:],
                                      is_question=chunk.is_question, is_exclamation=chunk.is_exclamation)
            previous.append(chunk.display_text)
            plan = planner.plan(chunk, estimate, profile)
            out.append({"chunk": chunk.to_dict(), "emotion": estimate.to_dict(), "plan": plan.to_dict()})
        return {"profile": profile.name, "chunks": out,
                "note": "Tone is inferred from wording alone and is uncertain; low-confidence estimates are damped."}

    # -- observability and approvals -------------------------------------
    async def traces(self, q, b):
        return {"traces": self.rt.obs.traces.list_traces(min(int(q.get("limit", 50)), 200))}

    async def trace(self, q, b, id):
        tree = self.rt.obs.traces.tree(id)
        if not tree:
            raise NotFound(f"no trace '{id}'")
        return {"trace_id": id, "tree": tree,
                "events": [e.to_dict() for e in self.rt.obs.bus.history(trace_id=id, limit=500)]}

    async def events(self, q, b):
        types = q.get("types").split(",") if q.get("types") else None
        events = self.rt.obs.bus.history(since_seq=int(q.get("since", 0)), types=types,
                                         limit=min(int(q.get("limit", 200)), 1000))
        return {"events": [e.to_dict() for e in events], "last_seq": self.rt.obs.bus.last_seq}

    async def approvals(self, q, b):
        return {"pending": self.rt.approvals.pending(), "history": self.rt.approvals.history(50),
                "mode": self.rt.approvals.mode}

    async def resolve_approval(self, q, b, id):
        if "approved" not in b:
            raise SchemaValidationError("missing field(s): approved")
        done = self.rt.approvals.resolve(id, bool(b["approved"]), by=OPERATOR, reason=b.get("reason") or None,
                                         remember=bool(b.get("remember")))
        if not done:
            raise NotFound(f"approval '{id}' is not pending (already answered or expired)")
        return {"resolved": True}
