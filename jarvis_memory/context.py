"""Memory as the runtime's conversation context, and as tools agents can use."""

import asyncio
import logging
from typing import Optional

from jarvis_core.errors import PermissionDenied
from jarvis_memory.manager import MemoryManager
from jarvis_memory.models import agent_scope
from jarvis_tools.engine import ToolContext
from jarvis_tools.registry import tool

logger = logging.getLogger(__name__)


class MemoryContext:
    """A :class:`jarvis_agents.context.ContextProvider` backed by :class:`MemoryManager`.

    Before a turn it supplies the thread's recent window plus one delimited
    block of recalled material (rolling summary, standing decisions, retrieved
    memories). After a turn it stores the exchange and digests of the tool
    results, then compacts in the background so the user never waits for it.
    """

    def __init__(self, manager: MemoryManager):
        self.manager = manager
        self._background: set = set()

    async def build(self, thread_id: str, user_text: str, *, principal: str) -> list:
        bundle = await self.manager.build_context(thread_id, user_text, principal=principal)
        return bundle.to_messages()

    async def record(self, thread_id: str, user_text: str, assistant_text: str, *,
                     principal: str, results: Optional[list] = None) -> None:
        await self.manager.add_turn(thread_id, "user", user_text, principal=principal)
        for result in results or []:
            if result.get("ok") and result.get("output") is not None:
                provenance = result.get("provenance") or {}
                await self.manager.record_tool_result(
                    thread_id, result["name"], provenance.get("args_digest", ""), result["output"],
                    principal=principal, provenance={k: provenance[k] for k in ("trace_id", "span_id", "call_id") if k in provenance},
                )
        await self.manager.add_turn(thread_id, "assistant", assistant_text, principal=principal, agent_id=principal)
        task = asyncio.ensure_future(self._compact(thread_id, principal))
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    async def _compact(self, thread_id: str, principal: str) -> None:
        try:
            await self.manager.maybe_compact(thread_id, principal=principal)
        except Exception:  # compaction is maintenance; a failure must not surface in a conversation
            logger.exception("memory compaction failed for thread %s", thread_id)

    async def flush(self) -> None:
        """Wait for background compaction (shutdown, tests)."""
        if self._background:
            await asyncio.gather(*list(self._background), return_exceptions=True)

    def clear(self, thread_id: str) -> None:
        self.manager.forget(thread_id=thread_id)

    def history(self, thread_id: str) -> list:
        """The verbatim recent window (what the legacy ``conversation_history`` exposed)."""
        window = self.manager.config.recent_turns * 2
        entries = self.manager.repository.query(
            scopes=[f"thread:{thread_id}"], kinds=["message"], thread_id=thread_id, newest_first=True, limit=window,
        )[::-1] if window else []
        return [{"role": e.role or "user", "content": e.content} for e in entries]


def memory_tools(manager: MemoryManager) -> list:
    """``remember`` / ``recall`` for agents. Scope checks are the manager's, per calling principal."""

    def scope_for(ctx: ToolContext, where: str) -> str:
        if where == "private":
            return agent_scope(ctx.principal)
        mesh = ctx.services.get("mesh")
        group = None
        if mesh is not None:
            try:
                group = mesh.registry.get(ctx.principal).group
            except Exception:
                group = None
        if where == "team":
            if not group:
                raise PermissionDenied("this agent is not part of a team with shared memory")
            return f"shared:{group}"
        return "global"

    @tool(
        "remember",
        "Store a fact, decision, constraint or note in long-term memory so it is available in later "
        "conversations. Use for things worth keeping, not for chit-chat.",
        {"type": "object", "required": ["content"], "properties": {
            "content": {"type": "string", "minLength": 3, "maxLength": 2000},
            "kind": {"enum": ["note", "fact", "decision", "constraint", "task"], "default": "note"},
            "where": {"enum": ["private", "team", "global"], "default": "private",
                      "description": "private: only you; team: your agent group; global: every conversation."},
            "topic": {"type": "string", "maxLength": 60}}},
        side_effects="write", capabilities={"memory.write"}, requires_approval=False, source="memory",
    )
    async def remember(ctx: ToolContext, content: str, kind: str = "note", where: str = "private",
                       topic: Optional[str] = None) -> dict:
        scope = scope_for(ctx, where)
        if ctx.dry_run:
            return {"simulated": True, "scope": scope}
        entry = await manager.remember(content, kind=kind, scope=scope, principal=ctx.principal, topic=topic,
                                       importance=0.7 if kind in ("decision", "constraint", "task") else 0.5)
        return {"id": entry.id, "scope": scope, "kind": kind}

    @tool(
        "recall",
        "Search long-term memory (earlier conversations, stored facts and decisions) for something "
        "relevant to a query. Returns the best matches with their ids and dates.",
        {"type": "object", "required": ["query"], "properties": {
            "query": {"type": "string", "minLength": 2},
            "limit": {"type": "integer", "minimum": 1, "maximum": 10, "default": 4}}},
        side_effects="read", capabilities={"memory.read"}, source="memory",
    )
    async def recall(ctx: ToolContext, query: str, limit: int = 4) -> dict:
        hits = await manager.search(query, principal=ctx.principal, top_k=limit)
        return {"matches": [{"id": h.entry.id, "kind": h.entry.kind, "scope": h.entry.scope,
                             "content": h.entry.content, "score": round(h.score, 3),
                             "created_at": h.entry.created_at} for h in hits]}

    return [remember, recall]
