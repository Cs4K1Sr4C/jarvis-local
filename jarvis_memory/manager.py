"""The memory facade the rest of the runtime talks to."""

import asyncio
import json
import time
from typing import Any, Dict, List, Optional, Sequence

from jarvis_core.db import Database
from jarvis_core.errors import NotFound, SchemaValidationError
from jarvis_core.tracing import Observability
from jarvis_memory.compaction import MemoryCompactionEngine
from jarvis_memory.distiller import MemoryDistiller
from jarvis_memory.embeddings import Embedder, HashingEmbedder
from jarvis_memory.keyword_index import KeywordIndex
from jarvis_memory.models import (
    KINDS, PINNED_KINDS, CompactionReport, ContextBundle, MemoryEntry, MemoryHit, agent_scope, thread_scope,
)
from jarvis_memory.policy import DEFAULT_PRINCIPAL, MemoryAccessPolicy
from jarvis_memory.repository import MemoryRepository
from jarvis_memory.retrieval import MemoryRetrievalManager, RetrievalQuery
from jarvis_memory.summarizer import ExtractiveSummarizer, Summarizer
from jarvis_memory.text import estimate_tokens
from jarvis_memory.vector_index import VectorIndexManager


class MemoryManager:
    """Hierarchical, scope-isolated conversation memory.

    Layers, from most to least immediate:

    * the verbatim *recent window* of a thread (``recent_turns``);
    * *pinned* standing items — decisions, constraints, open tasks;
    * the thread's *rolling summaries* (level 1 … N);
    * everything else, reachable through hybrid *retrieval* on demand.

    Every read and write is checked against the :class:`MemoryAccessPolicy`
    for the calling principal.
    """

    def __init__(
        self,
        config,
        db: Database,
        obs: Observability,
        *,
        embedder: Optional[Embedder] = None,
        summarizer: Optional[Summarizer] = None,
        policy: Optional[MemoryAccessPolicy] = None,
        use_fts: Optional[bool] = None,
    ):
        self.config = config
        self._obs = obs
        self.policy = policy or MemoryAccessPolicy()
        self.repository = MemoryRepository(db)
        self.embedder = embedder or HashingEmbedder(config.embedding_dim)
        self.vectors = VectorIndexManager(db, self.repository, self.embedder)
        self.keywords = KeywordIndex(db, self.repository, use_fts=use_fts)
        self.retrieval = MemoryRetrievalManager(
            self.repository, self.vectors, self.keywords, obs,
            recency_half_life_days=config.recency_half_life_days,
            vector_weight=config.vector_weight,
        )
        self.distiller = MemoryDistiller(self.repository, self.vectors, dedup_threshold=config.dedup_threshold)
        self.compaction = MemoryCompactionEngine(
            self.repository,
            summarizer or ExtractiveSummarizer(max_chars=config.summary_max_chars),
            obs,
            recent_turns=config.recent_turns,
            compact_after_turns=config.compact_after_turns,
            summary_fanout=config.summary_fanout,
            offload=self._io,
        )
        self.repository.purge_expired()
        self.enforce_retention()

    async def _io(self, fn, *args, **kwargs):
        """Run a write that embeds text; off the event loop only if embedding is a network call."""
        if self.embedder.is_remote:
            return await asyncio.to_thread(fn, *args, **kwargs)
        return fn(*args, **kwargs)

    # -- writing ----------------------------------------------------------
    async def add_turn(
        self,
        thread_id: str,
        role: str,
        content: str,
        *,
        principal: str = DEFAULT_PRINCIPAL,
        agent_id: Optional[str] = None,
        metadata: Optional[dict] = None,
    ) -> MemoryEntry:
        """Append one message to a thread and extract its durable items."""
        scope = thread_scope(thread_id)
        self.policy.check_write(principal, scope)
        entry = MemoryEntry(
            id="", kind="message", scope=scope, thread_id=thread_id, role=role, content=content,
            agent_id=agent_id, metadata=dict(metadata or {}), importance=0.3,
            provenance=self._obs.provenance(),
        )

        def write() -> List[MemoryEntry]:
            self.repository.add(entry)
            return self.distiller.ingest(entry)

        extracted = await self._io(write)
        self._obs.emit("memory.write", {
            "entry_id": entry.id, "kind": "message", "scope": scope, "role": role,
            "tokens": entry.tokens, "extracted": [{"id": e.id, "kind": e.kind} for e in extracted],
        })
        return entry

    async def remember(
        self,
        content: str,
        *,
        kind: str = "note",
        scope: str = "global",
        principal: str = DEFAULT_PRINCIPAL,
        topic: Optional[str] = None,
        importance: float = 0.5,
        metadata: Optional[dict] = None,
        expires_in_s: Optional[float] = None,
        provenance: Optional[dict] = None,
    ) -> MemoryEntry:
        """Store an explicit long-term memory in ``scope``."""
        self.policy.check_write(principal, scope)
        now = time.time()
        entry = MemoryEntry(
            id="", kind=kind, scope=scope, content=content, topic=topic, importance=importance,
            thread_id=scope.split(":", 1)[1] if scope.startswith("thread:") else None,
            agent_id=scope.split(":", 1)[1] if scope.startswith("agent:") else None,
            metadata=dict(metadata or {}), created_at=now,
            expires_at=now + expires_in_s if expires_in_s is not None else None,
            provenance={**self._obs.provenance(), "written_by": principal, **(provenance or {})},
        )
        await self._io(self.repository.add, entry)
        self._obs.emit("memory.write", {"entry_id": entry.id, "kind": kind, "scope": scope, "tokens": entry.tokens})
        return entry

    async def record_tool_result(
        self,
        thread_id: str,
        tool_name: str,
        args: Any,
        output: Any,
        *,
        principal: str = DEFAULT_PRINCIPAL,
        provenance: Optional[dict] = None,
    ) -> MemoryEntry:
        """Store a bounded digest of a tool invocation in the thread's execution memory.

        Tool output can be megabytes; only the head and tail are kept (with the
        original size noted) so the memory stays searchable and affordable. The
        full output remains available through the execution trace.
        """
        scope = thread_scope(thread_id)
        self.policy.check_write(principal, scope)
        redact = self._obs.redactor.redact
        text = output if isinstance(output, str) else json.dumps(output, default=str, ensure_ascii=False)
        limit = self.config.tool_digest_chars
        digest = text
        if len(text) > limit:
            head = limit * 2 // 3
            digest = f"{text[:head]} … [{len(text) - limit} chars omitted] … {text[-(limit - head):]}"
        safe_args = redact(args)
        arg_text = json.dumps(safe_args, default=str, ensure_ascii=False)
        if len(arg_text) > 200:
            arg_text = arg_text[:200] + "…"
        entry = MemoryEntry(
            id="", kind="tool_result", scope=scope, thread_id=thread_id, role="tool",
            content=f"{tool_name}({arg_text}) → {redact(digest)}", importance=0.4,
            metadata={"tool": tool_name, "args": safe_args, "output_chars": len(text)},
            provenance={**self._obs.provenance(), **(provenance or {})},
        )
        await self._io(self.repository.add, entry)
        self._obs.emit("memory.write", {
            "entry_id": entry.id, "kind": "tool_result", "scope": scope, "tool": tool_name, "tokens": entry.tokens,
        })
        return entry

    # -- reading ----------------------------------------------------------
    def _default_scopes(self, principal: str, thread_id: Optional[str]) -> List[str]:
        """The thread, the principal's private scope and whatever shared scopes it may read."""
        scopes = [s for s in self.repository.list_scopes() if not s.startswith(("thread:", "agent:"))]
        scopes.append(agent_scope(principal))
        if thread_id is not None:
            scopes.append(thread_scope(thread_id))
        return self.policy.readable(principal, scopes)

    def _resolve_scopes(self, principal: str, scopes: Optional[Sequence[str]], thread_id: Optional[str]) -> List[str]:
        if scopes is None:
            return self._default_scopes(principal, thread_id)
        for scope in scopes:  # explicitly requested scopes fail loudly rather than silently
            self.policy.check_read(principal, scope)
        return list(scopes)

    async def search(
        self,
        query: str,
        *,
        principal: str = DEFAULT_PRINCIPAL,
        scopes: Optional[Sequence[str]] = None,
        kinds: Optional[Sequence[str]] = None,
        topic: Optional[str] = None,
        top_k: Optional[int] = None,
        expand: bool = False,
        thread_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        since: Optional[float] = None,
        until: Optional[float] = None,
        min_score: Optional[float] = None,
        token_budget: Optional[int] = None,
    ) -> List[MemoryHit]:
        """Hybrid search over the scopes ``principal`` may read.

        With ``scopes=None`` this covers the principal's own agent scope plus
        ``global``/``shared:*`` (and ``thread_id``'s scope when given).
        """
        return await self.retrieval.search(RetrievalQuery(
            text=query, scopes=self._resolve_scopes(principal, scopes, thread_id), kinds=kinds, topic=topic,
            thread_id=thread_id if scopes is not None else None, agent_id=agent_id, since=since, until=until,
            top_k=top_k or self.config.retrieval_top_k,
            min_score=self.config.retrieval_min_score if min_score is None else min_score,
            token_budget=token_budget, expand=expand,
        ))

    async def build_context(
        self,
        thread_id: str,
        query: str,
        *,
        principal: str = DEFAULT_PRINCIPAL,
        scopes: Optional[List[str]] = None,
        token_budget: Optional[int] = None,
    ) -> ContextBundle:
        """Assemble what memory contributes to the next model call for ``thread_id``.

        ``token_budget`` (default ``retrieval_token_budget``) bounds each of the
        three recalled sections — summary, pinned items, retrieved hits —
        separately; the verbatim recent window is always included in full.
        """
        scope = thread_scope(thread_id)
        self.policy.check_read(principal, scope)
        budget = token_budget if token_budget is not None else self.config.retrieval_token_budget
        with self._obs.span("memory.build_context", "memory", thread_id=thread_id) as span:
            window = self.config.recent_turns * 2
            recent_entries = self.repository.query(
                scopes=[scope], kinds=["message"], thread_id=thread_id, newest_first=True, limit=window
            )[::-1] if window else []
            recent = [{"role": e.role or "user", "content": e.content} for e in recent_entries]

            summaries = self.repository.query(scopes=[scope], kinds=["summary"], thread_id=thread_id)
            summary = self._pack_summaries(summaries, budget)

            search_scopes = self._resolve_scopes(principal, scopes, thread_id)
            pinned = self._pinned(search_scopes, budget)

            # Whatever is already in the prompt must not be retrieved into it again.
            exclude = {e.id for e in recent_entries} | {e.id for e in pinned} | {e.id for e in summaries}
            for item in pinned:
                exclude.update(item.source_ids)
            retrieved = await self.retrieval.search(RetrievalQuery(
                text=query, scopes=search_scopes, top_k=self.config.retrieval_top_k,
                kinds=[k for k in KINDS if k != "document"],  # documents reach a prompt only through the fenced retrieval path
                min_score=self.config.retrieval_min_score, token_budget=budget, exclude_ids=exclude,
            )) if query.strip() else []

            bundle = ContextBundle(recent=recent, summary=summary, pinned=pinned, retrieved=retrieved)
            bundle.token_estimate = sum(estimate_tokens(m["content"]) for m in bundle.to_messages())
            span.set(recent=len(recent), pinned=len(pinned), retrieved=len(retrieved), tokens=bundle.token_estimate)
            return bundle

    @staticmethod
    def _pack_summaries(summaries: List[MemoryEntry], budget: int) -> Optional[str]:
        """Join the active summaries chronologically, shedding the oldest low-level ones if over budget."""
        if not summaries:
            return None
        keep = list(summaries)
        # Highest level = widest coverage, so it is shed last; among equals drop the oldest.
        for victim in sorted(summaries, key=lambda s: (s.level, s.created_at)):
            if sum(s.tokens for s in keep) <= budget or len(keep) == 1:
                break
            keep.remove(victim)
        return "\n".join(s.content for s in keep)

    def _pinned(self, scopes: List[str], budget: int) -> List[MemoryEntry]:
        candidates = self.repository.query(scopes=scopes, kinds=PINNED_KINDS)
        candidates.sort(key=lambda e: (-e.importance, -e.created_at))
        chosen, used = [], 0
        for entry in candidates:
            if used + entry.tokens > budget:
                continue
            chosen.append(entry)
            used += entry.tokens
        chosen.sort(key=lambda e: e.created_at)
        return chosen

    # -- compaction and retention -----------------------------------------
    async def maybe_compact(self, thread_id: str, *, principal: str = DEFAULT_PRINCIPAL) -> Optional[CompactionReport]:
        """Compact the thread if enough turns have left the recent window."""
        self.policy.check_write(principal, thread_scope(thread_id))
        report = await self.compaction.compact(thread_id)
        if report is not None:
            self.enforce_retention()  # compaction is the natural moment the store has grown
        return report

    async def compact(self, thread_id: str, force: bool = True, *, principal: str = DEFAULT_PRINCIPAL) -> Optional[CompactionReport]:
        self.policy.check_write(principal, thread_scope(thread_id))
        return await self.compaction.compact(thread_id, force=force)

    def enforce_retention(self) -> int:
        """Apply expiry plus the configured age and size limits."""
        removed = self.repository.purge_expired()
        removed += self.repository.enforce_retention(
            retention_days=self.config.retention_days, max_entries=self.config.max_entries
        )
        if removed:
            self._obs.emit("memory.purge", {"removed": removed})
        return removed

    def forget(
        self,
        *,
        entry_id: Optional[str] = None,
        thread_id: Optional[str] = None,
        scope: Optional[str] = None,
        principal: str = DEFAULT_PRINCIPAL,
    ) -> int:
        """Permanently delete one entry, a whole thread, or a whole scope.

        This is a hard delete of rows, version history, vectors and keyword
        postings. Deleting an entry does not rewrite summaries that were built
        from it — forget the thread to erase a conversation completely.
        """
        if sum(x is not None for x in (entry_id, thread_id, scope)) != 1:
            raise SchemaValidationError("forget() takes exactly one of entry_id, thread_id or scope")
        if entry_id is not None:
            entry = self.repository.get(entry_id)
            if entry is None:
                return 0
            self.policy.check_write(principal, entry.scope)
            removed = self.repository.delete([entry_id])
        elif thread_id is not None:
            self.policy.check_write(principal, thread_scope(thread_id))
            removed = self.repository.delete_thread(thread_id) + self.repository.delete_scope(thread_scope(thread_id))
        else:
            self.policy.check_write(principal, scope)
            removed = self.repository.delete_scope(scope)
        self._obs.emit("memory.forget", {
            "entry_id": entry_id, "thread_id": thread_id, "scope": scope, "removed": removed, "by": principal,
        })
        return removed

    # -- inspection (operator/dashboard; JSON-safe) -----------------------
    def list_threads(self) -> List[dict]:
        return self.repository.list_threads()

    def get_entry(self, entry_id: str) -> dict:
        entry = self.repository.get(entry_id)
        if entry is None:
            raise NotFound(f"memory entry '{entry_id}' not found")
        return entry.to_dict()

    def history(self, entry_id: str) -> List[dict]:
        """Every known state of a memory, oldest first.

        Follows both kinds of history: in-place edits of the entry, and the
        chain of entries it superseded (e.g. the earlier "call me Sir").
        """
        entry = self.repository.get(entry_id)
        if entry is None:
            raise NotFound(f"memory entry '{entry_id}' not found")
        chain: List[MemoryEntry] = [entry]
        seen = {entry.id}
        while True:
            previous_id = chain[0].metadata.get("supersedes")
            previous = self.repository.get(previous_id) if previous_id and previous_id not in seen else None
            if previous is None:
                break
            seen.add(previous.id)
            chain.insert(0, previous)
        states: List[dict] = []
        for item in chain:
            for old in self.repository.versions(item.id):
                states.append({"entry_id": item.id, "current": False, **old})
            states.append({
                "entry_id": item.id, "version": item.version, "content": item.content,
                "metadata": item.metadata, "importance": item.importance, "updated_at": item.updated_at,
                "current": item.id == entry_id and item.superseded_by is None,
            })
        return states

    def hierarchy(self, thread_id: str) -> dict:
        """The thread's memory as a tree: summaries → what they were built from."""
        scope = thread_scope(thread_id)

        def node(entry: MemoryEntry) -> dict:
            data = {
                "id": entry.id, "kind": entry.kind, "level": entry.level, "role": entry.role,
                "content": entry.content, "tokens": entry.tokens, "created_at": entry.created_at,
                "archived": entry.archived,
            }
            if entry.kind == "summary":
                data["children"] = [node(child) for child in self.repository.children(entry.id)]
            return data

        active = self.repository.query(scopes=[scope], thread_id=thread_id)
        return {
            "thread_id": thread_id,
            "summaries": [node(e) for e in active if e.kind == "summary"],
            "recent": [node(e) for e in active if e.kind in ("message", "tool_result")],
            "pinned": [e.to_dict() for e in active if e.kind in PINNED_KINDS],
            "knowledge": [e.to_dict() for e in active if e.kind in ("fact", "entity", "relation", "note")],
        }

    def stats(self) -> Dict[str, Any]:
        return {
            **self.repository.stats(),
            "threads": len(self.repository.list_threads()),
            "vector_index": self.vectors.stats(),
            "keyword_backend": self.keywords.backend,
            "policy": self.policy.describe(),
        }

    def close(self) -> None:
        """Release caches. The shared :class:`Database` is owned by the caller and stays open."""
        self.vectors.invalidate()
