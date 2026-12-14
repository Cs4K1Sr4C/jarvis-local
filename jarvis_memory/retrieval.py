"""Hybrid retrieval: decide which memories enter the active context."""

import asyncio
import re
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set, Tuple

import numpy as np

from jarvis_core.tracing import Observability
from jarvis_memory.keyword_index import KeywordIndex
from jarvis_memory.models import MemoryEntry, MemoryHit
from jarvis_memory.repository import MemoryRepository
from jarvis_memory.text import content_terms
from jarvis_memory.vector_index import VectorIndexManager


_NUMBER = re.compile(r"\d+(?:[.,:]\d+)*")


@dataclass
class RetrievalQuery:
    text: str
    scopes: Sequence[str]  # concrete scopes, already filtered through the access policy
    kinds: Optional[Sequence[str]] = None
    topic: Optional[str] = None
    thread_id: Optional[str] = None
    agent_id: Optional[str] = None
    since: Optional[float] = None
    until: Optional[float] = None
    top_k: int = 4
    min_score: float = 0.18
    token_budget: Optional[int] = None
    exclude_ids: Set[str] = field(default_factory=set)
    expand: bool = False
    include_archived: bool = True


class MemoryRetrievalManager:
    """Ranks candidates from the vector and keyword indexes into a small result set.

    Scoring is deliberately two-stage. *Relevance* (vector cosine blended with
    keyword coverage) decides whether an entry is admitted at all, via
    ``min_score``. Recency and importance then only *reorder* admitted entries.
    If they were added to relevance instead, a fresh or "important" but
    unrelated memory could clear the bar and pollute the context.
    """

    #: Selected results more similar than this to an already selected one are dropped.
    DUPLICATE_COSINE = 0.92
    #: Folded-away entries rank slightly below live ones of equal relevance.
    ARCHIVED_PENALTY = 0.9

    def __init__(
        self,
        repository: MemoryRepository,
        vectors: VectorIndexManager,
        keywords: KeywordIndex,
        obs: Observability,
        *,
        recency_half_life_days: float = 14.0,
        vector_weight: float = 0.6,
    ):
        self._repo = repository
        self._vectors = vectors
        self._keywords = keywords
        self._obs = obs
        self._half_life_s = max(recency_half_life_days, 1e-6) * 86400.0
        self._vector_weight = min(1.0, max(0.0, vector_weight))

    async def search(self, query: RetrievalQuery) -> List[MemoryHit]:
        with self._obs.span("memory.retrieve", "memory", scopes=list(query.scopes), top_k=query.top_k) as scope:
            started = time.perf_counter()
            hits = await self._search(query)
            scope.set(hits=len(hits))
            self._obs.emit("memory.retrieve", {
                "query": query.text, "scopes": list(query.scopes), "hits": [h.entry.id for h in hits],
                "scores": [round(h.score, 4) for h in hits],
                "duration_ms": round((time.perf_counter() - started) * 1000.0, 3),
            })
            return hits

    async def _search(self, query: RetrievalQuery) -> List[MemoryHit]:
        scopes = list(query.scopes)
        if not scopes or not query.text.strip():
            return []
        pool = max(query.top_k * 6, 30)
        if self._vectors.embedder.is_remote:
            query_vector, vector_hits = await asyncio.to_thread(
                self._vectors.search_text, query.text, scopes, pool
            )
        else:
            query_vector, vector_hits = self._vectors.search_text(query.text, scopes, pool)
        keyword_hits = self._keywords.search(query.text, scopes, pool)

        cosine = dict(vector_hits)
        keyword = dict(keyword_hits)
        best_keyword = max(keyword.values(), default=0.0)
        entries = self._repo.get_many(set(cosine) | set(keyword))
        query_terms = set(content_terms(query.text))
        now = time.time()

        scored: List[MemoryHit] = []
        for entry_id, entry in entries.items():
            if entry_id in query.exclude_ids or not self._admissible(entry, query, now):
                continue
            vec = max(0.0, cosine.get(entry_id, 0.0))
            kw = 0.0
            if entry_id in keyword and query_terms and best_keyword > 0:
                # Coverage (share of query terms present) makes the keyword score
                # comparable across backends, whose raw BM25 scales differ; the
                # backend score only shades it.
                coverage = len(query_terms & set(content_terms(entry.content))) / len(query_terms)
                kw = coverage * (0.5 + 0.5 * keyword[entry_id] / best_keyword)
            relevance = self._vector_weight * vec + (1.0 - self._vector_weight) * kw
            if relevance < query.min_score:
                continue
            recency = 0.5 ** (max(0.0, now - entry.updated_at) / self._half_life_s)
            score = relevance * (0.75 + 0.15 * recency + 0.10 * entry.importance)
            if entry.archived:
                score *= self.ARCHIVED_PENALTY
            scored.append(MemoryHit(entry, score, {
                "vector": vec, "keyword": kw, "relevance": relevance,
                "recency": recency, "importance": entry.importance,
            }))
        scored.sort(key=lambda h: (-h.score, -h.entry.created_at))
        return self._select(scored, query)

    @staticmethod
    def _admissible(entry: MemoryEntry, query: RetrievalQuery, now: float) -> bool:
        return (
            entry.is_searchable(now)
            and (query.include_archived or not entry.archived)
            and (not query.kinds or entry.kind in query.kinds)
            and (query.topic is None or entry.topic == query.topic)
            and (query.thread_id is None or entry.thread_id == query.thread_id)
            and (query.agent_id is None or entry.agent_id == query.agent_id)
            and (query.since is None or entry.created_at >= query.since)
            and (query.until is None or entry.created_at <= query.until)
        )

    def _select(self, ranked: List[MemoryHit], query: RetrievalQuery) -> List[MemoryHit]:
        """Greedy pick: skip near-duplicates and items that do not fit the token budget."""
        chosen: List[MemoryHit] = []
        chosen_ids: Set[str] = set()
        chosen_vectors: List[Tuple[np.ndarray, frozenset]] = []
        remaining = query.token_budget
        for hit in ranked:
            if len(chosen) >= query.top_k:
                break
            if remaining is not None and hit.entry.tokens > remaining:
                continue  # a smaller, lower-ranked item may still fit
            if hit.entry.parent_id in chosen_ids or chosen_ids.intersection(hit.entry.source_ids):
                continue  # already represented by its summary / by its own source
            vector = self._vectors.vector(hit.entry.id, hit.entry.scope)
            numbers = frozenset(_NUMBER.findall(hit.entry.content))
            # Two statements that differ in a number ("code is 4411" / "code is
            # 9920") are different facts however similar the wording.
            if vector is not None and any(
                float(vector @ v) > self.DUPLICATE_COSINE and numbers == n for v, n in chosen_vectors
            ):
                continue
            if vector is not None:
                chosen_vectors.append((vector, numbers))
            if query.expand and hit.entry.kind == "summary":
                # Selective reconstruction: hand back what the summary was built from.
                hit.children = self._repo.children(hit.entry.id)
            chosen.append(hit)
            chosen_ids.add(hit.entry.id)
            if remaining is not None:
                remaining -= hit.entry.tokens
        return chosen
