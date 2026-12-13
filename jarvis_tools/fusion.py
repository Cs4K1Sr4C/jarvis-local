"""Result fusion: turn several tool/agent results into one validated answer.

The engine works on *items* — atomic pieces of a result (a record, a line, a
value) that each remember where they came from. Every operation preserves
that provenance, so anything in a fused result can be traced back to the
invocation, task and agent that produced it.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional

from jarvis_tools.contracts import ToolResult

_WORD = re.compile(r"[a-z0-9]+(?:[.'-][a-z0-9]+)*")
_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_STOP = frozenset(
    "a an the and or but of to in on at for with by from is are was were be been it this that as "
    "i you he she we they them his her its our your my not no do does did has have had will would can could".split()
)


def tokens(text: str) -> list:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


def similarity(a: str, b: str) -> float:
    """Jaccard similarity over content words (cheap, order-insensitive)."""
    ta, tb = set(tokens(a)), set(tokens(b))
    if not ta or not tb:
        return 1.0 if a.strip().lower() == b.strip().lower() else 0.0
    return len(ta & tb) / len(ta | tb)


@dataclass
class FusedItem:
    value: Any
    text: str
    sources: list = field(default_factory=list)  # provenance dicts
    score: float = 0.0
    support: int = 1  # number of distinct sources asserting this item

    def to_dict(self) -> dict:
        return {"value": self.value, "text": self.text, "sources": self.sources,
                "score": round(self.score, 4), "support": self.support}


@dataclass
class FusedResult:
    items: list
    conflicts: list
    failed: list
    provenance: list
    summary: str = ""

    def to_dict(self) -> dict:
        return {
            "items": [i.to_dict() for i in self.items], "conflicts": self.conflicts,
            "failed": self.failed, "provenance": self.provenance, "summary": self.summary,
        }


def _as_text(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str, ensure_ascii=False)


def _same_value(a: Any, b: Any, tolerance: float) -> bool:
    numeric = (int, float)
    if isinstance(a, numeric) and isinstance(b, numeric) and not isinstance(a, bool) and not isinstance(b, bool):
        scale = max(abs(a), abs(b), 1e-9)
        return abs(a - b) / scale <= tolerance
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    return a == b


class ResultFusionEngine:
    def __init__(self, *, duplicate_threshold: float = 0.82, numeric_tolerance: float = 0.02):
        self.duplicate_threshold = duplicate_threshold
        self.numeric_tolerance = numeric_tolerance

    # -- normalisation ----------------------------------------------------
    def normalize(self, results: Iterable[ToolResult]) -> list:
        """Flatten successful results into provenance-carrying items.

        Lists become one item per element; ``{"items"|"results"|"data": [...]}``
        envelopes are unwrapped; everything else is a single item.
        """
        items = []
        for result in results:
            if not result.ok:
                continue
            source = dict(result.provenance, call_id=result.call_id, tool=result.name)
            output = result.output
            if isinstance(output, dict):
                for key in ("items", "results", "data"):
                    if isinstance(output.get(key), list):
                        output = output[key]
                        break
            elements = output if isinstance(output, list) else [output]
            for element in elements:
                if element in (None, "", [], {}):
                    continue
                items.append(FusedItem(element, _as_text(element), [source]))
        return items

    def aggregate(self, results: Iterable[ToolResult]) -> dict:
        results = list(results)
        by_tool: dict = {}
        for r in results:
            by_tool.setdefault(r.name, []).append(r.to_dict())
        return {
            "total": len(results),
            "ok": sum(1 for r in results if r.ok),
            "failed": [{"call_id": r.call_id, "tool": r.name, "status": r.status, "error": r.error} for r in results if not r.ok],
            "by_tool": by_tool,
        }

    # -- item operations --------------------------------------------------
    def dedupe(self, items: Iterable[FusedItem]) -> list:
        """Merge near-identical items; the merged item lists every source that agreed."""
        kept: list = []
        for item in items:
            for existing in kept:
                if similarity(existing.text, item.text) >= self.duplicate_threshold:
                    known = {s.get("call_id") for s in existing.sources}
                    existing.sources.extend(s for s in item.sources if s.get("call_id") not in known)
                    existing.support = len({s.get("call_id") for s in existing.sources})
                    break
            else:
                kept.append(FusedItem(item.value, item.text, list(item.sources), item.score, item.support))
        return kept

    def rank(self, items: Iterable[FusedItem], query: Optional[str] = None) -> list:
        """Order by relevance to ``query`` and by how many sources corroborate the item."""
        items = list(items)
        q = set(tokens(query)) if query else set()
        for item in items:
            overlap = len(q & set(tokens(item.text))) / len(q) if q else 0.0
            item.score = overlap + 0.15 * (item.support - 1)
        return sorted(items, key=lambda i: -i.score)

    def filter(self, items: Iterable[FusedItem], predicate: Callable[[FusedItem], bool]) -> list:
        return [i for i in items if predicate(i)]

    def detect_conflicts(self, items: Iterable[FusedItem], key_fields: Iterable[str]) -> list:
        """Find records that agree on ``key_fields`` but disagree on another field."""
        key_fields = tuple(key_fields)
        groups: dict = {}
        for item in items:
            if isinstance(item.value, dict) and all(k in item.value for k in key_fields):
                key = tuple(str(item.value[k]).strip().lower() for k in key_fields)
                groups.setdefault(key, []).append(item)
        conflicts = []
        for key, members in groups.items():
            fields = set().union(*(m.value.keys() for m in members)) - set(key_fields)
            for name in sorted(fields):
                variants: list = []
                for member in members:
                    if name not in member.value:
                        continue
                    for variant in variants:
                        if _same_value(variant["value"], member.value[name], self.numeric_tolerance):
                            variant["sources"].extend(member.sources)
                            break
                    else:
                        variants.append({"value": member.value[name], "sources": list(member.sources)})
                if len(variants) > 1:
                    conflicts.append({"key": dict(zip(key_fields, key)), "field": name, "variants": variants})
        return conflicts

    # -- pipeline ---------------------------------------------------------
    def fuse(
        self,
        results: Iterable[ToolResult],
        *,
        query: Optional[str] = None,
        key_fields: Iterable[str] = (),
        top_k: Optional[int] = None,
        max_summary_chars: int = 1200,
    ) -> FusedResult:
        results = list(results)
        items = self.dedupe(self.normalize(results))
        conflicts = self.detect_conflicts(items, key_fields) if key_fields else []
        items = self.rank(items, query)
        if top_k:
            items = items[:top_k]
        lines = [f"- {i.text}" + (f" (confirmed by {i.support} sources)" if i.support > 1 else "") for i in items]
        for c in conflicts:
            values = " vs ".join(repr(v["value"]) for v in c["variants"])
            lines.append(f"! conflicting '{c['field']}' for {c['key']}: {values}")
        summary = self.distill("\n".join(lines), max_chars=max_summary_chars, query=query)
        return FusedResult(
            items=items,
            conflicts=conflicts,
            failed=self.aggregate(results)["failed"],
            provenance=[dict(r.provenance, call_id=r.call_id, tool=r.name, status=r.status) for r in results],
            summary=summary,
        )

    def distill(self, text: str, *, max_chars: int = 800, query: Optional[str] = None) -> str:
        """Extractive compression: keep the most informative sentences, in original order.

        Sentences are scored by overlap with ``query``, by carrying numbers or
        flagged conflicts, and by position. Nothing is paraphrased, so the
        distilled text cannot state something the source did not.
        """
        text = text.strip()
        if len(text) <= max_chars:
            return text
        sentences = [s.strip() for s in _SENTENCE.split(text) if s.strip()]
        q = set(tokens(query)) if query else set()
        scored = []
        for index, sentence in enumerate(sentences):
            words = set(tokens(sentence))
            score = (len(q & words) / len(q) if q else 0.0) * 2.0
            score += 0.5 if re.search(r"\d", sentence) else 0.0
            score += 1.0 if sentence.startswith("!") or re.search(r"(?i)\b(error|failed|must|cannot|warning)\b", sentence) else 0.0
            score += 0.4 / (1 + index)  # earlier lines usually frame the rest
            scored.append((score, index, sentence))
        chosen, used = [], 0
        for score, index, sentence in sorted(scored, key=lambda s: (-s[0], s[1])):
            cost = len(sentence) + 1
            if used + cost > max_chars:
                continue
            chosen.append((index, sentence))
            used += cost
        if not chosen:
            return text[:max_chars]
        dropped = len(sentences) - len(chosen)
        body = "\n".join(s for _, s in sorted(chosen))
        return body + (f"\n[{dropped} less relevant line(s) omitted]" if dropped else "")
