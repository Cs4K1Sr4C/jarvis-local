"""Model routing: which local model serves this request, and what to try when it is not good enough.

Selection order for a request:

1. an explicit model id or alias;
2. the agent's own assignment (a slot chosen by workload: ``specialized``,
   ``fast``, ``secondary`` or ``primary``), then its ``fallback`` slot;
3. the workload assignment and its fallbacks;
4. every other usable model of the right category, scored by the active
   profile.

Models that cannot serve the request are removed, with the reason kept:
wrong category, missing capability, context too short, quarantined, or too
large for any device. Nothing outside the registry is ever a candidate.
"""

import json
import re
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from jarvis_ai.contracts import AGENT_SLOTS, PROFILES, UNSAFE_FORMATS, USABLE, WORKLOADS, ModelManifest, ModelUnavailable
from jarvis_core.errors import NotFound, SchemaValidationError

# Profile → weights over (quality, speed, readiness, economy).
_WEIGHTS = {
    "performance": (0.15, 0.50, 0.30, 0.05),
    "quality": (0.70, 0.05, 0.15, 0.10),
    "balanced": (0.40, 0.25, 0.25, 0.10),
    "memory_constrained": (0.25, 0.15, 0.15, 0.45),
    "offline_strict": (0.40, 0.25, 0.25, 0.10),
}

# Which workloads each canonical agent leans on, in order. Defaults only: every entry can be reassigned.
AGENT_WORKLOADS = {
    "zeus": ("fast", "reasoning"), "athena": ("reasoning",), "hermes": ("fast", "translation"), "apollo": ("evaluation",),
    "hephaestus": ("code",), "demeter": ("extraction", "embedding"), "ares": ("security",), "hera": ("general",),
    "poseidon": ("fast",), "artemis": ("summarization", "general"),
}
_PURPOSE = {"plan": "reasoning", "replan": "reasoning", "verify": "evaluation", "reflect": "evaluation", "wrap_up": "fast",
            "summarize": "summarization", "synthesis": "fast"}
_CODE = re.compile(r"```|\b(def |class |function |import |traceback|stack trace|compile|refactor|unit test|bug|regex|sql)\b", re.I)
_TRANSLATE = re.compile(r"\b(translate|translation|übersetze|fordítsd|in (german|hungarian|english|french|spanish))\b", re.I)
_REASON = re.compile(r"\b(prove|derive|trade-?offs?|step by step|analy[sz]e|strategy|compare|root cause|plan)\b", re.I)


def parse_ref(model: str) -> dict:
    """``@agent/athena#fast``, ``@workload/code``, ``@default`` or a plain model name."""
    if model.startswith("@agent/"):
        agent, _, slot = model[7:].partition("#")
        return {"agent": agent, "slot": slot or None}
    if model.startswith("@workload/"):
        return {"workload": model[10:]}
    if model == "@default":
        return {}
    return {"model": model}


class TaskClassifier:
    """Cheap, deterministic workload classification from the request itself."""

    def classify(self, messages: List[dict], *, purpose: Optional[str] = None, agent: Optional[str] = None) -> str:
        if purpose in _PURPOSE:
            return _PURPOSE[purpose]
        last = next((str(m.get("content") or "") for m in reversed(messages) if m.get("role") == "user"), "")
        if _CODE.search(last):
            return "code"
        if _TRANSLATE.search(last):
            return "translation"
        if agent in AGENT_WORKLOADS:
            return AGENT_WORKLOADS[agent][0]
        if _REASON.search(last) or len(last) > 1500:
            return "reasoning"
        return "fast" if len(last) < 80 else "general"


@dataclass
class Candidate:
    manifest: ModelManifest
    score: float
    source: str  # explicit | agent:<slot> | workload | scored
    reasons: List[str] = field(default_factory=list)
    parameters: Dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {"model": self.manifest.id, "score": round(self.score, 4), "source": self.source, "reasons": self.reasons,
                "backend": self.manifest.backend, "status": self.manifest.status}


@dataclass
class Route:
    workload: str
    category: str
    profile: str
    candidates: List[Candidate]
    rejected: Dict[str, str]
    agent: Optional[str] = None

    def to_dict(self) -> dict:
        return {"workload": self.workload, "category": self.category, "profile": self.profile, "agent": self.agent,
                "candidates": [c.to_dict() for c in self.candidates], "rejected": self.rejected}


class Assignments:
    """Versioned model assignments: per workload, and per agent slot."""

    KEY = "assignments"

    def __init__(self, settings, registry):
        self._settings, self._registry = settings, registry

    def get(self) -> dict:
        data = self._settings.get(self.KEY) or {}
        return {"workloads": dict(data.get("workloads") or {}), "agents": dict(data.get("agents") or {})}

    def _check(self, model_id: Optional[str], category: Optional[str] = None) -> None:
        if model_id is None:
            return
        manifest = self._registry.get(model_id)  # NotFound for an unknown model
        if category and manifest.category != category and not (category == "llm" and manifest.category == "multimodal"):
            raise SchemaValidationError(f"{manifest.id} is a {manifest.category} model, not {category}")

    def set_workload(self, workload: str, entry: Optional[dict], *, by: str, note: str = "") -> int:
        if workload not in WORKLOADS:
            raise SchemaValidationError(f"unknown workload '{workload}' (known: {', '.join(sorted(WORKLOADS))})")
        data = self.get()
        if entry is None:
            data["workloads"].pop(workload, None)
        else:
            unknown = sorted(set(entry) - {"model", "fallback", "parameters"})
            if unknown:
                raise SchemaValidationError(f"workload assignment: unknown field(s) {unknown}")
            self._check(entry.get("model"), WORKLOADS[workload])
            for fallback in entry.get("fallback") or []:
                self._check(fallback, WORKLOADS[workload])
            data["workloads"][workload] = entry
        return self._settings.set(self.KEY, data, by=by, note=note or f"workload {workload}")

    def set_agent(self, agent: str, entry: Optional[dict], *, by: str, note: str = "") -> int:
        data = self.get()
        if entry is None:
            data["agents"].pop(agent, None)
        else:
            allowed = set(AGENT_SLOTS) | {"parameters", "context", "max_tokens", "timeout_s", "concurrency", "system", "specialized_for"}
            unknown = sorted(set(entry) - allowed)
            if unknown:
                raise SchemaValidationError(f"agent assignment: unknown field(s) {unknown}")
            for slot in AGENT_SLOTS:
                self._check(entry.get(slot), "embedding" if slot == "embedding" else "llm")
            data["agents"][agent] = entry
        return self._settings.set(self.KEY, data, by=by, note=note or f"agent {agent}")

    def apply(self, plan: dict, *, by: str, note: str = "") -> int:
        """Merge a whole plan ({"workloads": …, "agents": …}) as one validated, reversible version."""
        data = self.get()
        for workload, entry in (plan.get("workloads") or {}).items():
            if workload not in WORKLOADS:
                raise SchemaValidationError(f"unknown workload '{workload}'")
            for model_id in [entry.get("model")] + list(entry.get("fallback") or []):
                self._check(model_id, WORKLOADS[workload])
            data["workloads"][workload] = entry
        for agent, entry in (plan.get("agents") or {}).items():
            for slot in AGENT_SLOTS:
                self._check(entry.get(slot), "embedding" if slot == "embedding" else "llm")
            data["agents"][agent] = entry
        return self._settings.set(self.KEY, data, by=by, note=note or "plan applied")

    def history(self) -> List[dict]:
        return [{k: v for k, v in h.items() if k != "value"} for h in self._settings.history(self.KEY)]

    def rollback(self, version: int, *, by: str) -> int:
        return self._settings.rollback(self.KEY, version, by=by)


_RETRY_FAILED_S = 30.0  # a model whose load or run failed is not offered again for this long


class ModelRouter:
    def __init__(self, registry, assignments: Assignments, settings, config, *, resources=None, policy=None,
                 default_model: Optional[str] = None, outcomes: Optional[Callable[[str, str], Optional[float]]] = None):
        self.registry, self.assignments, self._settings, self.config = registry, assignments, settings, config
        self.resources, self.policy, self.default_model = resources, policy, default_model
        self.classifier = TaskClassifier()
        self._outcomes = outcomes or (lambda workload, model: None)

    @property
    def profile(self) -> str:
        if self.policy is not None and self.policy.offline_strict:
            return "offline_strict"
        profile = self._settings.get("profile", self.config.profile)
        return profile if profile in PROFILES else "balanced"

    # -- scoring ---------------------------------------------------------
    def _quality(self, manifest: ModelManifest, workload: str) -> float:
        measured = (manifest.benchmarks.get("quality") or {}).get(workload)
        history = self._outcomes(workload, manifest.id)
        base = measured if measured is not None else manifest.quality
        return 0.7 * base + 0.3 * history if history is not None else base

    @staticmethod
    def _speed(manifest: ModelManifest) -> float:
        tps = (manifest.benchmarks.get("generation") or {}).get("tokens_per_s")
        if tps:
            return min(1.0, tps / 120.0)
        size_gb = ((manifest.memory.get("measuredMB") or manifest.memory.get("weightsMB") or 0) or (manifest.files.get("sizeBytes") or 0) / 2**20) / 1024
        return 0.5 / (1.0 + size_gb / 6.0) if size_gb else 0.25  # a prior, kept below what a measurement can earn: smaller models answer sooner

    def _readiness(self, manifest: ModelManifest) -> tuple:
        if manifest.status in ("loaded", "executing", "idle"):
            return 1.0, "already loaded"
        if self.resources is None:
            return 0.6, ""
        plan = self.resources.plan(manifest)
        if not plan["managed"]:
            return 0.6, ""
        if plan["fits"]:
            return 0.7, "fits in free memory"
        if plan.get("theoretical"):
            return 0.3, "needs another model unloaded first"
        return -1.0, plan["reason"]

    @staticmethod
    def _economy(manifest: ModelManifest) -> float:
        mb = manifest.memory.get("measuredMB") or manifest.memory.get("weightsMB") or (manifest.files.get("sizeBytes") or 0) / 2**20
        return 1.0 / (1.0 + mb / 4096.0) if mb else 0.5

    def _unfit(self, manifest: ModelManifest, category: str, requires: tuple, context_tokens: int, language: Optional[str]) -> Optional[str]:
        if manifest.category != category and not (category == "llm" and manifest.category == "multimodal"):
            return f"is a {manifest.category} model"
        if manifest.status not in USABLE and manifest.status not in ("idle", "executing", "loaded"):
            return f"is {manifest.status}"
        missing = [r for r in requires if r not in manifest.capabilities]
        if missing:
            return f"lacks {', '.join(missing)}"
        limit = manifest.configuration.get("maxContextLength")
        if limit and context_tokens and context_tokens > limit:
            return f"context of {limit} tokens is too short for {context_tokens}"
        if language and manifest.languages and not any(l.lower().startswith(language.lower()[:2]) for l in manifest.languages):
            return f"does not cover language '{language}'"
        if self._settings.get("require_permissive_license") and manifest.license.get("restricted"):
            return "license is marked restricted"
        return None

    # -- routing ---------------------------------------------------------
    def route(self, model: str = "@default", *, messages: Optional[List[dict]] = None, purpose: Optional[str] = None,
              agent: Optional[str] = None, workload: Optional[str] = None, category: Optional[str] = None,
              requires: tuple = (), context_tokens: int = 0, language: Optional[str] = None, exclude: tuple = ()) -> Route:
        ref = parse_ref(self.registry.resolve(model))
        if ref.get("model") and ref["model"] == self.default_model and (self.assignments.get()["workloads"].get("general") or agent):
            ref = {}  # the configured default name means "whatever is assigned", once something is
        agent = ref.get("agent") or agent
        workload = ref.get("workload") or workload or (
            self.classifier.classify(messages or [], purpose=purpose, agent=agent) if not category else None)
        if workload and workload not in WORKLOADS:
            raise SchemaValidationError(f"unknown workload '{workload}'")
        category = category or WORKLOADS.get(workload or "general", "llm")
        workload = workload or category
        if ref.get("model") and not self.registry.has(ref["model"]) and self.policy is not None and self.policy.offline_strict:
            # A name nobody registered could be anything, anywhere. Offline-strict does not guess, and does not substitute.
            return Route(workload, category, self.profile, [], {ref["model"]: "is not a registered local model"}, agent)
        assigned = self.assignments.get()
        ordered: List[tuple] = []  # (model id, source, parameters)

        if ref.get("model"):
            ordered.append((ref["model"], "explicit", {}))
        entry = assigned["agents"].get(agent or "", {})
        if entry and category in ("llm", "embedding"):
            params = dict(entry.get("parameters") or {})
            for key, name in (("max_tokens", "max_tokens"), ("context", "context"), ("timeout_s", "timeout_s")):
                if entry.get(key) is not None:
                    params[name] = entry[key]
            if category == "embedding":
                slots = ["embedding"]
            else:
                slots = [ref["slot"]] if ref.get("slot") else []
                if workload in (entry.get("specialized_for") or [AGENT_WORKLOADS.get(agent or "", ("",))[0]]) and entry.get("specialized"):
                    slots.append("specialized")
                if workload == "fast":
                    slots.append("fast")
                if workload in ("reasoning", "evaluation") and entry.get("secondary"):
                    slots.append("secondary")
                slots += ["primary", "fallback"]
            for slot in dict.fromkeys(s for s in slots if s):
                if entry.get(slot):
                    ordered.append((entry[slot], f"agent:{slot}", params))
        work = assigned["workloads"].get(workload) or (assigned["workloads"].get("general") if category == "llm" else None) or {}
        for model_id in [work.get("model")] + list(work.get("fallback") or []):
            if model_id:
                ordered.append((model_id, "workload", dict(work.get("parameters") or {})))
        if category == "llm" and self.default_model and not ref.get("model"):
            ordered.append((self.default_model, "default", {}))

        rejected: Dict[str, str] = {}
        candidates: List[Candidate] = []
        seen = set(exclude)
        weights = _WEIGHTS[self.profile]

        def consider(model_id: str, source: str, parameters: dict, bonus: float) -> None:
            try:
                manifest = self.registry.get(model_id)
            except NotFound:
                if source == "explicit" and not (self.policy and self.policy.offline_strict):
                    manifest = None
                else:
                    rejected[model_id] = "is not in the registry"
                    return
            if manifest is None:  # an unregistered name, passed through to the default runtime (never in offline-strict)
                candidates.append(Candidate(ModelManifest(id=model_id.lower(), name=model_id, category=category, format="unregistered",
                                                          runtime={"backend": "default", "served_name": model_id},
                                                          lifecycle={"status": "available"}), 1.0, "unregistered", ["not in the registry"]))
                return
            if manifest.id in seen:
                return
            seen.add(manifest.id)
            if manifest.status == "failed" and time.time() - (manifest.lifecycle.get("since") or 0) >= _RETRY_FAILED_S:
                self.registry.transition(manifest.id, "available", reason="eligible again after an earlier failure")
                manifest = self.registry.get(manifest.id)
            problem = self._unfit(manifest, category, requires, context_tokens, language)
            if problem:
                rejected[manifest.id] = problem
                return
            ready, why = self._readiness(manifest)
            if ready < 0:
                rejected[manifest.id] = why
                return
            parts = (self._quality(manifest, workload), self._speed(manifest), ready, self._economy(manifest))
            score = sum(w * p for w, p in zip(weights, parts)) + bonus
            reasons = [source] + ([why] if why else []) + [f"quality {parts[0]:.2f}", f"speed {parts[1]:.2f}"]
            candidates.append(Candidate(manifest, score, source, reasons, parameters))

        for index, (model_id, source, parameters) in enumerate(ordered):
            consider(model_id, source, parameters, bonus=10.0 - index)  # configured choices keep their configured order
        unknown = bool(ref.get("model")) and not self.registry.has(ref["model"])  # asked for by a name nobody registered
        # A model that was asked for by name and is quarantined, deprecated or in an unsafe format is refused, not replaced:
        # the caller named it, and answering from a different model would hide the refusal.
        barred = False
        if ref.get("model") and not unknown:
            named = self.registry.get(ref["model"])
            barred = named.status in ("quarantined", "deprecated") or named.format in UNSAFE_FORMATS
        if not ref.get("model") or (not candidates and not unknown and not barred):
            for manifest in self.registry.list():
                if manifest.category == category or (category == "llm" and manifest.category == "multimodal" and "vision" not in requires):
                    consider(manifest.id, "scored", {}, bonus=0.0)
        candidates.sort(key=lambda c: -c.score)
        return Route(workload, category, self.profile, candidates, rejected, agent)

    def recommend(self, agents: List[str]) -> dict:
        """A starting set of assignments from what is installed: strongest for reasoning, fastest for fast, by name for code."""
        llms = [m for m in self.registry.list() if m.category in ("llm", "multimodal") and m.status in USABLE + ("idle", "executing", "loaded")]
        if not llms:
            return {"workloads": {}, "agents": {}}
        strongest = max(llms, key=lambda m: (self._quality(m, "reasoning"), -self._speed(m)))
        fastest = max(llms, key=lambda m: (self._speed(m), self._quality(m, "fast")))
        coder = next((m for m in llms if re.search(r"code|coder|deepseek|qwen.*coder|starcoder", m.id)), strongest)
        by_category = {}
        for manifest in self.registry.list():
            if manifest.status in USABLE and manifest.category not in by_category:
                by_category[manifest.category] = manifest.id
        workloads = {"general": {"model": strongest.id, "fallback": [fastest.id] if fastest.id != strongest.id else []},
                     "reasoning": {"model": strongest.id}, "fast": {"model": fastest.id}, "code": {"model": coder.id}}
        for workload, category in WORKLOADS.items():
            if category != "llm" and category in by_category:
                workloads[workload] = {"model": by_category[category]}
        pick = {"fast": fastest.id, "reasoning": strongest.id, "evaluation": strongest.id, "code": coder.id}
        out = {}
        for agent in agents:
            leaning = AGENT_WORKLOADS.get(agent, ("general",))
            entry = {"primary": pick.get(leaning[0], strongest.id), "fast": fastest.id,
                     "fallback": fastest.id if pick.get(leaning[0], strongest.id) != fastest.id else strongest.id}
            if len(leaning) > 1 and leaning[1] in pick and pick[leaning[1]] != entry["primary"]:
                entry["secondary"] = pick[leaning[1]]
            if "embedding" in leaning and "embedding" in by_category:
                entry["embedding"] = by_category["embedding"]
            out[agent] = entry
        return {"workloads": workloads, "agents": out}


# -- escalation ----------------------------------------------------------------

_MIGRATIONS = ["""
CREATE TABLE ai_outcomes (workload TEXT NOT NULL, model TEXT NOT NULL, ok INTEGER NOT NULL DEFAULT 0, failed INTEGER NOT NULL DEFAULT 0,
                          escalated_to INTEGER NOT NULL DEFAULT 0, updated REAL NOT NULL, PRIMARY KEY (workload, model));
"""]


class EscalationManager:
    """Decides whether an answer is good enough from *checks*, never from the model's own claim of confidence."""

    def __init__(self, db, obs):
        self._db, self._obs = db, obs
        db.migrate("ai_outcomes", _MIGRATIONS)

    def issues(self, text: str, *, finish_reason: Optional[str] = None, expect: Optional[dict] = None, tool_calls: Optional[list] = None,
               tools: Optional[list] = None) -> List[str]:
        """Problems with a result. ``expect``: ``{"json": True, "schema": {...}, "min_chars": n, "must_contain": [...], "validator": fn}``."""
        expect = expect or {}
        found = []
        if not text.strip() and not tool_calls:
            found.append("empty output")
        if finish_reason == "length":
            found.append("output was cut off at the token limit")
        if expect.get("min_chars") and len(text.strip()) < expect["min_chars"]:
            found.append(f"shorter than {expect['min_chars']} characters")
        for needle in expect.get("must_contain") or []:
            if needle.lower() not in text.lower():
                found.append(f"missing required content: {needle}")
        if expect.get("json") or expect.get("schema"):
            from jarvis_agents.llm import extract_json
            from jarvis_core.schema import validate

            try:
                value = extract_json(text)
                if expect.get("schema"):
                    validate(value, expect["schema"], path="output")
            except (ValueError, SchemaValidationError) as exc:
                found.append(f"structured output invalid: {exc}")
        known = {t["function"]["name"] for t in tools or []}
        for call in tool_calls or []:
            if known and call.get("name") not in known:
                found.append(f"called a tool that does not exist: {call.get('name')}")
        validator = expect.get("validator")
        if validator:
            verdict = validator(text)
            if verdict:
                found.append(str(verdict))
        return found

    def record(self, workload: str, model: str, ok: bool, *, escalated_to: bool = False) -> None:
        column = "ok" if ok else "failed"
        self._db.execute(
            f"INSERT INTO ai_outcomes (workload, model, {column}, escalated_to, updated) VALUES (?,?,1,?,?) "  # noqa: S608 (column is one of two literals)
            f"ON CONFLICT(workload, model) DO UPDATE SET {column} = {column} + 1, escalated_to = escalated_to + excluded.escalated_to, "
            "updated = excluded.updated", (workload, model, 1 if escalated_to else 0, time.time()))

    def success_rate(self, workload: str, model: str) -> Optional[float]:
        row = self._db.query_one("SELECT ok, failed FROM ai_outcomes WHERE workload = ? AND model = ?", (workload, model))
        if row is None or row["ok"] + row["failed"] < 3:
            return None  # too few observations to mean anything
        return row["ok"] / (row["ok"] + row["failed"])

    def outcomes(self) -> List[dict]:
        return [dict(r) for r in self._db.query("SELECT * FROM ai_outcomes ORDER BY updated DESC LIMIT 200")]

    @staticmethod
    def stronger(route: Route, current: ModelManifest, quality: Callable[[ModelManifest], float]) -> Optional[Candidate]:
        better = [c for c in route.candidates if c.manifest.id != current.id and quality(c.manifest) > quality(current)]
        return max(better, key=lambda c: quality(c.manifest)) if better else None

    @staticmethod
    def compact(messages: List[dict], failed_text: str, problems: List[str], keep: int = 4) -> List[dict]:
        """The context a stronger model needs: system prompt, the last few turns, and what went wrong — not the whole history."""
        system = [m for m in messages if m.get("role") == "system"][:1]
        rest = [m for m in messages if m.get("role") != "system"][-keep:]
        note = ("A previous attempt at this was rejected: " + "; ".join(problems) + ".\n"
                + (f"Its answer began: {failed_text[:400]}\n" if failed_text.strip() else "") + "Produce a correct, complete answer.")
        return system + rest + [{"role": "user", "content": note}]

    @staticmethod
    def dumps(value) -> str:
        return json.dumps(value, default=str)
