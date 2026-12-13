"""Agent Relevance Engine: which agents does this objective need, and why.

Every candidate is scored on nine dimensions and the weighted sum decides.
The scoring is deliberately transparent arithmetic over the manifests and the
registry's health statistics — no model call — so selection costs microseconds
and every choice can be explained. ``semanticRelevance`` is lexical (keyword
and capability-word overlap); it does not understand paraphrase.
"""

import re
from dataclasses import dataclass, field
from typing import Iterable, Optional

from jarvis_pantheon.manifests import MISSION_TYPE_HINTS, ROUTING_POLICIES, category

DEFAULT_WEIGHTS = {
    "capabilityMatch": 0.26, "semanticRelevance": 0.26, "contextAvailability": 0.06,
    "historicalReliability": 0.10, "availability": 0.08, "expectedContribution": 0.24,
    "estimatedCost": -0.05, "estimatedLatency": -0.05, "riskScore": -0.04,
}
_WORD = re.compile(r"[a-z][a-z\-]+")


def words(text: str) -> list:
    return _WORD.findall(text.lower())


@dataclass
class AgentScore:
    agent: str
    dimensions: dict
    final: float
    matched: list = field(default_factory=list)
    reason: str = ""

    def to_dict(self) -> dict:
        return {"agent": self.agent, "finalScore": round(self.final, 4), "matched": self.matched,
                "reason": self.reason, **{k: round(v, 3) for k, v in self.dimensions.items()}}


@dataclass
class Selection:
    objective: str
    mission_type: Optional[str]
    pattern: str  # direct | council
    mandatory: list
    optional: list
    excluded: dict
    gaps: list
    alternatives: dict
    scores: list
    explanation: list

    @property
    def agents(self) -> list:
        return self.mandatory + self.optional

    def to_dict(self) -> dict:
        return {"objective": self.objective, "missionType": self.mission_type, "pattern": self.pattern,
                "mandatory": self.mandatory, "optional": self.optional, "excluded": self.excluded,
                "gaps": self.gaps, "alternatives": self.alternatives, "explanation": self.explanation,
                "scores": [s.to_dict() for s in self.scores]}


class AgentRelevanceEngine:
    def __init__(self, registry, *, weights: Optional[dict] = None, policies: Optional[dict] = None,
                 threshold: float = 0.34, max_council: int = 4):
        self.registry = registry
        self.weights = dict(DEFAULT_WEIGHTS, **(weights or {}))
        self.policies = dict(ROUTING_POLICIES if policies is None else policies)
        self.threshold = threshold
        self.max_council = max_council

    def classify(self, objective: str) -> tuple:
        """(mission type, number of hints that matched) — ``(None, 0)`` when nothing matches."""
        text = objective.lower()
        best, hits = None, 0
        for name, hints in MISSION_TYPE_HINTS.items():
            n = sum(1 for h in hints if h in text)
            if n > hits:
                best, hits = name, n
        return best, hits

    def mission_type(self, objective: str) -> Optional[str]:
        return self.classify(objective)[0]

    def score(self, objective: str, *, required: Iterable[str] = (), mission_type: Optional[str] = None) -> list:
        """Score every registered agent against the objective (best first)."""
        text = objective.lower()
        tokens = set(words(objective))
        required = set(required)
        required_categories = {category(c) if "." in c else c for c in required}
        policy = set(self.policies.get(mission_type or "", ()))
        scores = []
        for m in self.registry.manifests():
            health = self.registry.health(m.id)
            matched = sorted({k for k in m.keywords if (k in tokens if " " not in k else k in text)})
            cap_words = {w for c in m.capabilities for w in c.replace(".", "_").split("_")} | set(words(m.domain))
            matched_caps = sorted(tokens & cap_words - {"and", "the"})
            own_categories = {category(c) for c in m.capabilities}
            if required:
                cap = len((required & set(m.capabilities)) | (required_categories & own_categories)) / len(required)
            else:
                cap = min(1.0, len(matched_caps) / 2.0)
            semantic = min(1.0, len(matched) / 3.0)
            tools_ok = 1.0 if self.registry.tools_for(m.id) or not m.tools else 0.5
            availability = 0.0 if not self.registry.available(m.id) else (
                (0.5 if health.status == "degraded" else 1.0) * (1.0 - 0.5 * health.active / m.max_concurrency))
            contribution = min(1.0, 0.5 * max(cap, semantic) + (0.5 if m.id in policy else 0.0)
                               + 0.15 * (cap > 0 and semantic > 0))
            dims = {
                "capabilityMatch": cap, "semanticRelevance": semantic, "contextAvailability": tools_ok,
                "historicalReliability": health.reliability, "availability": availability,
                "expectedContribution": contribution,
                "estimatedCost": m.execution.get("costWeight", 0.3),
                "estimatedLatency": m.execution.get("latencyWeight", 0.3),
                "riskScore": m.execution.get("riskWeight", 0.2),
            }
            final = sum(self.weights[k] * v for k, v in dims.items())
            why = []
            if matched:
                why.append("mentions " + ", ".join(matched[:4]))
            if matched_caps:
                why.append("capability words " + ", ".join(matched_caps[:3]))
            if m.id in policy:
                why.append(f"{mission_type} routing policy")
            scores.append(AgentScore(m.id, dims, final, matched + matched_caps, "; ".join(why) or "no direct signal"))
        return sorted(scores, key=lambda s: -s.final)

    def select(self, objective: str, *, required: Iterable[str] = (), exclude: Iterable[str] = (),
               include: Iterable[str] = (), mission_type: Optional[str] = None, max_agents: Optional[int] = None) -> Selection:
        """Choose mandatory and optional agents, name the gaps and explain every decision."""
        mission_type = mission_type or self.mission_type(objective)
        scores = self.score(objective, required=required, mission_type=mission_type)
        by_id = {s.agent: s for s in scores}
        limit = max_agents or self.max_council
        excluded, alternatives, explanation = {}, {}, []
        for agent in exclude:
            excluded[agent] = "excluded by the caller"
        for s in scores:
            if not self.registry.available(s.agent):
                excluded.setdefault(s.agent, f"unavailable ({self.registry.health(s.agent).status}"
                                             f"{', quarantined' if self.registry.health(s.agent).quarantined else ''})")

        mandatory = []
        wanted = list(dict.fromkeys(list(include) + list(self.policies.get(mission_type or "", ()))))
        for agent in wanted:
            if agent not in by_id:
                continue
            if agent in excluded:
                # A mandatory agent that cannot serve is replaced by the best available peer in its field.
                own = {category(c) for c in self.registry.get(agent).capabilities}
                peer = next((s.agent for s in scores if s.agent not in excluded and s.agent not in mandatory
                             and own & {category(c) for c in self.registry.get(s.agent).capabilities}), None)
                alternatives[agent] = peer
                explanation.append(f"{agent.upper()} is {excluded[agent]}; "
                                   + (f"{peer.upper()} stands in" if peer else "no agent can stand in"))
                if peer:
                    mandatory.append(peer)
                continue
            mandatory.append(agent)
            explanation.append(f"{agent.upper()} is mandatory ({by_id[agent].reason})")
        mandatory = mandatory[:limit]

        optional = []
        for s in scores:
            if s.agent in mandatory or s.agent in excluded or len(mandatory) + len(optional) >= limit:
                continue
            signal = max(s.dimensions["capabilityMatch"], s.dimensions["semanticRelevance"])
            if s.final >= self.threshold and signal > 0:
                optional.append(s.agent)
                explanation.append(f"{s.agent.upper()} joins with score {s.final:.2f} ({s.reason})")
        if not mandatory and optional:
            mandatory.append(optional.pop(0))

        chosen = mandatory + optional
        covered = {c for a in chosen for c in self.registry.get(a).capabilities}
        covered_categories = {category(c) for c in covered}
        gaps = sorted(c for c in required if c not in covered and c not in covered_categories)
        if gaps:
            explanation.append("no selected agent covers: " + ", ".join(gaps))
        signals = [s for s in scores if s.agent not in excluded and s.dimensions["semanticRelevance"] > 0]
        hits = sum(len(s.matched) for s in signals)
        # A council is convened when the objective clearly belongs to a known kind of mission (two or
        # more of its hints), when several agents each have a claim on it, or when the caller asked.
        typed = self.classify(objective)[1] >= 2
        several = len(signals) >= 2 and hits >= 3
        pattern = "council" if len(chosen) >= 2 and (typed or several) or list(include) or list(required) else "direct"
        if not chosen:
            pattern = "direct"
            explanation.append("no agent has a specific claim on this objective; the assistant answers directly")
        return Selection(objective, mission_type, pattern, mandatory, optional, excluded, gaps, alternatives, scores, explanation)
