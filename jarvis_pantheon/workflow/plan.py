"""Plan Graph: an objective as a dependency-aware graph of work.

A node is one unit of work for one agent. Edges are prerequisites. The graph
knows which nodes can run now, which can run together, which chain is the
critical path, and how to change shape safely while it is being executed.
"""

import json
import re
from typing import Optional

from jarvis_core.errors import JarvisError, SchemaValidationError
from jarvis_core.schema import validate

MODES = ("parallel", "sequential", "divergent", "redundant")
NODE_SCHEMA = {
    "type": "object", "required": ["id", "goal"], "additionalProperties": False,
    "properties": {
        "id": {"type": "string", "pattern": "^[a-z][a-z0-9_]{0,31}$"},
        "title": {"type": "string", "default": ""},
        "goal": {"type": "string", "minLength": 4},
        "agent": {"type": ["string", "null"], "default": None},
        "capability": {"type": ["string", "null"], "default": None},
        "depends_on": {"type": "array", "items": {"type": "string"}, "default": []},
        "mode": {"enum": list(MODES), "default": "parallel"},
        "replicas": {"type": "integer", "minimum": 1, "maximum": 4, "default": 1},
        "merge": {"enum": ["exact", "smart", "reviewer", "escalation", None], "default": None},
        "when": {"type": ["object", "null"], "default": None},
        "side_effects": {"enum": ["none", "read", "write", "external"], "default": "read"},
        "risk": {"enum": ["low", "medium", "high", "critical"], "default": "low"},
        "optional": {"type": "boolean", "default": False},
    },
}
# Who goes first when the plan is derived from the council rather than written by ATHENA.
_PHASES = (("artemis", "demeter"), ("athena", "hera", "poseidon", "ares", "hermes"), ("hephaestus",), ("apollo",))
_INSTRUCTION = {
    "artemis": "Find what is relevant to the objective. Separate source evidence from your interpretation.",
    "demeter": "Gather and organise the data and stored context the objective needs. Keep provenance.",
    "athena": "Analyse the objective and the findings so far and recommend a strategy with its trade-offs.",
    "hera": "Assess how this affects the people and relationships involved. Mark inferences as inferences.",
    "poseidon": "Assess capacity, load and resilience implications and what should scale or be balanced.",
    "ares": "Assess the threats and risks in this objective and name the safeguards it needs.",
    "hermes": "Work out who needs to be told what, in which form, and draft the communication.",
    "hephaestus": "Design and build what the objective needs. State how it is tested and how it is rolled back.",
    "apollo": "Evaluate the work so far against the objective. Label verified facts, inferences, predictions and assumptions.",
    "zeus": "Decide how the objective should be handled and state the decision and its rationale.",
}


class PlanGraph:
    def __init__(self, nodes: list, *, version: int = 1, author: str = "athena", source: str = "derived"):
        self.version, self.author, self.source = version, author, source
        self.nodes: dict = {}
        for node in nodes:
            clean = validate(dict(node), NODE_SCHEMA, path="plan.node", coerce=True)
            if clean["id"] in self.nodes:
                raise SchemaValidationError(f"plan: duplicate node id '{clean['id']}'")
            if clean["mode"] in ("divergent", "redundant") and clean["replicas"] < 2:
                clean["replicas"] = 2
            self.nodes[clean["id"]] = clean
        self.validate()

    # -- structure --------------------------------------------------------
    def validate(self, *, agents: Optional[list] = None, max_nodes: Optional[int] = None) -> None:
        if not self.nodes:
            raise SchemaValidationError("plan: a plan needs at least one node")
        if max_nodes and len(self.nodes) > max_nodes:
            raise SchemaValidationError(f"plan: {len(self.nodes)} nodes exceed the limit of {max_nodes}")
        for node in self.nodes.values():
            unknown = [d for d in node["depends_on"] if d not in self.nodes]
            if unknown:
                raise SchemaValidationError(f"plan: node '{node['id']}' depends on unknown node(s) {unknown}")
            if agents is not None and node["agent"] and node["agent"] not in agents:
                raise SchemaValidationError(f"plan: node '{node['id']}' names unknown agent '{node['agent']}'")
            if not node["agent"] and not node["capability"]:
                raise SchemaValidationError(f"plan: node '{node['id']}' needs an agent or a capability")
        self.levels()  # raises on a cycle

    def levels(self) -> list:
        """Topological layers: every node in a layer can run in parallel with the others in it."""
        remaining = {k: set(v["depends_on"]) for k, v in self.nodes.items()}
        out = []
        while remaining:
            layer = sorted(k for k, deps in remaining.items() if not deps)
            if not layer:
                raise SchemaValidationError(f"plan: dependency cycle among {sorted(remaining)}")
            out.append(layer)
            for k in layer:
                del remaining[k]
            for deps in remaining.values():
                deps.difference_update(layer)
        return out

    def critical_path(self, cost=lambda node: 1.0) -> list:
        """The longest dependency chain — the one that bounds how fast the mission can finish."""
        best: dict = {}
        for layer in self.levels():
            for node_id in layer:
                node = self.nodes[node_id]
                before = max((best[d] for d in node["depends_on"]), key=lambda p: p[0], default=(0.0, []))
                best[node_id] = (before[0] + cost(node), before[1] + [node_id])
        return max(best.values(), key=lambda p: p[0])[1]

    def dependents(self, node_id: str) -> set:
        out, frontier = set(), {node_id}
        while frontier:
            frontier = {k for k, v in self.nodes.items() if frontier & set(v["depends_on"])} - out
            out |= frontier
        return out

    # -- execution view ---------------------------------------------------
    def ready(self, statuses: dict, outputs: Optional[dict] = None) -> list:
        """Nodes whose prerequisites are met and whose condition (if any) holds."""
        done = ("completed", "skipped")
        out = []
        for node in self.nodes.values():
            if statuses.get(node["id"], "created") not in ("created", "ready", "blocked"):
                continue
            if all(statuses.get(d) in done for d in node["depends_on"]) and self.condition(node, statuses, outputs or {}) is not False:
                out.append(node)
        return out

    @staticmethod
    def condition(node: dict, statuses: dict, outputs: dict) -> Optional[bool]:
        """None: unconditional. False: the branch is not taken (the node is skipped)."""
        when = node.get("when")
        if not when:
            return None
        ref = when.get("node")
        if "status" in when and statuses.get(ref) != when["status"]:
            return False
        if "contains" in when and when["contains"].lower() not in str(outputs.get(ref, "")).lower():
            return False
        if "not_contains" in when and when["not_contains"].lower() in str(outputs.get(ref, "")).lower():
            return False
        return True

    def doomed(self, statuses: dict, outputs: Optional[dict] = None) -> list:
        """Nodes that can never run: a prerequisite failed, or their condition came out false."""
        out = []
        for node in self.nodes.values():
            if statuses.get(node["id"], "created") not in ("created", "ready", "blocked"):
                continue
            deps = [statuses.get(d) for d in node["depends_on"]]
            dead = any(s in ("failed", "cancelled") for s in deps) or (
                all(s in ("completed", "skipped") for s in deps) and self.condition(node, statuses, outputs or {}) is False)
            if not dead and node["depends_on"] and all(s == "skipped" for s in deps) and node.get("when"):
                dead = True
            if dead:
                out.append(node)
        return out

    # -- dynamic modification --------------------------------------------
    def modify(self, changes: list, *, statuses: dict, by: str) -> "PlanGraph":
        """Return a new plan version. Work that has started or finished cannot be rewritten."""
        nodes = {k: dict(v) for k, v in self.nodes.items()}
        frozen = {k for k, s in statuses.items() if s not in ("created", "ready", "blocked")}
        for change in changes:
            op, node_id = change.get("op"), change.get("id") or (change.get("node") or {}).get("id")
            if op == "add":
                if node_id in nodes:
                    raise JarvisError(f"plan: node '{node_id}' already exists")
                nodes[node_id] = change["node"]
            elif op in ("remove", "update", "reassign"):
                if node_id not in nodes:
                    raise JarvisError(f"plan: no node '{node_id}'")
                if node_id in frozen:
                    raise JarvisError(f"plan: node '{node_id}' has already started and cannot be changed")
                if op == "remove":
                    del nodes[node_id]
                    for other in nodes.values():
                        other["depends_on"] = [d for d in other["depends_on"] if d != node_id]
                elif op == "reassign":
                    nodes[node_id]["agent"] = change["agent"]
                else:
                    nodes[node_id].update({k: v for k, v in change.get("node", {}).items() if k != "id"})
            else:
                raise JarvisError(f"plan: unknown change '{op}'")
        return PlanGraph(list(nodes.values()), version=self.version + 1, author=by, source="modified")

    def to_dict(self) -> dict:
        return {"version": self.version, "author": self.author, "source": self.source,
                "nodes": list(self.nodes.values()), "levels": self.levels(), "criticalPath": self.critical_path()}

    @classmethod
    def from_dict(cls, data: dict) -> "PlanGraph":
        return cls(data["nodes"], version=data.get("version", 1), author=data.get("author", "athena"),
                   source=data.get("source", "derived"))


def derive_plan(objective: dict, agents: list, *, max_nodes: int = 12) -> PlanGraph:
    """A plan from the council alone: discovery, then analysis, then building, then evaluation."""
    intent = objective["intent"]
    criteria = "; ".join(objective.get("success_criteria") or [])
    nodes, previous = [], []
    for phase in _PHASES:
        layer = []
        for agent in phase:
            if agent in agents:
                goal = f"{_INSTRUCTION[agent]}\nObjective: {intent}" + (f"\nSuccess criteria: {criteria}" if criteria else "")
                nodes.append({"id": agent, "title": _INSTRUCTION[agent].split(".")[0], "goal": goal, "agent": agent,
                              "depends_on": list(previous), "mode": "sequential" if previous else "parallel",
                              "side_effects": "write" if agent == "hephaestus" else "read"})
                layer.append(agent)
        previous = layer or previous
    for agent in agents:  # agents outside the canonical ten, or ZEUS on its own
        if agent not in {n["agent"] for n in nodes} and (agent != "zeus" or not nodes):
            nodes.append({"id": agent, "title": f"{agent.upper()} contribution", "agent": agent, "depends_on": [],
                          "goal": f"{_INSTRUCTION.get(agent, 'Contribute your expertise to the objective.')}\nObjective: {intent}"})
    return PlanGraph(nodes[:max_nodes], author="athena", source="derived")


_JSON = re.compile(r"\{.*\}", re.DOTALL)

PLAN_PROMPT = """Build an execution plan for the objective below as JSON and nothing else:
{{"nodes": [{{"id": "short_id", "title": "...", "goal": "what this agent must do", "agent": "<one of: {agents}>",
"depends_on": ["ids that must finish first"], "mode": "parallel|sequential|divergent|redundant"}}]}}
Rules: at most {max_nodes} nodes; independent work must not depend on each other so it can run in parallel;
use "redundant" only for a critical step worth doing twice, "divergent" to explore alternative approaches;
end with an evaluation node when an evaluator is available.
Agents and what they do:
{roster}
Objective: {intent}
Constraints: {constraints}
Success criteria: {criteria}"""


def parse_plan(text: str, agents: list, *, max_nodes: int) -> PlanGraph:
    """Turn ATHENA's answer into a validated plan, or raise."""
    match = _JSON.search(text or "")
    if not match:
        raise SchemaValidationError("plan: no JSON object in the planner's answer")
    try:
        data = json.loads(match.group(0))
    except ValueError as exc:
        raise SchemaValidationError(f"plan: invalid JSON ({exc})") from None
    nodes = data.get("nodes") if isinstance(data, dict) else None
    if not isinstance(nodes, list):
        raise SchemaValidationError("plan: expected {\"nodes\": [...]}")
    for node in nodes:
        if isinstance(node, dict) and isinstance(node.get("agent"), str):
            node["agent"] = node["agent"].lower()
    plan = PlanGraph(nodes, author="athena", source="athena")
    plan.validate(agents=agents, max_nodes=max_nodes)
    return plan
