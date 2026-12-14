"""The Council: who takes part in a mission, in which role, and how it decides.

ZEUS chairs. Formation is cheap and deterministic (the relevance engine picks,
roles follow from each agent's layer). Deliberation is opt-in: members propose
in parallel, an evaluator scores the proposals, and the chair's decision is
recorded together with the alternatives, the evidence and the dissent —
because agreement is not the same thing as being right.
"""

import asyncio
import time
from typing import Optional

from jarvis_core.ids import new_id

ROLES = {"governance": "chair", "intelligence": "advisor", "communication": "mediator",
         "execution": "executor", "protection": "guardian"}


class CouncilManager:
    def __init__(self, registry, relevance, runner, store, ledger):
        self.registry, self.relevance, self.runner, self.store, self.ledger = registry, relevance, runner, store, ledger

    def form(self, mission: dict, selection) -> dict:
        """Assemble the council for a mission and record why each member is there."""
        members = []
        for agent in selection.agents:
            manifest = self.registry.get(agent)
            role = "chair" if agent == "zeus" else ROLES[manifest.layer] if manifest.layer != "governance" else "harmoniser"
            if "evaluation.verification" in manifest.capabilities:
                role = "evaluator"
            members.append({"agent": agent, "role": role, "responsibility": manifest.flow[1] + " → " + manifest.flow[2],
                            "mandatory": agent in selection.mandatory, "permissions": list(manifest.permissions)})
        record = self.decision(
            mission["missionId"], kind="council.formation", question="Which agents does this objective need?",
            chosen=", ".join(a.upper() for a in selection.agents) or "none (direct answer)",
            alternatives=[{"option": s.agent.upper(), "score": round(s.final, 3), "reason": s.reason}
                          for s in selection.scores if s.agent not in selection.agents][:6],
            evidence=selection.explanation, assumptions=["relevance is scored lexically from the objective text"],
            participants=[m["agent"] for m in members], approvals=["zeus"], dissent=[],
            risk=mission.get("risk", "low"), rationale="; ".join(selection.explanation[:4]) or "relevance scoring")
        return {"chair": "zeus", "members": members, "pattern": selection.pattern, "decision": record["id"],
                "gaps": selection.gaps, "excluded": selection.excluded, "alternatives": selection.alternatives}

    def decision(self, mission_id: Optional[str], *, kind: str, question: str, chosen: str, alternatives: list,
                 evidence: list, assumptions: list, participants: list, approvals: list, dissent: list, risk: str,
                 rationale: str) -> dict:
        """Write an auditable decision record into mission state and the ledger."""
        record = {"id": new_id("dec"), "kind": kind, "question": question, "chosen": chosen, "alternatives": alternatives,
                  "evidence": evidence, "assumptions": assumptions, "participants": participants, "approvals": approvals,
                  "dissent": dissent, "risk": risk, "rationale": rationale, "ts": time.time()}
        if mission_id:
            self.store.apply(mission_id, lambda m: m["decisions"].append(record), actor="zeus",
                             events=[("decision.proposed", {"decision": record["id"], "kind": kind, "agent": "zeus"}),
                                     ("decision.approved", {"decision": record["id"], "kind": kind, "by": approvals})])
        self.ledger.append("decision.record", "zeus", record, mission_id=mission_id)
        return record

    async def deliberate(self, mission: dict, question: str, *, members: Optional[list] = None, timeout: float = 120.0) -> dict:
        """Proposals in parallel → evaluation → the chair decides → the record keeps the dissent."""
        mission_id = mission["missionId"]
        members = [m for m in (members or mission["participants"]) if m != "zeus" and self.registry.available(m)]
        if not members:
            members = [m.id for m in self.registry.discover(capability_category="strategy")][:1]
        goal = f"Propose how to resolve this, from your domain's point of view, in a few sentences.\nQuestion: {question}"
        replies = await asyncio.gather(*(self.runner.ask(
            goal, agent=m, mission_id=mission_id, task_id=f"council_{m}", timeout=timeout,
            key=f"{mission_id}:council:{m}:{mission['version']}") for m in members), return_exceptions=True)
        proposals = [{"agent": m, "proposal": r["text"]} for m, r in zip(members, replies)
                     if isinstance(r, dict) and r.get("status") == "completed" and r.get("text")]
        if not proposals:
            return self.decision(mission_id, kind="council.deliberation", question=question, chosen="no decision",
                                 alternatives=[], evidence=[], assumptions=[], participants=members, approvals=[],
                                 dissent=[], risk=mission.get("risk", "low"), rationale="no member produced a proposal")
        listing = "\n\n".join(f"[{p['agent'].upper()}]\n{p['proposal']}" for p in proposals)
        evaluation, chosen = None, proposals[0]
        if len(proposals) > 1:
            try:
                review = await self.runner.ask(
                    "Evaluate these proposals against the question. Name the strongest one by its agent name on the "
                    f"first line, then give the evidence for and against each.\nQuestion: {question}",
                    capability="evaluation.scoring", context=listing, mission_id=mission_id, task_id="council_evaluation",
                    source="zeus", timeout=timeout, key=f"{mission_id}:council:evaluation:{mission['version']}")
                evaluation = review.get("text")
                first = (evaluation or "").split("\n", 1)[0].lower()
                chosen = next((p for p in proposals if p["agent"] in first), proposals[0])
            except Exception as exc:
                evaluation = f"no evaluation available ({exc})"
        return self.decision(
            mission_id, kind="council.deliberation", question=question, chosen=f"{chosen['agent'].upper()}: {chosen['proposal'][:600]}",
            alternatives=[{"option": p["agent"].upper(), "proposal": p["proposal"][:600]} for p in proposals if p is not chosen],
            evidence=[evaluation[:1500]] if evaluation else [], assumptions=["proposals are model-generated and unverified"],
            participants=[p["agent"] for p in proposals], approvals=["zeus"],
            dissent=[p["agent"] for p in proposals if p is not chosen], risk=mission.get("risk", "low"),
            rationale="chosen by evaluation" if evaluation and len(proposals) > 1 else "only proposal")
