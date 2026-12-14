"""Canonical Merge: one consistent result out of many branches.

Nothing is merged before it is validated (finished, non-empty, not
quarantined, prerequisites present). Then a ladder of strategies is climbed
only as far as needed:

exact      outputs are identical or independent — combine deterministically
smart      replicas that say the same thing in different words are reconciled
reviewer   an evaluator (found by capability; normally APOLLO) rules on it
escalation a human arbitrates

Agreement between replicas is evidence, not proof: a merge records the
dissenting outputs and never raises confidence to certainty.
"""

import re
from typing import Optional

from jarvis_pantheon.contracts import ExecutionContract, digest

STRATEGIES = ("exact", "smart", "reviewer", "escalation")
_WORD = re.compile(r"[a-z0-9]+")
_NUMBER = re.compile(r"(?<![\w.])\d+(?:\.\d+)?")


def normalise(text: str) -> str:
    return " ".join(_WORD.findall((text or "").lower()))


def similarity(a: str, b: str) -> float:
    """Jaccard overlap of the word sets — lexical, not semantic."""
    wa, wb = set(normalise(a).split()), set(normalise(b).split())
    return len(wa & wb) / len(wa | wb) if wa | wb else 1.0


class CanonicalMerge:
    def __init__(self, runner, governance, *, agree_at: float = 0.5, default: str = "smart"):
        self.runner, self.governance, self.agree_at, self.default = runner, governance, agree_at, default

    # -- replicas of one node --------------------------------------------
    def replicas(self, node: dict, results: list, strategy: Optional[str] = None) -> dict:
        """Reconcile the outputs of one node's redundant or divergent replicas."""
        strategy = strategy or node.get("merge") or self.default
        good = [r for r in results if r.get("status") == "completed" and (r.get("text") or "").strip()]
        if not good:
            return {"ok": False, "text": "", "confidence": 0.0, "strategy": strategy, "conflicts": [],
                    "error": next((r.get("error") for r in results if r.get("error")), "no replica produced a result")}
        if len(good) == 1:
            partial = len(results) > 1
            return {"ok": True, "text": good[0]["text"], "confidence": 0.55 if partial else 0.7, "strategy": "exact",
                    "conflicts": [], "chosen": good[0], "note": "only one replica succeeded" if partial else None}
        if len({normalise(r["text"]) for r in good}) == 1:
            return {"ok": True, "text": good[0]["text"], "confidence": 0.9, "strategy": "exact", "conflicts": [], "chosen": good[0]}
        if node["mode"] == "divergent":
            # Alternatives are meant to differ: keep them all for the evaluator, lead with the fullest.
            best = max(good, key=lambda r: len(r["text"]))
            text = "\n\n".join(f"Approach {i + 1} ({r['agent'].upper()}):\n{r['text']}" for i, r in enumerate(good))
            return {"ok": True, "text": text, "confidence": 0.6, "strategy": "smart", "conflicts": [], "chosen": best,
                    "alternatives": len(good)}
        if strategy == "exact":
            # Not reconciled here: the node completes carrying its conflict, and the
            # mission-level ladder (reviewer, then a human) decides what to do with it.
            return {"ok": True, "text": good[0]["text"], "confidence": 0.35, "strategy": "exact", "chosen": good[0],
                    "conflicts": [{"kind": "replicas_differ", "node": node["id"], "outputs": [r["text"][:300] for r in good]}],
                    "dissent": [r["text"][:300] for r in good[1:]]}
        # smart: cluster by similarity, take the majority, keep the dissent.
        clusters: list = []
        for r in good:
            home = next((c for c in clusters if similarity(c[0]["text"], r["text"]) >= self.agree_at), None)
            (home.append(r) if home is not None else clusters.append([r]))
        clusters.sort(key=len, reverse=True)
        majority, numbers = clusters[0], [set(_NUMBER.findall(r["text"])) for r in good]
        number_clash = any(a and b and a != b for a in numbers for b in numbers)
        conflicts = []
        if len(clusters) > 1 and len(majority) <= len(good) / 2:
            conflicts.append({"kind": "no_majority", "node": node["id"], "outputs": [c[0]["text"][:300] for c in clusters]})
        elif number_clash and len(clusters) > 1:
            conflicts.append({"kind": "numbers_differ", "node": node["id"], "outputs": [r["text"][:300] for r in good]})
        chosen = max(majority, key=lambda r: len(r["text"]))
        confidence = 0.35 if conflicts else round(0.55 + 0.35 * len(majority) / len(good), 2)
        return {"ok": True, "text": chosen["text"], "confidence": confidence,
                "strategy": "smart", "conflicts": conflicts, "chosen": chosen,
                "dissent": [c[0]["text"][:300] for c in clusters[1:]]}

    # -- the mission's canonical result -----------------------------------
    async def canonical(self, mission: dict, plan, *, strategy: Optional[str] = None) -> dict:
        """Validate every branch, detect what is missing or contradictory, climb the ladder."""
        strategy = strategy or mission["objective"].get("merge") or self.default
        tasks, items, missing, conflicts, skipped = mission["tasks"], [], [], [], []
        for node_id in [n for layer in plan.levels() for n in layer]:
            node, task = plan.nodes[node_id], tasks.get(node_id, {})
            status = task.get("status", "created")
            if status == "completed" and (task.get("output") or "").strip():
                items.append({"node": node_id, "agent": task.get("agent"), "text": task["output"],
                              "confidence": task.get("confidence", 0.7), "mesh_task": task.get("mesh_task"),
                              "untrusted": bool(task.get("untrusted")), "digest": digest(task["output"])})
                conflicts += task.get("conflicts") or []
            elif status == "skipped":
                skipped.append({"node": node_id, "reason": task.get("reason", "condition not met")})
            elif not node.get("optional"):
                missing.append({"node": node_id, "status": status, "error": task.get("error")})
            for dep in node["depends_on"]:
                if status == "completed" and tasks.get(dep, {}).get("status") not in ("completed", "skipped"):
                    conflicts.append({"kind": "dependency_violated", "node": node_id, "dependency": dep})
        canonical = {"strategy": "exact", "items": items, "missing": missing, "conflicts": conflicts, "skipped": skipped,
                     "review": None, "status": "ok"}
        if not items:
            canonical["status"] = "failed"
            return canonical
        if not missing and not conflicts and strategy in ("exact", "smart"):
            canonical["strategy"] = strategy
            return canonical

        if strategy != "escalation":
            review = await self._review(mission, canonical)
            canonical["review"], canonical["strategy"] = review, "reviewer"
            if review and review["verdict"] == "accept" and not missing:
                return canonical
        canonical["strategy"] = "escalation"
        canonical["status"] = await self._escalate(mission, canonical)
        return canonical

    async def _review(self, mission: dict, canonical: dict) -> Optional[dict]:
        """Ask an evaluator — whoever offers ``evaluation.verification`` — to rule on the results."""
        listing = "\n\n".join(f"[{i['node']} by {(i['agent'] or '?').upper()}]\n{i['text']}" for i in canonical["items"])
        problems = "; ".join(f"{c['kind']} in {c.get('node')}" for c in canonical["conflicts"]) or "none detected automatically"
        gaps = ", ".join(m["node"] for m in canonical["missing"]) or "none"
        goal = ("Review these branch results before they are merged. First line: ACCEPT or REJECT. Then list any "
                "contradictions, unsupported claims and what is missing.\n"
                f"Objective: {mission['objective']['intent']}\nDetected problems: {problems}\nMissing branches: {gaps}")
        try:
            reply = await self.runner.ask(goal, capability="evaluation.verification", context=listing,
                                          mission_id=mission["missionId"], task_id="merge_review", source="workflow",
                                          key=f"{mission['missionId']}:merge_review:{mission['version']}")
        except Exception as exc:  # no evaluator available: the ladder continues to a human
            return {"verdict": "unavailable", "notes": str(exc), "agent": None}
        text = (reply.get("text") or "").strip()
        head = text[:200].upper()
        verdict = "reject" if ("REJECT" in head or reply.get("status") != "completed" or not text) else "accept"
        return {"verdict": verdict, "notes": text[:2000], "agent": reply.get("agent")}

    async def _escalate(self, mission: dict, canonical: dict) -> str:
        summary = (f"Merge needs a decision: {len(canonical['conflicts'])} conflict(s), "
                   f"{len(canonical['missing'])} missing branch(es)")
        contract = ExecutionContract(
            operation="merge.accept", actor="workflow", mission_id=mission["missionId"], state_version=mission["version"],
            inputs={"conflicts": canonical["conflicts"], "missing": canonical["missing"],
                    "review": canonical["review"], "items": [i["digest"] for i in canonical["items"]]},
            resource="canonical_result", correlation_id=mission["correlationId"])
        request = await self.governance.hitl.request(contract, boundary="merge_escalation", summary=summary,
                                                     risk=mission.get("risk", "medium"),
                                                     reasons=[c["kind"] for c in canonical["conflicts"]] or ["incomplete results"])
        canonical["arbitration"] = {"id": request["id"], "status": request["status"], "by": request["decidedBy"], "note": request["note"]}
        if request["status"] == "modified" and isinstance((request["changes"] or {}).get("text"), str):
            canonical["items"] = [{"node": "human_arbitration", "agent": request["decidedBy"], "text": request["changes"]["text"],
                                   "confidence": 0.95, "mesh_task": None, "untrusted": False,
                                   "digest": digest(request["changes"]["text"])}]
            return "ok"
        return "ok" if request["status"] == "approved" else "failed"
