"""Response Synthesis: the validated results become one answer.

The synthesizer adds no facts. It asks a communicator (found by capability;
normally HERMES) to compose the canonical items into a coherent reply, and
falls back to a plain composition if that fails. What it always preserves:
which branch each part came from, how confident the merge was, and everything
that remains unresolved.
"""

import re

_CAVEAT = re.compile(r"(?im)^.*\b(unverified|assumption|assumed|could not|unable to|uncertain|not confirmed)\b.*$")


class ResponseSynthesizer:
    def __init__(self, runner, governance):
        self.runner, self.governance = runner, governance

    async def synthesize(self, mission: dict, canonical: dict) -> dict:
        items = canonical["items"]
        uncertainties = [f"branch '{m['node']}' did not finish ({m['status']}): {m.get('error') or 'no detail'}" for m in canonical["missing"]]
        uncertainties += [f"{c['kind'].replace('_', ' ')} in '{c.get('node')}'" for c in canonical["conflicts"]]
        if canonical.get("review") and canonical["review"]["verdict"] == "reject":
            uncertainties.append("the evaluator rejected the merged result: " + canonical["review"]["notes"][:300])
        for item in items:
            for match in list(_CAVEAT.finditer(item["text"]))[:2]:
                uncertainties.append(f"{(item['agent'] or '?').upper()}: {match.group(0).strip()[:200]}")
        coverage = len(items) / max(1, len(items) + len(canonical["missing"]))
        confidence = round(min(i["confidence"] for i in items) * coverage * (0.8 if canonical["conflicts"] else 1.0), 2)

        composed_by, text = None, items[0]["text"]
        if len(items) > 1:
            listing = "\n\n".join(
                self.governance.hecate.handoff(f"[{i['node']} by {(i['agent'] or '?').upper()}]\n{i['text']}",
                                               source=f"branch:{i['node']}", trusted=not i["untrusted"]) for i in items)
            goal = ("Compose the final answer to the objective from the validated results in the context. "
                    "Add no new facts, keep every caveat, and be brief enough to be read aloud.\n"
                    f"Objective: {mission['objective']['intent']}")
            try:
                reply = await self.runner.ask(goal, capability="communication.delivery", context=listing,
                                              mission_id=mission["missionId"], task_id="synthesis", source="workflow",
                                              key=f"{mission['missionId']}:synthesis:{mission['version']}")
                if reply.get("status") == "completed" and (reply.get("text") or "").strip():
                    text, composed_by = reply["text"], reply.get("agent")
            except Exception:
                pass
            if composed_by is None:  # plain composition: the last branch is the conclusion, the rest support it
                text = items[-1]["text"]
        text = self.governance.vault.scrub(text)
        return {
            "text": text, "confidence": confidence, "composedBy": composed_by, "strategy": canonical["strategy"],
            "sources": [{"node": i["node"], "agent": i["agent"], "meshTask": i["mesh_task"], "digest": i["digest"],
                         "untrusted": i["untrusted"]} for i in items],
            "uncertainties": list(dict.fromkeys(uncertainties)), "skipped": canonical["skipped"],
        }
