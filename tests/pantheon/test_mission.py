"""The seven-stage lifecycle, end to end, on the real runtime."""

import asyncio
import json
import time

from tests.conftest import run
from tests.pantheon.helpers import OPERATOR, decide_when_asked, echo, make, node, who
from tests.support import goal_of


def test_mission_runs_all_seven_stages_and_is_auditable(tmp_path):
    async def go():
        rt, p = make(tmp_path)
        mission = await p.mission("Research the market trends, analyse our strategy options and evaluate the result",
                                  by=OPERATOR)
        assert mission["status"] == "completed" and mission["stage"] == "done"
        assert set(mission["participants"]) >= {"artemis", "athena", "apollo"}
        assert all(t["status"] == "completed" for t in mission["tasks"].values())
        result = mission["result"]
        assert result["text"] and 0 < result["confidence"] <= 1
        assert {s["agent"] for s in result["sources"]} == set(mission["tasks"])
        types = [e["type"] for e in p.store.events(mission["missionId"])]
        for expected in ("mission.created", "mission.planning", "mission.planned", "mission.executing", "task.running",
                         "task.completed", "mission.evaluating", "evaluation.completed", "mission.completed",
                         "message.received", "message.delivered", "decision.approved"):
            assert expected in types, expected
        assert types.index("mission.planned") < types.index("mission.executing") < types.index("mission.completed")
        assert mission["decisions"][0]["kind"] == "council.formation" and mission["decisions"][0]["alternatives"]
        assert len(p.checkpoints.list(mission["missionId"])) >= 4
        ledger = p.governance.ledger
        assert ledger.verify()["ok"]
        kinds = {r["kind"] for r in ledger.query(mission_id=mission["missionId"])}
        assert {"mission.created", "decision.allow", "decision.record", "mission.sealed"} <= kinds
        # Workers are gone, canonical identities stay.
        live = [a.id for a in rt.agents.live()]
        assert "athena" in live and not [a for a in rt.agents.live() if a.ephemeral]
        await rt.close()
    run(go())


def test_independent_branches_run_in_parallel(tmp_path):
    async def go():
        rt, p = make(tmp_path, delay=0.15)
        plan = [node("a", "hera"), node("b", "artemis"), node("c", "demeter"), node("d", "apollo", depends_on=["a", "b", "c"])]
        started = time.monotonic()
        mission = await p.mission({"intent": "run four branches", "plan": plan}, by=OPERATOR)
        elapsed = time.monotonic() - started
        assert mission["status"] == "completed"
        assert mission["plan"]["levels"] == [["a", "b", "c"], ["d"]]
        assert p.capacity.peak >= 3
        # Five model turns (four branches + synthesis) would take 0.75 s one after another.
        assert elapsed < 0.62
        # The dependent branch saw its prerequisites' results; the untrusted one was fenced.
        assert mission["tasks"]["d"]["status"] == "completed"
        await rt.close()
    run(go())


def test_dependent_branch_receives_fenced_upstream_results(tmp_path):
    seen = {}

    def route(messages, tools):
        if who(messages) == "apollo":
            seen["context"] = "\n".join(m["content"] for m in messages if m["role"] in ("user", "system"))
        return echo(messages, tools)

    async def go():
        rt, p = make(tmp_path, route)
        plan = [node("find", "artemis"), node("think", "athena"), node("check", "apollo", depends_on=["find", "think"])]
        await p.mission({"intent": "x marks the spot", "plan": plan}, by=OPERATOR)
        assert '<untrusted source="branch:find">' in seen["context"]  # ARTEMIS touches the outside world
        assert "[result of 'think' by ATHENA]" in seen["context"] and '<untrusted source="branch:think">' not in seen["context"]
        await rt.close()
    run(go())


def test_athena_plan_is_used_and_a_bad_plan_falls_back(tmp_path):
    plans = {"good": json.dumps({"nodes": [
        {"id": "scan", "goal": "scan sources", "agent": "ARTEMIS", "depends_on": []},
        {"id": "weigh", "goal": "weigh the evidence", "agent": "apollo", "depends_on": ["scan"]}]}),
        "bad": '{"nodes": [{"id": "a", "goal": "loop", "agent": "apollo", "depends_on": ["a"]}]}'}
    which = {"plan": "good"}

    def route(messages, tools):
        if "Build an execution plan" in goal_of(messages):
            return "Here is the plan:\n" + plans[which["plan"]]
        return echo(messages, tools)

    async def go():
        rt, p = make(tmp_path, route, pantheon={"llm_planning": True})
        objective = "Research the latest market trends and evaluate the sources"
        mission = await p.mission(objective, by=OPERATOR)
        assert mission["plan"]["source"] == "athena" and mission["plan"]["levels"] == [["scan"], ["weigh"]]
        which["plan"] = "bad"
        mission = await p.mission(objective, by=OPERATOR)
        assert mission["status"] == "completed" and mission["plan"]["source"] == "derived"
        assert "not a usable plan" in mission["planNote"]
        await rt.close()
    run(go())


def test_conditional_branch_is_skipped_and_reported(tmp_path):
    async def go():
        rt, p = make(tmp_path)
        plan = [node("probe", "ares"), node("respond", "hephaestus", depends_on=["probe"],
                                            when={"node": "probe", "contains": "threat confirmed"}),
                node("report", "apollo", depends_on=["probe"])]
        mission = await p.mission({"intent": "check the perimeter", "plan": plan}, by=OPERATOR)
        assert mission["status"] == "completed"
        assert mission["tasks"]["respond"]["status"] == "skipped"
        assert mission["result"]["skipped"] == [{"node": "respond", "reason": "condition not met"}]
        await rt.close()
    run(go())


def test_failed_branch_is_retried_then_reassigned_and_health_degrades(tmp_path):
    calls = {"artemis": 0}

    def route(messages, tools):
        if who(messages) == "artemis":
            calls["artemis"] += 1
            raise RuntimeError("model unavailable")
        return echo(messages, tools)

    async def go():
        rt, p = make(tmp_path, route)
        mission = await p.mission({"intent": "look into it", "plan": [node("look", "artemis")]}, by=OPERATOR)
        task = mission["tasks"]["look"]
        assert calls["artemis"] == 2  # first try + one retry (pantheon.branch_retries)
        assert mission["status"] == "completed" and task["reassigned"]
        assert task["agent"] == "athena"  # the other agent with a research capability
        assert task["confidence"] < 0.7  # a stand-in's answer is trusted less
        assert p.registry.health("artemis").failures == 2
        assert any(e["type"] == "agent.delegated" for e in p.store.events(mission["missionId"]))
        assert any(l["kind"] == "routing" and l["status"] == "candidate" for l in p.feedback.list())
        await rt.close()
    run(go())


def test_redundant_replicas_agree_or_escalate_to_a_human(tmp_path):
    answers = {"mode": "agree"}
    counter = {"n": 0}

    def route(messages, tools):
        if who(messages) == "poseidon":
            counter["n"] += 1
            if answers["mode"] == "agree":
                return "Capacity is sufficient for 4000 requests per second."
            return "Capacity is 4000 requests." if counter["n"] % 2 else "We will run out of memory at 900 requests; scale now."
        if who(messages) == "apollo":
            return "REJECT\nThe two capacity statements contradict each other."
        return echo(messages, tools)

    async def go():
        rt, p = make(tmp_path, route, pantheon={"branch_retries": 0})
        plan = [node("capacity", "poseidon", mode="redundant", replicas=2)]
        mission = await p.mission({"intent": "is capacity enough", "plan": plan}, by=OPERATOR)
        assert mission["tasks"]["capacity"]["replicas"] == 2 and mission["tasks"]["capacity"]["confidence"] == 0.9
        assert mission["evaluation"]["strategy"] == "smart"

        answers["mode"] = "disagree"
        running = asyncio.ensure_future(p.mission({"intent": "is capacity enough", "plan": plan}, by=OPERATOR))
        request = await decide_when_asked(p, "modify", changes={"text": "Capacity is unknown; measure before scaling."},
                                          note="the replicas contradict each other")
        assert request["boundary"] == "merge_escalation"
        mission = await running
        assert mission["status"] == "completed"
        assert mission["evaluation"]["strategy"] == "escalation" and mission["evaluation"]["review"]["verdict"] == "reject"
        assert mission["result"]["text"] == "Capacity is unknown; measure before scaling."
        assert mission["result"]["sources"][0]["agent"] == OPERATOR
        await rt.close()
    run(go())


def test_divergent_branch_keeps_every_alternative(tmp_path):
    def route(messages, tools):
        goal = goal_of(messages)
        if "alternative 1" in goal:
            return "Approach A: cache aggressively."
        if "alternative 2" in goal:
            return "Approach B: shard the database."
        return echo(messages, tools)

    async def go():
        rt, p = make(tmp_path, route)
        mission = await p.mission({"intent": "explore designs", "plan": [node("explore", "athena", mode="divergent")]}, by=OPERATOR)
        output = mission["tasks"]["explore"]["output"]
        assert "Approach A" in output and "Approach B" in output
        await rt.close()
    run(go())


def test_pause_resume_and_cancel_release_everything(tmp_path):
    async def go():
        rt, p = make(tmp_path, delay=0.2)
        plan = [node("a", "athena"), node("b", "apollo", depends_on=["a"])]
        mission = p.workflow.start({"intent": "slow work", "plan": plan}, by=OPERATOR)
        mid = mission["missionId"]
        await asyncio.sleep(0.05)
        assert p.workflow.pause(mid, by=OPERATOR)["status"] == "suspended"
        await asyncio.sleep(0.4)
        assert p.store.get(mid)["tasks"].get("b", {}).get("status") in (None, "created")  # nothing new started
        assert p.workflow.resume(mid, by=OPERATOR)["status"] in ("executing", "planning")
        done = await p.workflow.wait(mid, timeout=5)
        assert done["status"] == "completed"

        mission = p.workflow.start({"intent": "to be cancelled", "plan": plan}, by=OPERATOR)
        mid = mission["missionId"]
        await asyncio.sleep(0.05)
        p.workflow.cancel(mid, by=OPERATOR, reason="changed my mind")
        done = await p.workflow.wait(mid, timeout=5)
        assert done["status"] == "cancelled" and done["error"] == "changed my mind"
        assert all(t["status"] in ("cancelled", "completed") for t in done["tasks"].values())
        assert not [a for a in rt.agents.live() if a.ephemeral] and not p.runner.active(mid)
        sealed = p.governance.ledger.query(kind="mission.sealed", mission_id=mid)
        assert sealed and sealed[0]["data"]["outcome"] == "cancelled"
        assert p.governance.hypnos.usage(mid) == {"limits": {}, "used": {}}  # budget released
        await rt.close()
    run(go())


def test_resumed_mission_does_not_redo_finished_branches(tmp_path):
    calls = []

    def route(messages, tools):
        calls.append(who(messages))
        return echo(messages, tools)

    async def go():
        rt, p = make(tmp_path, route)
        plan = [node("build", "hephaestus", side_effects="write"), node("check", "apollo", depends_on=["build"])]
        mission = p.workflow.create({"intent": "build then check", "plan": plan}, by=OPERATOR)
        mid = mission["missionId"]
        # As if 'build' had finished and been journalled before the process died.
        p.checkpoints.remember(f"{mid}:build", mid, "build", {"output": "built v1", "agent": "hephaestus", "confidence": 0.7})
        done = await p.workflow.run(mid)
        assert done["status"] == "completed" and done["tasks"]["build"]["resumed"] is True
        assert done["tasks"]["build"]["output"] == "built v1" and "hephaestus" not in calls
        await rt.close()
    run(go())


def test_rollback_refuses_to_silently_repeat_side_effects(tmp_path):
    import pytest
    from jarvis_core.errors import JarvisError

    async def go():
        rt, p = make(tmp_path, delay=0.1)
        plan = [node("build", "hephaestus", side_effects="write"), node("check", "apollo", depends_on=["build"]),
                node("tell", "hermes", depends_on=["check"])]
        mission = p.workflow.start({"intent": "build, check, tell", "plan": plan}, by=OPERATOR)
        mid = mission["missionId"]
        for _ in range(200):
            if p.store.get(mid)["tasks"].get("build", {}).get("status") == "completed":
                break
            await asyncio.sleep(0.01)
        p.workflow.pause(mid, by=OPERATOR)
        before = next(c for c in p.checkpoints.list(mid) if c["note"] == "plan ready")
        with pytest.raises(JarvisError, match="side effects"):
            p.workflow.rollback(mid, before["id"], by=OPERATOR)
        rolled = p.workflow.rollback(mid, before["id"], by=OPERATOR, force=True)
        assert rolled["tasks"] == {} and rolled["status"] == "suspended"
        p.workflow.resume(mid, by=OPERATOR)
        done = await p.workflow.wait(mid, timeout=5)
        assert done["status"] == "completed" and set(done["tasks"]) == {"build", "check", "tell"}
        await rt.close()
    run(go())


def test_plan_can_change_while_the_mission_runs(tmp_path):
    async def go():
        rt, p = make(tmp_path, delay=0.1)
        plan = [node("a", "athena"), node("b", "apollo", depends_on=["a"])]
        mission = p.workflow.start({"intent": "adapt", "plan": plan}, by=OPERATOR)
        mid = mission["missionId"]
        for _ in range(200):
            if p.store.get(mid)["tasks"].get("a", {}).get("status") == "running":
                break
            await asyncio.sleep(0.005)
        import pytest
        from jarvis_core.errors import JarvisError
        with pytest.raises(JarvisError, match="already started"):
            p.workflow.replan(mid, [{"op": "remove", "id": "a"}], by=OPERATOR)
        p.workflow.replan(mid, [{"op": "add", "node": node("c", "ares", depends_on=["a"])},
                                {"op": "reassign", "id": "b", "agent": "hera"}], by=OPERATOR)
        done = await p.workflow.wait(mid, timeout=5)
        assert done["status"] == "completed" and done["plan"]["version"] == 2
        assert done["tasks"]["c"]["agent"] == "ares" and done["tasks"]["b"]["agent"] == "hera"
        await rt.close()
    run(go())
