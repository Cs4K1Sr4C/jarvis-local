"""JARVIS operating around the Pantheon: routing of user turns, the convene tool, recovery."""

import asyncio

from jarvis_core.db import Database
from tests.conftest import run
from tests.pantheon.helpers import OPERATOR, echo, make, node, who
from tests.support import tool_outputs


async def turn(runtime, text):
    events = [e async for e in runtime.respond(text)]
    return events[-1].data, events


def test_simple_turns_stay_direct_and_complex_ones_become_missions(tmp_path):
    async def go():
        rt, p = make(tmp_path)
        final, events = await turn(rt, "hello, what time is it?")
        assert final["text"].startswith("assistant handled") and "mission_id" not in final
        assert p.store.list() == []

        final, events = await turn(rt, "Research the market trends and discover what our competitors do")
        mission = p.store.get(final["mission_id"])
        assert final["stop_reason"] == "completed" and mission["status"] == "completed"
        assert mission["createdBy"] == "jarvis" and set(mission["participants"]) >= {"artemis", "athena", "apollo"}
        assert final["text"] == mission["result"]["text"] and final["confidence"] == mission["result"]["confidence"]
        phases = [e.data["event"] for e in events if e.type == "status"]
        assert "mission.planning" in phases and "task.completed" in phases and "mission.completed" in phases
        assert [e.type for e in events][-2:] == ["text", "final"]  # spoken once, when it is verified
        # The exchange is remembered like any other turn.
        history = await rt.context.build("main", "and then?", principal="jarvis")
        assert any(m["role"] == "assistant" and m["content"] == final["text"] for m in history)
        await rt.close()
    run(go())


def test_routing_modes(tmp_path):
    async def go():
        rt, p = make(tmp_path, pantheon={"routing": "direct"})
        final, _ = await turn(rt, "Research the market trends and discover what our competitors do")
        assert "mission_id" not in final and p.store.list() == []
        await rt.close()
        rt, p = make(tmp_path / "b", pantheon={"routing": "mission"})
        final, _ = await turn(rt, "hello there")
        assert p.store.get(final["mission_id"])["participants"] == ["zeus"]  # nobody else has a claim on it
        await rt.close()
        rt, p = make(tmp_path / "c", pantheon={"enabled": False})
        assert p is None and not any(type(g).__name__ == "AresGuard" for g in rt.engine.guards) and not rt.registry.has("convene_pantheon")
        final, _ = await turn(rt, "Research the market trends and discover what our competitors do")
        assert final["text"].startswith("assistant handled")
        await rt.close()
    run(go())


def test_a_failed_mission_is_reported_not_papered_over(tmp_path):
    def route(messages, tools):
        if who(messages):
            raise RuntimeError("model unavailable")
        return echo(messages, tools)

    async def go():
        rt, p = make(tmp_path, route, pantheon={"branch_retries": 0, "hitl_timeout_s": 0.05})
        final, _ = await turn(rt, "Research the market trends and discover what our competitors do")
        assert final["stop_reason"] == "failed" and final["text"].startswith("I could not complete that.")
        assert p.store.get(final["mission_id"])["status"] == "failed"
        await rt.close()
    run(go())


def test_the_assistant_can_convene_the_pantheon_itself(tmp_path):
    def route(messages, tools):
        if who(messages):
            return echo(messages, tools)
        outputs = tool_outputs(messages)
        if outputs:
            return "The council says: " + outputs[0][:80]
        return [("convene_pantheon", {"objective": "Evaluate and verify the quality of the release"})]

    async def go():
        rt, p = make(tmp_path, route)
        final, _ = await turn(rt, "hi")
        assert final["text"].startswith("The council says:") and final["tool_calls"] == 1
        mission = p.store.list()[0]
        assert mission["status"] == "completed" and mission["createdBy"] == "jarvis"
        await rt.close()
    run(go())


def test_barge_in_cancels_the_mission(tmp_path):
    async def go():
        rt, p = make(tmp_path, delay=0.3)

        async def interrupt():
            await asyncio.sleep(0.15)
            assert rt.stop_current_turn("barge-in")
        asyncio.ensure_future(interrupt())
        final, _ = await turn(rt, "Research the market trends and discover what our competitors do")
        assert final["stop_reason"] == "stopped" and final["text"] == ""
        assert p.store.get(final["mission_id"])["status"] == "cancelled"
        assert not [a for a in rt.agents.live() if a.ephemeral]
        await rt.close()
    run(go())


def test_missions_interrupted_by_a_crash_are_recovered_suspended(tmp_path):
    from jarvis_pantheon.workflow.plan import PlanGraph
    from tests.pantheon.helpers import decide_when_asked

    async def go():
        db = Database(str(tmp_path / "jarvis.db"))
        rt, p = make(tmp_path, db=db)
        plan = [node("read", "demeter"), node("write", "hephaestus", side_effects="write"),
                node("check", "apollo", depends_on=["read", "write"])]
        # Bring a mission to the point where two branches are running, then let the process "die".
        mid = p.workflow.create({"intent": "crash me", "plan": plan}, by=OPERATOR)["missionId"]
        p.store.transition(mid, "planning", actor="zeus", stage="plan")
        p.store.apply(mid, lambda m: m.update(plan=PlanGraph(plan).to_dict(), participants=["demeter", "hephaestus", "apollo"]), actor="athena")
        p.store.transition(mid, "executing", actor="zeus", stage="execute")
        for task, effects in (("read", "read"), ("write", "write")):
            p.store.task(mid, task, "ready", actor="workflow", side_effects=effects)
            p.store.task(mid, task, "running", actor="workflow")

        rt2, p2 = make(tmp_path, db=db)  # same database, new process
        assert await p2.workflow.recover() == [mid]
        recovered = p2.store.get(mid)
        assert recovered["status"] == "suspended"
        assert recovered["tasks"]["read"]["status"] == "ready"  # read-only: safe to run again
        assert recovered["tasks"]["write"]["status"] == "escalated"  # side effects unknown: a human decides
        resumed = asyncio.ensure_future(_resume_and_wait(p2, mid))
        request = await decide_when_asked(p2, "approve", note="write was verified by hand")
        done = await resumed
        assert request["boundary"] == "merge_escalation"
        assert done["status"] == "completed" and done["tasks"]["read"]["status"] == "completed"
        assert done["tasks"]["write"]["status"] == "escalated"  # never silently re-run
        await rt2.close()
    run(go())


async def _resume_and_wait(p, mid):
    p.workflow.resume(mid, by=OPERATOR)
    return await p.workflow.wait(mid, timeout=10)
