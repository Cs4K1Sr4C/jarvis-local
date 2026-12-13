"""Registry, relevance, communication fabric and mission state store."""

import asyncio
import time

import pytest

from jarvis_agents.agent import InvalidTransition
from jarvis_core.errors import BudgetExceeded, JarvisError, NotFound, PermissionDenied, SchemaValidationError
from jarvis_pantheon.contracts import PantheonMessage
from jarvis_pantheon.manifests import CANONICAL, ROUTING_POLICIES
from jarvis_pantheon.state import ConcurrencyConflict
from tests.conftest import run
from tests.pantheon.helpers import OPERATOR, echo, make, node, who

TEN = ["zeus", "athena", "hermes", "apollo", "hephaestus", "demeter", "ares", "hera", "poseidon", "artemis"]


def msg(type="task.note", source="zeus", **kw):
    kw.setdefault("target", {"agentId": "apollo"})
    return PantheonMessage(type=type, source={"agentId": source, "role": "agent"}, payload=kw.pop("payload", {"n": 1}), **kw)


# -- registry ---------------------------------------------------------------
def test_ten_canonical_agents_are_registered_validated_and_lazy(tmp_path):
    rt, p = make(tmp_path)
    assert p.registry.ids() == TEN
    for manifest in p.registry.manifests():
        assert manifest.name == manifest.id.upper() and len(manifest.flow) == 5 and len(manifest.toolsets) == 5
        assert not rt.permissions.is_admin(manifest.id)
    # Nothing is instantiated until it is used; the mesh still holds only the assistant.
    assert [a.id for a in rt.agents.live()] == ["jarvis"]
    assert all(a["state"] == "dormant" for a in p.registry.snapshot())
    assert [m.id for m in p.registry.discover(capability="security.threat_detection")] == ["ares"]
    assert {m.id for m in p.registry.discover(capability_category="research")} == {"athena", "artemis"}
    assert {m.id for m in p.registry.discover(layer="protection")} == {"ares"}
    assert p.registry.tool_owners("forge_draft_tool") == ["hephaestus"]
    assert "get_weather_report" in [s.name for s in p.registry.tools_for("artemis")]
    assert "get_weather_report" not in [s.name for s in p.registry.tools_for("hera")]  # least privilege


def test_manifests_are_validated_and_only_the_operator_registers(tmp_path):
    rt, p = make(tmp_path)
    bad = dict(CANONICAL[0], id="Zeus!")
    with pytest.raises(SchemaValidationError):
        p.register_agent(bad, by=OPERATOR)
    with pytest.raises(SchemaValidationError, match="unknown dependencies"):
        p.register_agent(dict(CANONICAL[1], id="nyx", name="NYX", dependencies=["erebus"]), by=OPERATOR)
    with pytest.raises(PermissionDenied):
        p.register_agent(dict(CANONICAL[1], id="nyx", name="NYX"), by="athena")


def test_an_eleventh_agent_is_added_by_manifest_alone(tmp_path):
    async def go():
        rt, p = make(tmp_path)
        p.register_agent({
            "id": "dionysus", "name": "DIONYSUS", "domain": "Creativity & Celebration", "layer": "intelligence",
            "description": "Brainstorms playful, unconventional ideas.", "flow": ["Listen", "Riff", "Refine"],
            "toolsets": ["Idea Engine"], "capabilities": ["creativity.brainstorm"], "keywords": ["brainstorm", "playful", "party"],
        }, by=OPERATOR)
        assert "dionysus" in p.relevance.select("brainstorm playful party ideas and evaluate the quality").agents
        # Addressed by capability, never by name.
        mission = await p.mission({"intent": "ideas", "plan": [{"id": "riff", "goal": "riff on it", "capability": "creativity.brainstorm"}]}, by=OPERATOR)
        assert mission["status"] == "completed" and mission["tasks"]["riff"]["agent"] == "dionysus"
        await rt.close()
    run(go())


# -- relevance --------------------------------------------------------------
@pytest.mark.parametrize("objective, mission_type", [
    ("Define our long-term strategy and roadmap for the product", "strategic"),
    ("Implement the feature and fix the bug in the code", "software"),
    ("We have a security breach: an attack compromised a server", "security_incident"),
    ("Clean the dataset and fix the records in the database", "data"),
    ("Scale the cluster, the load is too high for our capacity", "infrastructure"),
    ("The webhook messages are not delivered", "communication_failure"),
    ("There is a conflict and a disagreement in the team", "collaboration_conflict"),
    ("Research the market and discover what competitors do", "external_discovery"),
])
def test_starting_routing_policies(tmp_path, objective, mission_type):
    rt, p = make(tmp_path, pantheon={"max_council": 5})
    selection = p.relevance.select(objective)
    assert selection.mission_type == mission_type
    assert set(ROUTING_POLICIES[mission_type]) <= set(selection.mandatory)
    assert selection.pattern == "council" and selection.explanation
    score = selection.scores[0].to_dict()
    assert {"capabilityMatch", "semanticRelevance", "contextAvailability", "historicalReliability", "availability",
            "expectedContribution", "estimatedCost", "estimatedLatency", "riskScore", "finalScore"} <= set(score)


def test_relevance_excludes_replaces_and_reports_gaps(tmp_path):
    rt, p = make(tmp_path)
    assert p.relevance.select("hello there, how are you today").pattern == "direct"
    p.registry.set_status("artemis", "disabled", by=OPERATOR, reason="maintenance")
    selection = p.relevance.select("Research the market and discover what competitors do")
    assert "artemis" not in selection.agents and "unavailable" in selection.excluded["artemis"]
    assert selection.alternatives["artemis"] in selection.agents
    selection = p.relevance.select("analyse this", required=["quantum.entanglement", "security.threat_detection"], exclude=["zeus"])
    assert selection.gaps == ["quantum.entanglement"] and "ares" in selection.agents and "zeus" not in selection.agents
    # Outcomes feed back: an agent that keeps failing scores lower and is marked degraded.
    before = next(s.final for s in p.relevance.score("evaluate and verify quality") if s.agent == "apollo")
    for _ in range(3):
        p.registry.record("apollo", False, 10.0, "boom")
    after = next(s.final for s in p.relevance.score("evaluate and verify quality") if s.agent == "apollo")
    assert after < before and p.registry.health("apollo").status == "degraded"
    p.registry.record("apollo", True, 10.0)
    assert p.registry.health("apollo").status == "active"


# -- communication ----------------------------------------------------------
def test_envelope_is_validated_and_sources_are_authenticated(tmp_path):
    async def go():
        rt, p = make(tmp_path)
        with pytest.raises(SchemaValidationError):
            await p.bus.publish(msg(type="NotDotted"))
        with pytest.raises(SchemaValidationError):
            await p.bus.publish(msg(priority="urgent"))
        with pytest.raises(SchemaValidationError, match="target"):
            await p.bus.publish(msg(target={}))
        with pytest.raises(PermissionDenied, match="unknown message source"):
            await p.bus.publish(msg(source="mallory"))
        # Only authorised components may publish protected decisions; trying is a recorded violation.
        with pytest.raises(PermissionDenied, match="authorised component"):
            await p.bus.publish(msg(type="decision.approved", source="hermes"))
        assert p.governance.nemesis.count("hermes") == 1
        await rt.close()
    run(go())


def test_delivery_ack_retry_dedup_order_and_dead_letters(tmp_path):
    async def go():
        rt, p = make(tmp_path, pantheon={"message_retries": 2})
        seen, fail = [], {"left": 2}

        async def consumer(message):
            if message.payload.get("flaky") and fail["left"]:
                fail["left"] -= 1
                raise ConnectionError("try again")
            if message.payload.get("poison"):
                raise ValueError("cannot process")
            seen.append(message.payload["n"])
            return {"echo": message.payload["n"]}

        p.bus.register("apollo", consumer)
        for n in range(5):  # one partition: strict order
            await p.bus.publish(msg(payload={"n": n}, conversationId="c1"))
        await p.bus.transport.drain()
        assert seen == [0, 1, 2, 3, 4]

        reply = await p.bus.request(msg(payload={"n": 10, "flaky": True}), timeout=2)  # two failures, then delivered
        assert reply == {"echo": 10} and p.bus.stats["retries"] == 2

        first = msg(payload={"n": 20}, idempotencyKey="once")
        await p.bus.publish(first)
        await p.bus.publish(msg(payload={"n": 20}, idempotencyKey="once"))  # redelivery of the same work
        await p.bus.transport.drain()
        assert seen.count(20) == 1 and p.bus.stats["duplicates"] == 1

        poison = msg(payload={"n": 30, "poison": True})
        with pytest.raises(JarvisError, match="not delivered"):
            await p.bus.request(poison, timeout=2)
        dead = p.bus.dead_letters()
        assert [d["id"] for d in dead] == [poison.id] and dead[0]["attempts"] == 3 and "ValueError" in dead[0]["error"]

        expired = msg(payload={"n": 40}, expiresAt=time.time() - 1)
        await p.bus.publish(expired)
        await p.bus.transport.drain()
        assert 40 not in seen and p.bus.stats["expired"] == 1

        # Routing by capability and by group goes through the registry, not through names.
        p.bus.register("ares", consumer)
        assert await p.bus.publish(msg(target={"capability": "security.threat_detection"}, payload={"n": 50})) == ["ares"]
        p.bus.group("mission:x", ["apollo", "ares", "zeus"])
        assert await p.bus.publish(msg(target={"groupId": "mission:x"}, payload={"n": 60})) == ["apollo", "ares"]
        await p.bus.transport.drain()
        assert seen.count(60) == 2
        history = p.bus.history(correlation_id=first.correlationId)
        assert history[0]["status"] == "acked" and history[0]["envelope"]["source"]["agentId"] == "zeus"
        await rt.close()
    run(go())


def test_circuit_breaker_backpressure_and_redelivery(tmp_path):
    async def go():
        rt, p = make(tmp_path, pantheon={"message_retries": 0, "breaker_threshold": 2, "breaker_cooldown_s": 60, "queue_size": 3})
        state = {"broken": True, "seen": 0}

        async def consumer(message):
            if state["broken"]:
                raise RuntimeError("down")
            state["seen"] += 1

        p.bus.register("apollo", consumer)
        ids = []
        for n in range(3):
            m = msg(payload={"n": n}, conversationId=f"c{n}")
            ids.append(m.id)
            await p.bus.publish(m)
        await p.bus.transport.drain()
        assert p.bus.breaker.state() == {"apollo": "open"}
        assert "circuit open" in p.bus.dead_letters()[0]["error"]  # the third was not even attempted
        state["broken"] = False
        p.bus.breaker.success("apollo")
        await p.bus.redeliver(ids[0], "apollo")
        await p.bus.transport.drain()
        assert state["seen"] == 1

        async def slow(message):
            await asyncio.sleep(0.2)
        p.bus.register("apollo", slow)
        with pytest.raises(BudgetExceeded, match="backpressure"):
            for n in range(6):
                await p.bus.publish(msg(payload={"n": n}, conversationId="same"))
        await rt.close()
    run(go())


def test_unacknowledged_messages_survive_a_restart(tmp_path):
    from jarvis_core.db import Database

    async def go():
        db = Database(str(tmp_path / "jarvis.db"))
        rt, p = make(tmp_path, db=db)
        p.bus.unregister("apollo")
        m = msg(payload={"n": 7})
        await p.bus.publish(m)
        p.bus.transport._queues.clear()  # the process dies with the message still queued

        seen = []
        rt2, p2 = make(tmp_path, db=db)

        async def consumer(message):
            seen.append(message.payload["n"])
        p2.bus.register("apollo", consumer)
        assert await p2.bus.recover() >= 1
        await p2.bus.transport.drain()
        assert seen == [7]
    run(go())


# -- mission state ----------------------------------------------------------
def test_state_is_versioned_validated_and_replayable(tmp_path):
    rt, p = make(tmp_path)
    store = p.store
    mission = store.create({"intent": "x"}, actor=OPERATOR)
    mid = mission["missionId"]
    assert mission["version"] == 1 and mission["status"] == "created"
    v2 = store.update(mid, 1, lambda m: m.update(status="planning"), actor="zeus")
    assert v2["version"] == 2
    with pytest.raises(ConcurrencyConflict):  # a writer holding a stale version loses
        store.update(mid, 1, lambda m: m.update(stage="plan"), actor="athena")
    with pytest.raises(InvalidTransition):
        store.transition(mid, "completed", actor="zeus")
    assert store.get(mid)["version"] == 2  # a rejected change leaves nothing behind
    store.task(mid, "t1", "ready", actor="zeus", agent="apollo")
    store.task(mid, "t1", "running", actor="apollo")
    with pytest.raises(InvalidTransition):
        store.task(mid, "t1", "ready", actor="apollo")
    events = store.events(mid)
    assert [e["type"] for e in events][:3] == ["mission.created", "mission.planning", "state.changed"]
    assert [e["seq"] for e in events] == sorted(e["seq"] for e in events)
    assert all(e["correlationId"] == mission["correlationId"] for e in events)
    assert [e["type"] for e in store.events(mid, types=["task"])] == ["task.created", "task.ready", "task.running"]
    with pytest.raises(NotFound):
        store.get("mission_nope")


def test_subscriptions_are_filtered_not_broadcast(tmp_path):
    rt, p = make(tmp_path)
    store = p.store
    a, b = store.create({"intent": "a"}, actor=OPERATOR), store.create({"intent": "b"}, actor=OPERATOR)
    mine, tasks, apollo = [], [], []
    store.subscribe(mine.append, mission_id=a["missionId"])
    store.subscribe(tasks.append, types=["task.running"])
    close = store.subscribe(apollo.append, agent="apollo")
    for mission, agent in ((a, "apollo"), (b, "ares")):
        store.transition(mission["missionId"], "planning", actor="zeus")
        store.task(mission["missionId"], "t", "ready", actor="zeus", agent=agent)
        store.task(mission["missionId"], "t", "running", actor=agent)
    assert {e["missionId"] for e in mine} == {a["missionId"]}
    assert [e["type"] for e in tasks] == ["task.running", "task.running"]
    assert apollo and all("apollo" in (e["actor"], e["data"].get("agent")) for e in apollo)
    close()
    n = len(apollo)
    store.task(a["missionId"], "t", "completed", actor="apollo")
    assert len(apollo) == n
    # Mirrored to the observability bus under a prefix, so the dashboard stream sees them too.
    assert rt.obs.bus.history(types=["pantheon.task"])
