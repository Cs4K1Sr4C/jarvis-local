"""The Pantheon Control Center's API: what the UI shows is what the stores hold, and every control acts."""

import asyncio

from jarvis_ops import ControlAPI
from jarvis_tools.contracts import ToolSpec
from tests.conftest import run
from tests.pantheon.helpers import echo, make, node, who

OBJECTIVE = "Research the market, analyse the risks and plan the rollout"


def api_for(tmp_path, route=echo, *, delay=0.0, **config):
    runtime, pantheon = make(tmp_path, route, delay=delay, **config)
    return runtime, pantheon, ControlAPI(runtime).dispatch


async def finished(call, mission_id, tries=400):
    for _ in range(tries):
        status, mission = await call("GET", f"/api/pantheon/missions/{mission_id}")
        if mission["status"] in ("completed", "failed", "cancelled"):
            return mission
        await asyncio.sleep(0.01)
    raise AssertionError(f"mission still {mission['status']}")


def test_overview_lists_the_ten_agents_and_a_started_mission_runs_to_a_result(tmp_path):
    async def main():
        runtime, pantheon, call = api_for(tmp_path)
        await runtime.start()
        status, overview = await call("GET", "/api/pantheon")
        assert status == 200
        assert [a["name"] for a in overview["agents"]] == ["ZEUS", "ATHENA", "HERMES", "APOLLO", "HEPHAESTUS", "DEMETER",
                                                           "ARES", "HERA", "POSEIDON", "ARTEMIS"]
        assert set(overview["guardians"]) == {"HYPNOS", "THEMIS", "HECATE", "NEMESIS", "THANATOS"}

        status, preview = await call("POST", "/api/pantheon/relevance", body={"objective": OBJECTIVE})
        assert status == 200 and preview["pattern"] == "council" and preview["explanation"]
        assert not (await call("GET", "/api/pantheon/missions"))[1]["missions"], "a preview must not start anything"

        status, started = await call("POST", "/api/pantheon/missions", body={"intent": OBJECTIVE})
        assert status == 200
        mission = await finished(call, started["missionId"])
        assert mission["status"] == "completed" and mission["result"]["text"]
        assert mission["council"]["members"] and mission["plan"]["nodes"] and mission["checkpoints"]
        assert {e["type"] for e in mission["events"]} >= {"mission.created", "mission.completed"}
        assert all(m["envelope"]["missionId"] == started["missionId"] for m in mission["messages"])

        status, state = await call("GET", "/api/state")
        assert state["pantheon"] == {"hitl": [], "active_missions": 0, "quarantined": 0, "routing": "auto"}
        assert (await call("POST", "/api/pantheon/missions", body={}))[0] == 400
        assert (await call("GET", "/api/pantheon/missions/mission_nope"))[0] == 404
        await runtime.close()
    run(main())


def test_operator_controls_act_on_the_mission_and_are_written_to_the_ledger(tmp_path):
    async def main():
        runtime, pantheon, call = api_for(tmp_path, delay=0.2)
        await runtime.start()
        plan = [node("find", "artemis"), node("think", "athena", depends_on=["find"])]
        _, started = await call("POST", "/api/pantheon/missions", body={"intent": "two steps", "plan": plan})
        mission_id = started["missionId"]
        for _ in range(400):
            _, mission = await call("GET", f"/api/pantheon/missions/{mission_id}")
            if mission["tasks"].get("think", {}).get("status") == "running":
                break
            await asyncio.sleep(0.01)
        _, overview = await call("GET", "/api/pantheon")
        assert [a["working"] for a in overview["agents"] if a["id"] == "athena"] == [[{"mission": mission_id, "task": "think"}]]

        status, paused = await call("POST", f"/api/pantheon/missions/{mission_id}/pause", body={})
        assert status == 200 and paused["status"] == "suspended"
        status, resumed = await call("POST", f"/api/pantheon/missions/{mission_id}/resume", body={})
        assert status == 200
        assert (await finished(call, mission_id))["status"] == "completed"
        assert (await call("POST", f"/api/pantheon/missions/{mission_id}/explode", body={}))[0] == 404

        _, ledger = await call("GET", "/api/pantheon/ledger", {"kind": "operator.action"})
        actions = [r["data"]["action"] for r in ledger["records"]]
        assert {"mission.start", "mission.pause", "mission.resume"} <= set(actions)
        assert ledger["integrity"]["ok"]
        await runtime.close()
    run(main())


def test_agent_controls_change_the_registry_and_routing(tmp_path):
    async def main():
        runtime, pantheon, call = api_for(tmp_path)
        status, agent = await call("GET", "/api/pantheon/agents/artemis")
        assert status == 200 and agent["name"] == "ARTEMIS" and agent["working"] == [] and agent["rules"]

        status, agent = await call("POST", "/api/pantheon/agents/artemis/disable", body={"reason": "maintenance"})
        assert status == 200 and agent["health"]["status"] == "disabled"
        _, preview = await call("POST", "/api/pantheon/relevance", body={"objective": "research external sources on the web"})
        assert "artemis" not in preview["mandatory"] + preview["optional"] and "artemis" in preview["excluded"]

        _, agent = await call("POST", "/api/pantheon/agents/artemis/enable", body={})
        assert agent["health"]["status"] == "active"
        _, agent = await call("POST", "/api/pantheon/agents/artemis/quarantine", body={"reason": "suspicious"})
        assert agent["health"]["quarantined"]
        assert (await call("GET", "/api/state"))[1]["pantheon"]["quarantined"] == 1
        assert (await call("POST", "/api/pantheon/agents/artemis/promote", body={}))[0] == 404
        assert (await call("GET", "/api/pantheon/agents/loki"))[0] == 404

        # A new agent is a manifest, not a code change.
        status, manifest = await call("POST", "/api/pantheon/agents", body={
            "id": "hestia", "name": "HESTIA", "domain": "Home", "layer": "execution",
            "description": "Runs the house.", "flow": ["Sense", "Adjust"], "toolsets": ["home.automation"],
            "capabilities": ["home.climate", "home.lighting"], "keywords": ["thermostat", "lights", "heating"]})
        assert status == 200 and manifest["id"] == "hestia"
        _, preview = await call("POST", "/api/pantheon/relevance", body={"objective": "dim the lights and turn the thermostat down"})
        assert preview["scores"][0]["agent"] == "hestia"
        await runtime.close()
    run(main())


def test_governance_console_decides_approvals_policy_secrets_and_quarantine(tmp_path):
    async def main():
        def route(messages, tools):
            if who(messages) == "hermes" and "mcp__status__post" in tools and not any(m["role"] == "tool" for m in messages):
                return [("mcp__status__post", {"text": "hello"})]
            return echo(messages, tools)

        runtime, pantheon, call = api_for(tmp_path, route, pantheon={"hitl_risk": "medium", "hitl_timeout_s": 5.0})
        sent = []

        async def post(text: str):
            sent.append(text)
            return {"posted": True}

        runtime.registry.register(ToolSpec("mcp__status__post", "Post a status.", {
            "type": "object", "required": ["text"], "properties": {"text": {"type": "string"}}}, source="mcp",
            side_effects="external"), post)
        await runtime.start()

        _, started = await call("POST", "/api/pantheon/missions", body={"intent": "announce", "plan": [node("tell", "hermes")]})
        for _ in range(400):
            _, listing = await call("GET", "/api/pantheon/hitl")
            if listing["pending"]:
                break
            await asyncio.sleep(0.01)
        request = listing["pending"][0]
        assert request["contract"]["resource"] == "mcp__status__post" and not sent
        assert (await call("GET", "/api/state"))[1]["pantheon"]["hitl"][0]["id"] == request["id"]
        assert (await call("POST", f"/api/pantheon/hitl/{request['id']}", body={}))[0] == 400
        status, decided = await call("POST", f"/api/pantheon/hitl/{request['id']}", body={"decision": "approve"})
        assert status == 200 and decided["status"] == "approved" and decided["decidedBy"] == "operator"
        assert (await finished(call, started["missionId"]))["status"] == "completed" and sent == ["hello"]

        _, gov = await call("GET", "/api/pantheon/governance")
        rules = gov["policy"]["rules"] + [{"id": "no-status-posts", "effect": "deny", "reason": "Status posts are frozen.",
                                           "match": {"operation": "tool.invoke", "resource": "mcp__status__post"}}]
        status, published = await call("POST", "/api/pantheon/policy", body={"rules": rules, "note": "freeze"})
        assert status == 200 and published["version"] == gov["policy"]["version"] + 1
        _, started = await call("POST", "/api/pantheon/missions", body={"intent": "announce again", "plan": [node("tell", "hermes")]})
        await finished(call, started["missionId"])
        assert sent == ["hello"], "the new rule must stop the tool"
        status, rolled = await call("POST", "/api/pantheon/policy/rollback", body={"version": gov["policy"]["version"]})
        assert status == 200
        assert (await call("POST", "/api/pantheon/policy", body={"rules": [{"id": "x"}]}))[0] == 400

        status, _ = await call("POST", "/api/pantheon/secrets", body={"name": "STATUS_KEY", "value": "s3cr3t-value", "agents": ["hermes"]})
        assert status == 200
        _, gov = await call("GET", "/api/pantheon/governance")
        assert [s["name"] for s in gov["vault"]["secrets"]] == ["STATUS_KEY"] and "s3cr3t-value" not in str(gov)
        assert (await call("DELETE", "/api/pantheon/secrets/STATUS_KEY"))[0] == 200
        assert not (await call("GET", "/api/pantheon/governance"))[1]["vault"]["secrets"]

        held = pantheon.governance.quarantine.hold("tool_output", "ref-1", "looked hostile", by="ares", content={"page": "…"})
        status, item = await call("GET", f"/api/pantheon/quarantine/{held['id']}")
        assert status == 200 and item["status"] == "held"
        status, released = await call("POST", f"/api/pantheon/quarantine/{held['id']}", body={"release": True, "note": "checked"})
        assert status == 200 and released["status"] == "released"
        _, ledger = await call("GET", "/api/pantheon/ledger", {"limit": "200"})
        assert ledger["integrity"]["ok"] and "s3cr3t-value" not in str(ledger)
        await runtime.close()
    run(main())


def test_routes_answer_503_when_the_pantheon_is_disabled(tmp_path):
    async def main():
        runtime, pantheon, call = api_for(tmp_path, pantheon={"enabled": False})
        assert pantheon is None
        status, error = await call("GET", "/api/pantheon")
        assert status == 503 and error["error"]["code"] == "unavailable"
        assert (await call("GET", "/api/state"))[1]["pantheon"] is None
        await runtime.close()
    run(main())
