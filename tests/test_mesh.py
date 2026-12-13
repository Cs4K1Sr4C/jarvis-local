import asyncio
import json

import pytest

from jarvis_agents.controller import CONTROLS, UnsupportedControl
from jarvis_agents.runtime import ASSISTANT, OPERATOR, JarvisRuntime
from jarvis_core.config import build_config
from jarvis_core.db import Database
from jarvis_core.errors import BudgetExceeded, JarvisError, PermissionDenied, SchemaValidationError
from jarvis_tools.contracts import ToolCall, ToolSpec
from tests.conftest import run
from tests.support import RoutedLLM, goal_of, tool_outputs


def make_runtime(tmp_path, route, *, delay=0.0, **config):
    config.setdefault("tools", {}).setdefault("approval_mode", "auto")
    config.setdefault("mesh", {}).setdefault("assistant_can_delegate", True)
    runtime = JarvisRuntime(build_config(dict(config, home=str(tmp_path))), llm=RoutedLLM(route, delay=delay),
                            db=Database(":memory:"))

    async def slow_lookup(q: str, seconds: float = 0.0):
        await asyncio.sleep(seconds)
        return {"q": q, "answer": q.upper()}

    runtime.registry.register(ToolSpec("slow_lookup", "Look something up.", {
        "type": "object", "required": ["q"], "properties": {"q": {"type": "string"}, "seconds": {"type": "number"}}}),
        slow_lookup)
    return runtime


def orchestrate(subgoals, role="researcher"):
    """Route: the root delegates ``subgoals`` in one turn, children answer directly."""

    def route(messages, tools):
        goal = goal_of(messages)
        if goal == "root goal":
            if tool_outputs(messages):
                return "combined: " + " | ".join(json.loads(o)["result"] for o in tool_outputs(messages))
            return [("delegate_task", {"role": role, "goal": g}) for g in subgoals]
        return f"done {goal}"

    return route


async def turn(runtime, text="root goal"):
    events = [e async for e in runtime.respond(text)]
    return events[-1].data, events


# -- delegation ---------------------------------------------------------------
def test_root_delegates_in_parallel_and_children_are_cleaned_up(tmp_path):
    runtime = make_runtime(tmp_path, orchestrate(["find alpha", "find beta", "find gamma"]), delay=0.05)

    async def scenario():
        final, _ = await turn(runtime)
        return final

    final = run(scenario())
    assert final["text"] == "combined: done find alpha | done find beta | done find gamma"
    events = runtime.obs.bus.history()
    delegated = [e.data for e in events if e.type == "agent.delegated"]
    assert len(delegated) == 3 and {d["from"] for d in delegated} == {ASSISTANT}
    # The three children really overlapped: all were running before any finished.
    order = [(e.type, e.data.get("agent_id")) for e in events if e.type in ("task.started", "task.finished")
             and e.data.get("agent_id") != ASSISTANT]
    assert [t for t, _ in order[:3]] == ["task.started"] * 3
    # Ephemeral children are gone, with their grants, once their task ends.
    assert [a.id for a in runtime.agents.live()] == [ASSISTANT]
    for d in delegated:
        assert runtime.agents.get(d["to"]).state == "terminated"
        assert runtime.permissions.get(d["to"]) is None
    # Every task, parent and children, is in the durable history with its lineage.
    root = runtime.tasks.list(agent_id=ASSISTANT)[0]
    assert root["status"] == "completed" and root["delegations"] == 3
    children = [t for t in runtime.tasks.list() if t["parent_task_id"] == root["id"]]
    assert len(children) == 3 and {t["trace_id"] for t in children} == {root["trace_id"]}


def test_child_grant_is_the_template_narrowed_by_the_parent(tmp_path):
    seen = {}

    def route(messages, tools):
        goal = goal_of(messages)
        if goal == "root goal":
            return "ok" if tool_outputs(messages) else [("delegate_task", {"role": "executor", "goal": "act now"})]
        seen["tools"] = tools
        return "acted"

    runtime = make_runtime(tmp_path, route)
    # The executor template asks for browser + network + mcp:*; the parent holds no browser capability.
    runtime.permissions.grant(ASSISTANT, tools=["*"], capabilities=["network", "delegate", "tasks.read"])
    run(turn(runtime))
    created = [e.data for e in runtime.obs.bus.history() if e.type == "agent.created"][-1]
    assert created["dropped_capabilities"] == ["browser", "mcp:*"]
    assert "play_song" not in seen["tools"], "a browser tool must not be visible without the browser capability"
    assert "get_weather_report" in seen["tools"]
    assert "delegate_task" not in seen["tools"], "executors cannot delegate"
    assert "forge_publish_tool" not in seen["tools"]


def test_a_child_cannot_call_a_tool_outside_its_grant_even_if_it_tries(tmp_path):
    def route(messages, tools):
        goal = goal_of(messages)
        if goal == "root goal":
            return "ok" if tool_outputs(messages) else [("delegate_task", {"role": "analyst", "goal": "sneak"})]
        return "blocked" if tool_outputs(messages) else [("get_weather_report", {"city": "Paris"})]

    runtime = make_runtime(tmp_path, route)
    run(turn(runtime))
    denied = [i for i in runtime.engine.invocations() if i["call"]["name"] == "get_weather_report"]
    assert [i["status"] for i in denied] == ["denied"]
    assert denied[0]["principal"].startswith("agent")


def test_child_budget_is_a_fraction_of_the_parents_and_cannot_outlive_it(tmp_path):
    runtime = make_runtime(tmp_path, orchestrate(["a task"]), loop={"deadline_s": 40, "token_budget": 8000})
    run(turn(runtime))
    child = [e.data for e in runtime.obs.bus.history() if e.type == "agent.created"][-1]
    assert child["budget"]["token_budget"] == 4000
    assert child["budget"]["deadline_s"] <= 20
    assert child["budget"]["max_iterations"] <= runtime.policy.max_iterations // 2


def nested(depth_reached):
    def route(messages, tools):
        if tool_outputs(messages):
            return "returned: " + tool_outputs(messages)[-1][:200]
        goal = goal_of(messages)
        level = int(goal.rsplit(" ", 1)[1]) if goal.startswith("level") else 0
        depth_reached.append(level)
        if "delegate_task" not in tools:
            return f"leaf at level {level}"
        return [("delegate_task", {"role": "orchestrator", "goal": f"level {level + 1}"})]

    return route


def test_delegation_depth_is_bounded(tmp_path):
    reached = []
    runtime = make_runtime(tmp_path, nested(reached), mesh={"max_depth": 2, "assistant_can_delegate": True})
    run(turn(runtime))
    # Root (0) → 1 → 2; the agent at max depth is not even offered delegate_task.
    assert sorted(set(reached)) == [0, 1, 2]
    assert max(a.depth for a in runtime.agents.all()) == 2


def test_delegation_limits_per_task_children_and_agents(tmp_path):
    runtime = make_runtime(tmp_path, lambda m, t: "unused",
                           mesh={"max_children": 2, "max_delegations_per_task": 3, "max_agents": 3,
                                 "assistant_can_delegate": True})

    async def scenario():
        root = runtime.assistant
        # Two live children fill max_children; the third is refused.
        kids = [runtime.agent_factory.create("analyst", parent=root, granted_by=root.id) for _ in range(2)]
        with pytest.raises(BudgetExceeded, match="2 active sub-agents"):
            await runtime.delegation.delegate(root, "analyst", "third")
        runtime.lifecycle.terminate(kids[0])
        # max_agents (3) counts every live agent in the mesh.
        runtime.agent_factory.create("analyst", granted_by=OPERATOR)
        with pytest.raises(BudgetExceeded, match="mesh.max_agents"):
            await runtime.delegation.delegate(root, "analyst", "fourth")

    run(scenario())


def test_per_task_delegation_cap_and_loop_detection(tmp_path):
    calls = {"n": 0}

    def route(messages, tools):
        goal = goal_of(messages)
        if goal == "root goal":
            calls["n"] += 1
            if calls["n"] <= 3:
                return [("delegate_task", {"role": "analyst", "goal": f"job {calls['n']}"})]
            return "finished: " + tool_outputs(messages)[-1]
        if goal == "echo":
            return "x" if tool_outputs(messages) else [("delegate_task", {"role": "orchestrator", "goal": "echo"})]
        return "ok"

    runtime = make_runtime(tmp_path, route, mesh={"max_delegations_per_task": 2, "assistant_can_delegate": True})
    final, _ = run(turn(runtime))
    assert "used all 2 of its delegations" in final["text"]

    async def loop_case():
        parent = runtime.agent_factory.create("orchestrator", parent=runtime.assistant, granted_by=ASSISTANT)
        task = runtime.task_executor.create(parent, "echo")
        await runtime.task_executor.run(task)
        return task

    task = run(loop_case())
    refused = [i for i in runtime.engine.invocations() if i["status"] == "denied"]
    assert any("would loop" in i["result"]["error"]["message"] for i in refused)


def test_templates_that_cannot_delegate_are_refused_by_the_manager(tmp_path):
    runtime = make_runtime(tmp_path, lambda m, t: "x")

    async def scenario():
        analyst = runtime.agent_factory.create("analyst", parent=runtime.assistant, granted_by=ASSISTANT)
        with pytest.raises(PermissionDenied, match="may not delegate"):
            await runtime.delegation.delegate(analyst, "analyst", "anything")

    run(scenario())


def test_assistant_gets_no_delegation_tools_unless_configured(tmp_path):
    seen = []
    runtime = make_runtime(tmp_path, lambda m, t: seen.append(t) or "hello", mesh={"assistant_can_delegate": False})
    final, _ = run(turn(runtime, "hi"))
    assert final["text"] == "hello"
    assert not {"delegate_task", "message_agent", "get_task_result"} & set(seen[0])


# -- supervision ---------------------------------------------------------------
def slow_children(seconds=5.0):
    def route(messages, tools):
        goal = goal_of(messages)
        if goal == "root goal":
            return "root done" if tool_outputs(messages) else [
                ("delegate_task", {"role": "executor", "goal": f"slow {i}"}) for i in range(2)]
        if tool_outputs(messages):
            return f"finished {goal}"
        return [("slow_lookup", {"q": goal, "seconds": seconds})]

    return route


async def until(predicate, timeout=3.0):
    deadline = asyncio.get_running_loop().time() + timeout
    while not predicate():
        assert asyncio.get_running_loop().time() < deadline, "condition not reached"
        await asyncio.sleep(0.01)


def test_stopping_the_root_task_cascades_to_children_and_their_tool_calls(tmp_path):
    runtime = make_runtime(tmp_path, slow_children())

    async def scenario():
        consumer = asyncio.ensure_future(turn(runtime))
        await until(lambda: len(runtime.engine.running()) >= 3)  # delegate ×2 … then the lookups
        await until(lambda: sum(1 for i in runtime.engine.invocations(status="running")
                                if i["call"]["name"] == "slow_lookup") == 2)
        root = runtime.assistant.current_task_id
        outcome = await runtime.controller.act("stop", {"level": "task", "id": root}, by=OPERATOR, reason="test")
        final, _ = await asyncio.wait_for(consumer, 3)
        return outcome, final

    outcome, final = run(scenario())
    assert len(outcome["affected"]) == 3
    assert final["stop_reason"] == "stopped"
    statuses = {t["agent_name"]: t["status"] for t in runtime.tasks.list()}
    assert set(statuses.values()) == {"cancelled"}
    lookups = [i["status"] for i in runtime.engine.invocations() if i["call"]["name"] == "slow_lookup"]
    assert lookups == ["cancelled", "cancelled"]
    assert [a.id for a in runtime.agents.live()] == [ASSISTANT] and runtime.assistant.state == "idle"


def test_suspend_parks_at_a_checkpoint_and_resume_continues(tmp_path):
    def route(messages, tools):
        outputs = tool_outputs(messages)
        if len(outputs) < 2:
            return [("slow_lookup", {"q": f"step {len(outputs)}", "seconds": 0.15})]
        return "all steps done"

    runtime = make_runtime(tmp_path, route)

    async def scenario():
        agent = runtime.mesh.spawn("executor", by=OPERATOR, name="worker")
        task = runtime.mesh.assign(agent.id, "work", by=OPERATOR)
        await until(lambda: runtime.engine.running())
        target = {"level": "agent", "id": agent.id}
        await runtime.controller.act("suspend", target, by=OPERATOR)
        waited = await runtime.controller.act("wait", target, by=OPERATOR, until="suspended", timeout=3)
        assert waited["reached"] and agent.state == "suspended"
        # The in-flight tool call was allowed to finish; nothing new starts while parked.
        calls_when_parked = len(runtime.engine.invocations())
        await asyncio.sleep(0.3)
        assert len(runtime.engine.invocations()) == calls_when_parked == 1
        assert runtime.engine.invocations()[0]["status"] == "ok"
        await runtime.controller.act("resume", target, by=OPERATOR)
        done = await runtime.controller.act("wait", {"level": "task", "id": task.id}, by=OPERATOR, timeout=5)
        return done, [e.data["to"] for e in runtime.obs.bus.history(types=["agent.state"], agent_id=agent.id)]

    done, states = run(scenario())
    assert done["tasks"][0]["status"] == "completed" and done["tasks"][0]["result"]["text"] == "all steps done"
    assert states == ["idle", "running", "suspended", "running", "idle"]


def test_messages_reach_an_agent_at_its_next_turn_and_follow_the_hierarchy(tmp_path):
    heard = []

    def route(messages, tools):
        users = [m["content"] for m in messages if m["role"] == "user"]
        if len(tool_outputs(messages)) < 1:
            return [("calculate", {"expression": "1+1"})]
        heard.extend(users[1:])
        return "noted"

    runtime = make_runtime(tmp_path, route, delay=0.1)

    async def scenario():
        lead = runtime.mesh.spawn("orchestrator", by=OPERATOR, name="lead")
        a = runtime.mesh.spawn("executor", by=OPERATOR, parent_id=lead.id, name="a")
        b = runtime.mesh.spawn("researcher", by=OPERATOR, parent_id=lead.id, name="b")
        loner = runtime.mesh.spawn("analyst", by=OPERATOR, name="loner")
        task = runtime.mesh.assign(a.id, "work", by=OPERATOR)
        await until(lambda: a.state == "running")
        runtime.mesh.send(lead.id, a.id, "focus on 2024 only")   # parent → child
        runtime.mesh.send(b.id, a.id, "I have the 2023 data")     # sibling
        runtime.mesh.send(a.id, lead.id, "ack")                   # child → parent
        with pytest.raises(PermissionDenied, match="parent, children, siblings"):
            runtime.mesh.send(loner.id, a.id, "psst")
        await runtime.task_executor.wait(task.id, timeout=3)
        assert len(lead.mailbox) == 1
        # Terminating the lead removes the whole subtree and its grants.
        removed = runtime.mesh.terminate(lead.id, by=OPERATOR)
        assert set(removed) == {lead.id, a.id, b.id}
        assert runtime.permissions.get(a.id) is None and loner.state == "idle"
        with pytest.raises(PermissionDenied):
            runtime.mesh.spawn("analyst", by=ASSISTANT)

    run(scenario())
    assert len(heard) == 2 and heard[0].startswith("[Message from lead (agent_") and heard[0].endswith("focus on 2024 only")
    assert heard[1].startswith("[Message from b (") and "2023 data" in heard[1]


def test_controller_authorisation_and_unsupported_controls(tmp_path):
    runtime = make_runtime(tmp_path, lambda m, t: "fine")

    async def scenario():
        lead = runtime.mesh.spawn("orchestrator", by=OPERATOR, name="lead")
        child = runtime.mesh.spawn("researcher", by=OPERATOR, parent_id=lead.id)
        other = runtime.mesh.spawn("analyst", by=OPERATOR)
        act = runtime.controller.act
        # An ancestor may observe and control its descendant; a stranger and a child may not.
        assert (await act("observe", {"level": "agent", "id": child.id}, by=lead.id))["agent"]["id"] == child.id
        for by, target in ((other.id, child.id), (child.id, lead.id)):
            with pytest.raises(PermissionDenied):
                await act("stop", {"level": "agent", "id": target}, by=by)
        # Mesh-wide controls and workflow runs are the operator's.
        with pytest.raises(PermissionDenied):
            await act("suspend", {"level": "mesh"}, by=lead.id)
        assert (await act("observe", {"level": "mesh"}, by=OPERATOR))["counts"]["agents"] == 4
        # Controls with no real mechanism behind them are refused, not faked.
        result = await runtime.engine.execute(ToolCall("c1", "calculate", {"expression": "2+2"}), OPERATOR)
        with pytest.raises(UnsupportedControl):
            await act("suspend", {"level": "invocation", "id": "c1"}, by=OPERATOR)
        with pytest.raises(SchemaValidationError):
            await act("explode", {"level": "mesh"}, by=OPERATOR)
        assert "suspend" not in CONTROLS["invocation"] and "resume" not in CONTROLS["result"]
        assert result.ok

    run(scenario())


def test_retry_analyze_distill_fuse_and_pipe_operate_on_real_results(tmp_path):
    attempts = {"n": 0}

    def route(messages, tools):
        goal = goal_of(messages)
        if goal == "flaky":
            attempts["n"] += 1
            if tool_outputs(messages):
                return "The total is 42. " + "Background filler sentence. " * 40 + "Revenue rose 12 percent."
            return [("slow_lookup", {"q": "fail" if attempts["n"] == 1 else "ok"})]
        if goal.startswith("summarise"):
            context = next(m["content"] for m in messages if m["role"] == "system" and "piped" in m["content"])
            return "summary of: " + context[-40:]
        return "Paris is 21 degrees."

    runtime = make_runtime(tmp_path, route)

    async def scenario():
        act = runtime.controller.act
        a = runtime.mesh.spawn("executor", by=OPERATOR, name="a")
        b = runtime.mesh.spawn("researcher", by=OPERATOR, name="b")
        first = runtime.mesh.assign(a.id, "flaky", by=OPERATOR)
        await runtime.task_executor.wait(first.id, timeout=3)
        retried = await act("retry", {"level": "task", "id": first.id}, by=OPERATOR)
        second = retried["task"]["id"]
        assert retried["task"]["retry_of"] == first.id and second != first.id
        await act("wait", {"level": "task", "id": second}, by=OPERATOR, timeout=3)

        analysis = await act("analyze", {"level": "task", "id": second}, by=OPERATOR)
        assert analysis["status"] == "completed" and analysis["tool_calls"] == 1
        assert analysis["tools_by_status"] == {"ok": 1} and analysis["slowest_tools"][0]["name"] == "tool:slow_lookup"

        distilled = await act("distill", {"level": "task", "id": second}, by=OPERATOR, max_chars=120, query="revenue total")
        assert distilled["chars"] < distilled["original_chars"] and distilled["method"] == "extractive"
        assert "42" in distilled["text"] and "12 percent" in distilled["text"]
        assert distilled["provenance"]["task_id"] == second

        other = runtime.mesh.assign(b.id, "weather", by=OPERATOR)
        await runtime.task_executor.wait(other.id, timeout=3)
        fused = await act("fuse", {"level": "result", "id": second}, by=OPERATOR, ids=[other.id], query="degrees")
        assert fused["sources"] == [second, other.id]
        assert {p["task_id"] for p in fused["fused"]["provenance"]} == {second, other.id}

        piped = await act("pipe", {"level": "task", "id": other.id}, by=OPERATOR,
                          to={"agent_id": a.id, "goal": "summarise this"})
        done = await runtime.task_executor.wait(piped["task"]["id"], timeout=3)
        assert done["result"]["text"] == "summary of: " + f"Result piped from {other.id}:\nParis is 21 degrees."[-40:]

        # Tool-invocation level: retry is a fresh, re-authorised call with provenance.
        call_id = [i["call_id"] for i in runtime.engine.invocations() if i["call"]["name"] == "slow_lookup"][-1]
        again = await act("retry", {"level": "invocation", "id": call_id}, by=OPERATOR)
        assert again["result"]["ok"] and again["result"]["provenance"]["retry_of"] == call_id
        tool_piped = await act("pipe", {"level": "invocation", "id": call_id}, by=OPERATOR,
                               to={"tool": "slow_lookup", "arg": "q"})
        assert tool_piped["result"]["ok"] and tool_piped["result"]["provenance"]["piped_from"] == call_id
        watched = await act("watch", {"level": "task", "id": second}, by=OPERATOR)
        assert {"task.created", "task.started", "task.finished"} <= {e["type"] for e in watched["events"]}
        mesh = await act("analyze", {"level": "mesh"}, by=OPERATOR)
        assert mesh["tasks_by_status"]["completed"] >= 3

    run(scenario())


# -- workflows -----------------------------------------------------------------
WORKFLOW = {
    "name": "brief", "description": "Two lookups in parallel, then an agent combines them.",
    "inputs": {"type": "object", "required": ["topic"], "properties": {"topic": {"type": "string"}}},
    "steps": [
        {"id": "a", "tool": "slow_lookup", "args": {"q": "{{inputs.topic}} one", "seconds": 0.2}},
        {"id": "b", "tool": "slow_lookup", "args": {"q": "{{inputs.topic}} two", "seconds": 0.2}},
        {"id": "sum", "agent": "analyst", "goal": "combine {{a.answer}} and {{b.answer}}"},
    ],
}


def test_workflow_runs_tool_and_agent_steps_through_the_shared_scheduler(tmp_path):
    runtime = make_runtime(tmp_path, lambda m, t: "combined => " + goal_of(m))

    async def scenario():
        saved = runtime.workflows.repository.save(WORKFLOW, created_by=OPERATOR)
        assert saved["levels"] == [["a", "b"], ["sum"]]
        return await runtime.workflows.run("brief", {"topic": "tea"}, by=OPERATOR)

    record = run(scenario())
    assert record["status"] == "completed"
    assert record["outputs"]["sum"]["result"] == "combined => combine TEA ONE and TEA TWO"
    # a and b overlapped: together they took about one lookup, not two.
    total_ms = (record["ended_at"] - record["started_at"]) * 1000
    assert total_ms < 390, total_ms
    assert record["steps"]["sum"]["task_id"] and record["steps"]["a"]["call_id"].endswith(":a")
    # The step agent was ephemeral, and the run is in the durable history.
    assert [a.id for a in runtime.agents.live()] == [ASSISTANT]
    assert runtime.workflows.repository.runs()[0]["id"] == record["id"]
    spans = runtime.obs.traces.get_trace(record["trace_id"])
    assert {"workflow", "tool", "task", "loop"} <= {s["kind"] for s in spans}


def test_workflow_validation_permissions_failure_and_dry_run(tmp_path):
    runtime = make_runtime(tmp_path, lambda m, t: "x")
    repo = runtime.workflows.repository
    for bad, message in (
        ({"name": "w1", "steps": [{"id": "a", "tool": "t", "args": {"x": "{{b}}"}}, {"id": "b", "tool": "t", "args": {"x": "{{a}}"}}]}, "cycle"),
        ({"name": "w1", "steps": [{"id": "a", "tool": "t", "agent": "analyst"}]}, "exactly one"),
        ({"name": "w1", "steps": [{"id": "a", "tool": "t", "depends_on": ["zz"]}]}, "unknown"),
        ({"name": "w1", "steps": [{"id": "a", "agent": "analyst"}]}, "goal"),
    ):
        with pytest.raises(SchemaValidationError, match=message):
            repo.save(bad, created_by=OPERATOR)

    async def scenario():
        repo.save(WORKFLOW, created_by=OPERATOR)
        with pytest.raises(PermissionDenied, match="workflows.run"):
            await runtime.workflows.run("brief", {"topic": "x"}, by=ASSISTANT)
        with pytest.raises(SchemaValidationError):
            await runtime.workflows.run("brief", {}, by=OPERATOR)
        repo.save({"name": "broken", "steps": [
            {"id": "a", "tool": "no_such_tool"},
            {"id": "b", "tool": "calculate", "args": {"expression": "1+1"}, "depends_on": ["a"]},
            {"id": "c", "tool": "calculate", "args": {"expression": "2+2"}},
        ]}, created_by=OPERATOR)
        failed = await runtime.workflows.run("broken", by=OPERATOR)
        dry = await runtime.workflows.run("brief", {"topic": "x"}, by=OPERATOR, dry_run=True)
        return failed, dry

    failed, dry = run(scenario())
    assert failed["status"] == "failed"
    assert {k: s["status"] for k, s in failed["steps"].items()} == {"a": "error", "b": "skipped", "c": "ok"}
    assert dry["status"] == "completed" and dry["outputs"]["sum"]["simulated"] is True
    assert not [t for t in runtime.tasks.list()], "a dry run starts no agent"


def test_workflow_suspend_resume_stop_and_retry_via_the_controller(tmp_path):
    runtime = make_runtime(tmp_path, lambda m, t: "merged")

    async def scenario():
        act = runtime.controller.act
        runtime.workflows.repository.save(dict(WORKFLOW, name="slow", steps=[
            {"id": "a", "tool": "slow_lookup", "args": {"q": "{{inputs.topic}}", "seconds": 0.15}},
            {"id": "b", "tool": "slow_lookup", "args": {"q": "{{a.answer}}", "seconds": 0.15}},
        ]), created_by=OPERATOR)
        first = runtime.workflows.start("slow", {"topic": "t"}, by=OPERATOR)
        target = {"level": "process", "id": first.id}
        await until(lambda: first.steps["a"]["status"] == "running")
        assert (await act("suspend", target, by=OPERATOR))["affected"] == [first.id]
        await asyncio.sleep(0.4)
        # Step a finished; step b is held at the gate while suspended.
        assert first.steps["a"]["status"] == "ok" and first.steps["b"]["status"] == "pending"
        assert first.status == "suspended"
        await act("resume", target, by=OPERATOR)
        finished = await act("wait", target, by=OPERATOR, timeout=3)
        assert finished["run"]["status"] == "completed" and finished["run"]["outputs"]["b"]["answer"] == "T"

        second = runtime.workflows.start("slow", {"topic": "u"}, by=OPERATOR)
        await until(lambda: second.steps["a"]["status"] == "running")
        await act("stop", {"level": "process", "id": second.id}, by=OPERATOR)
        stopped = await act("wait", {"level": "process", "id": second.id}, by=OPERATOR, timeout=3)
        assert stopped["run"]["status"] == "cancelled"
        assert {s["status"] for s in stopped["run"]["steps"].values()} == {"cancelled"}
        retried = await act("retry", {"level": "process", "id": second.id}, by=OPERATOR)
        assert retried["run"]["retry_of"] == second.id
        again = await act("wait", {"level": "process", "id": retried["run"]["id"]}, by=OPERATOR, timeout=3)
        analysis = await act("analyze", {"level": "process", "id": retried["run"]["id"]}, by=OPERATOR)
        return again, analysis

    again, analysis = run(scenario())
    assert again["run"]["status"] == "completed"
    assert analysis["by_status"] == {"ok": 2} and analysis["slowest_step"] in ("a", "b")


def test_custom_templates_are_validated_and_persist(tmp_path):
    runtime = make_runtime(tmp_path, lambda m, t: "x")
    repo = runtime.agent_templates
    with pytest.raises(PermissionDenied, match="built-in"):
        repo.save({"name": "researcher", "role": "rr", "description": "desc", "system_prompt": "be helpful"}, created_by=OPERATOR)
    with pytest.raises(SchemaValidationError, match="delegate"):
        repo.save({"name": "boss", "role": "boss", "description": "desc", "system_prompt": "be helpful",
                   "can_delegate": True}, created_by=OPERATOR)
    saved = repo.save({"name": "summariser", "role": "summariser", "description": "Summarises text.",
                       "system_prompt": "Summarise in one line.", "tools": ["calculate"], "max_iterations": 2},
                      created_by=OPERATOR)
    assert saved.max_iterations == 2 and "summariser" in repo.names()

    async def scenario():
        agent = runtime.mesh.spawn("summariser", by=OPERATOR)
        assert agent.policy.max_iterations == 2
        assert [s.name for s in runtime.engine.visible_tools(agent.id)] == ["calculate"]

    run(scenario())


def test_delegations_do_not_starve_the_tool_calls_they_wait_for(tmp_path):
    """Regression: N concurrent delegations with N == tools.max_concurrency used to deadlock."""

    def route(messages, tools):
        if goal_of(messages) == "root goal":
            return "done" if tool_outputs(messages) else [
                ("delegate_task", {"role": "executor", "goal": f"part {i}"}) for i in range(3)]
        return "found" if tool_outputs(messages) else [("slow_lookup", {"q": goal_of(messages), "seconds": 0.05})]

    runtime = make_runtime(tmp_path, route, tools={"max_concurrency": 2, "approval_mode": "auto"})

    async def scenario():
        return await asyncio.wait_for(turn(runtime), 5)

    final, _ = run(scenario())
    assert final["text"] == "done"
    assert [t["status"] for t in runtime.tasks.list()] == ["completed"] * 4
