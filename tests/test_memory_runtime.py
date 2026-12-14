"""Memory wired into the runtime: context, persistence, agent isolation."""

import asyncio

import pytest

from jarvis_agents.runtime import ASSISTANT, OPERATOR, JarvisRuntime
from jarvis_core.config import build_config
from jarvis_core.db import Database
from jarvis_tools.contracts import ToolCall
from tests.conftest import run
from tests.support import RoutedLLM, goal_of, tool_outputs


def make(tmp_path, route, *, db=None, **config):
    config.setdefault("tools", {}).setdefault("approval_mode", "auto")
    return JarvisRuntime(build_config(dict(config, home=str(tmp_path))), llm=RoutedLLM(route),
                         db=db or Database(":memory:"))


async def say(runtime, text, thread_id="main"):
    final = [e async for e in runtime.respond(text, thread_id=thread_id)][-1].data
    await runtime.context.flush()
    return final["text"]


def test_memory_survives_a_restart_and_is_recalled_into_the_prompt(tmp_path):
    path = str(tmp_path / "jarvis.db")
    first = make(tmp_path, lambda m, t: "Noted, sir.", db=Database(path))

    async def teach():
        await say(first, "Remember that my daughter's birthday is on the 14th of March.")
        for i in range(8):  # push the fact out of the three-turn verbatim window
            await say(first, f"What is {i} plus {i}?")
        await first.close()

    run(teach())
    seen = []
    second = make(tmp_path, lambda m, t: seen.append(list(m)) or "The 14th of March, sir.", db=Database(path))

    async def ask():
        answer = await say(second, "When is my daughter's birthday?")
        stats = second.memory.stats()
        await second.close()
        return answer, stats

    answer, stats = run(ask())
    system = [m["content"] for m in seen[0] if m["role"] == "system"]
    assert len(system) == 1 and system[0].startswith("[MEMORY]") and "14th of March" in system[0]
    assert stats["threads"] == 1
    # The verbatim window is still bounded: 3 exchanges + the new question.
    assert len([m for m in seen[0] if m["role"] != "system"]) == 7


def test_long_conversations_are_compacted_instead_of_growing_the_prompt(tmp_path):
    sizes = []

    def route(messages, tools):
        sizes.append(sum(len(m["content"]) for m in messages))
        return "Understood. " + "That is a sensible plan for the kitchen renovation budget. " * 3

    runtime = make(tmp_path, route)

    async def scenario():
        for i in range(30):
            await say(runtime, f"Point {i}: the renovation needs item number {i}, costing {100 + i} euros, please log it.")
        return runtime.memory.hierarchy("main")

    tree = run(scenario())
    assert tree["summaries"], "older turns must have been rolled into summaries"
    memory = runtime.config.memory  # compaction runs once compact_after_turns have left the window
    assert len(tree["recent"]) <= 2 * (memory.recent_turns + memory.compact_after_turns)
    # Prompt size plateaus rather than growing with the conversation.
    assert max(sizes[20:]) < 2.2 * max(sizes[5:10]), sizes
    assert any(e.type.startswith("memory.compact") for e in runtime.obs.bus.history())


def test_tool_results_are_remembered_with_provenance(tmp_path):
    def route(messages, tools):
        return "It is 42." if tool_outputs(messages) else [("calculate", {"expression": "6*7"})]

    runtime = make(tmp_path, route)

    async def scenario():
        await say(runtime, "six times seven?")
        return runtime.memory.hierarchy("main")

    tree = run(scenario())
    [digest] = [e for e in tree["recent"] if e["kind"] == "tool_result"]
    assert digest["content"].startswith("calculate(") and "42" in digest["content"]
    entry = runtime.memory.get_entry(digest["id"])
    assert entry["provenance"]["call_id"] and entry["provenance"]["trace_id"]


def test_agents_have_isolated_memory_and_teams_share_only_their_scope(tmp_path):
    runtime = make(tmp_path, lambda m, t: "x")

    async def scenario():
        spawn = lambda role, **kw: runtime.mesh.spawn(role, by=OPERATOR, **kw)  # noqa: E731
        a = spawn("researcher", name="a", group="alpha")
        b = spawn("researcher", name="b", group="alpha")
        c = spawn("researcher", name="c", group="beta")

        async def call(agent, tool, **args):
            result = await runtime.engine.execute(ToolCall(f"{agent.name}-{tool}-{len(args)}-{args.get('where', '')}", tool, args), agent.id)
            return result

        await runtime.memory.remember("The user's safe code is 9931.", scope="global", principal=ASSISTANT)
        assert (await call(a, "remember", content="Private note: vendor X is unreliable.")).ok
        assert (await call(a, "remember", content="Team finding: vendor Y delivers in 3 days.", where="team")).ok
        # Agents cannot write, or read, the user's global memory or another team's scope.
        denied = await call(a, "remember", content="overwrite global", where="global")
        assert denied.status == "denied" and "may not write" in denied.error["message"]

        def found(result):
            return [m["content"] for m in result.output["matches"]]

        mine = found(await call(a, "recall", query="vendor"))
        teammate = found(await call(b, "recall", query="vendor"))
        outsider = found(await call(c, "recall", query="vendor safe code"))
        assert len(mine) == 2
        assert teammate == ["Team finding: vendor Y delivers in 3 days."]
        assert outsider == []
        # Explicitly asking for someone else's scope fails loudly.
        with pytest.raises(Exception, match="may not read"):
            await runtime.memory.search("vendor", principal=c.id, scopes=[f"agent:{a.id}"])
        # After termination the grant is gone.
        runtime.mesh.terminate(b.id, by=OPERATOR)
        assert not runtime.memory.policy.can_read(b.id, "shared:alpha")

    run(scenario())


def test_ephemeral_agents_private_memory_is_deleted_with_them(tmp_path):
    def route(messages, tools):
        if goal_of(messages) == "root goal":
            return "ok" if tool_outputs(messages) else [("delegate_task", {"role": "researcher", "goal": "look around"})]
        return "done" if tool_outputs(messages) else [("remember", {"content": "scratch: intermediate guess 17"})]

    runtime = make(tmp_path, route, mesh={"assistant_can_delegate": True}, memory={"assistant_tools": True})

    async def scenario():
        await say(runtime, "root goal")
        child = [a for a in runtime.agents.all() if a.id != ASSISTANT][0]
        return child, runtime.memory.repository.list_scopes()

    child, scopes = run(scenario())
    stored = [i for i in runtime.engine.invocations() if i["call"]["name"] == "remember"]
    assert stored and stored[0]["status"] == "ok"
    assert f"agent:{child.id}" not in scopes


def test_assistant_is_not_offered_memory_tools_by_default_and_memory_can_be_disabled(tmp_path):
    seen = []
    runtime = make(tmp_path, lambda m, t: seen.append(t) or "hi")
    run(say(runtime, "hello"))
    assert not {"remember", "recall"} & set(seen[0])

    off = make(tmp_path, lambda m, t: "hi", memory={"enabled": False})
    assert off.memory is None and type(off.context).__name__ == "RecentTurnsContext"
    with pytest.raises(Exception, match="summarizer"):
        build_config({"memory": {"summarizer": "magic"}})
