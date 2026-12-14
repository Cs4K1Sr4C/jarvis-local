import json

import pytest

import jarvis_llm.jarvis_llm as jarvis_llm
from jarvis_agents.runtime import JarvisRuntime, set_runtime
from jarvis_core.config import build_config
from jarvis_core.db import Database
from tests.conftest import run
from tests.support import ScriptedLLM


@pytest.fixture
def runtime_factory(tmp_path):
    created = []

    def factory(turns, **config):
        runtime = JarvisRuntime(build_config(dict(config, home=str(tmp_path))), llm=ScriptedLLM(turns), db=Database(":memory:"))
        set_runtime(runtime)
        created.append(runtime)
        return runtime

    yield factory
    set_runtime(None)


async def sentences(text, **kw):
    return [s async for s in jarvis_llm.chat_with_jarvis(text, **kw)]


def test_chat_yields_sentences_and_no_longer_drops_an_unterminated_tail(runtime_factory):
    runtime_factory(["Good evening, sir. It is 3.5 degrees outside... chilly. Shall I warm the car"])
    out = run(sentences("hello"))
    assert out == ["Good evening, sir.", "It is 3.5 degrees outside... chilly.", "Shall I warm the car"]


def test_history_uses_valid_roles_and_keeps_the_last_three_exchanges(runtime_factory):
    runtime = runtime_factory([f"Answer {i}." for i in range(5)])

    async def scenario():
        for i in range(5):
            await sentences(f"question {i}")

    run(scenario())
    sent = runtime.llm.calls[-1]["messages"]
    # Older turns may come back as one recalled-memory block; the verbatim window is unchanged.
    recalled = [m for m in sent if m["role"] == "system"]
    assert len(recalled) <= 1 and all(m["content"].startswith("[MEMORY]") for m in recalled)
    sent = [m for m in sent if m["role"] != "system"]
    assert {m["role"] for m in sent} == {"user", "assistant"}, "roles must be lowercase for the chat API"
    assert [m["content"] for m in sent] == ["question 1", "Answer 1.", "question 2", "Answer 2.",
                                           "question 3", "Answer 3.", "question 4"]
    assert jarvis_llm.conversation_history[-1] == {"role": "assistant", "content": "Answer 4."}


def test_tool_round_trip_through_the_public_entry_point(runtime_factory):
    runtime = runtime_factory([[("calculate", {"expression": "6 * 7"})], "That would be 42, sir."])
    events = []
    out = run(sentences("six times seven?", on_event=events.append))
    assert out == ["That would be 42, sir."]
    [result] = [e.data for e in events if e.type == "tool_result"]
    assert result["output"]["value"] == 42 and result["provenance"]["agent_id"] == "jarvis"
    # One trace covers the turn: turn → loop → llm/tool spans.
    [trace] = runtime.obs.traces.list_traces()
    assert trace["kind"] == "turn" and trace["span_count"] >= 5


def test_stop_current_turn_interrupts_a_running_tool(runtime_factory):
    import asyncio

    from jarvis_tools.contracts import ToolSpec

    runtime = runtime_factory([[("nap", {})], "never"])

    async def nap():
        await asyncio.sleep(5)

    runtime.registry.register(ToolSpec("nap", "Sleep."), nap)

    async def scenario():
        asyncio.get_running_loop().call_later(0.05, runtime.stop_current_turn)
        return [e async for e in runtime.respond("sleep")]

    events = run(scenario())
    assert events[-1].data["stop_reason"] == "stopped"
    assert runtime.stop_current_turn() is False


def test_legacy_helpers_still_work(runtime_factory):
    runtime_factory([])
    assert jarvis_llm.handle_sentence_endings("Dr. Banner is here. Next") == ("Dr. Banner is here.", "Next")
    assert jarvis_llm.handle_sentence_endings("Waiting for more") == (None, "Waiting for more")
    assert jarvis_llm.handle_sentence_endings("Ask Dr.") == (None, "Ask Dr.")  # may still be an abbreviation
    assert jarvis_llm.handle_sentence_endings("Pi is 3.14 exactly. Yes") == ("Pi is 3.14 exactly.", "Yes")
    assert jarvis_llm.detect_and_handle_tool_call("[get_user_info(user_id=7)]").startswith("User 7")
    assert jarvis_llm.detect_and_handle_tool_call("Just chatting.") is None
    assert jarvis_llm.MODEL_NAME == "jarvis:1b-new"


def test_ui_escaping_contract():
    # The UI bridge builds `displayLine(false, <json.dumps(message)>)`. Any text —
    # including quotes, backslashes and newlines — must stay inside the string literal.
    hostile = "\\'); alert(1); ('\n</script>"
    literal = json.dumps(hostile)
    assert json.loads(literal) == hostile
    assert "\n" not in literal and literal.startswith('"') and literal.endswith('"')


def test_runtime_wires_forge_and_mcp_with_least_privilege(runtime_factory, tmp_path):
    import sys

    from jarvis_agents.runtime import ASSISTANT, OPERATOR
    from tests.test_mcp import stdio_definition

    runtime = runtime_factory([[("mcp__toolbox__calculate", {"expression": "5 * 5"})], "Twenty-five, sir."])
    assert not runtime.permissions.is_admin(ASSISTANT) and runtime.permissions.is_admin(OPERATOR)
    offered = {s.name for s in runtime.engine.visible_tools(ASSISTANT)}
    assert "calculate" in offered and not any(n.startswith("forge_") for n in offered), \
        "the assistant cannot forge tools unless tools.allow_agent_forging is set"

    async def scenario():
        await runtime.start()
        runtime.mcp.create(stdio_definition(tmp_path), created_by=OPERATOR)
        await runtime.mcp.enable("toolbox", by=OPERATOR)
        out = await sentences("five squared?")
        await runtime.close()
        return out

    assert run(scenario()) == ["Twenty-five, sir."]
    assert "mcp__toolbox__calculate" in runtime.llm.calls[0]["tools"], "enabled MCP tools are offered to the assistant"
