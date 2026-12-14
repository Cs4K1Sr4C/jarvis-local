import asyncio
import time

from jarvis_agents.control import ExecutionControl
from jarvis_agents.llm import parse_bracket_calls, to_bracket_messages, bracket_tool_prompt, extract_json
from jarvis_agents.loop import AgentLoop, LoopPolicy
from jarvis_tools.contracts import ToolSpec
from tests.conftest import run
from tests.support import ScriptedLLM, build_engine

Q = {"type": "object", "properties": {"q": {"type": "string"}, "seconds": {"type": "number"}}, "required": ["q"]}


def make(turns, *, policy=None, protocol="native", mode="auto"):
    engine = build_engine(mode=mode)
    calls = []

    async def lookup(q: str, seconds: float = 0.0):
        calls.append(q)
        await asyncio.sleep(seconds)
        if q == "fail":
            raise RuntimeError("backend down")
        return {"q": q, "answer": q.upper()}

    engine.registry.register(ToolSpec("lookup", "Look something up.", Q), lookup)
    llm = ScriptedLLM(turns, protocol=protocol)
    return AgentLoop(llm, engine, engine.obs), llm, engine, calls, policy or LoopPolicy()


async def drive(loop, policy, *, control=None, messages=None, on_event=None):
    messages = messages if messages is not None else [{"role": "user", "content": "do it"}]
    events = []
    async for event in loop.run(messages, principal="tester", model="m", policy=policy, control=control):
        events.append(event)
        if on_event:
            await on_event(event)
    return events, messages


def final(events):
    assert events[-1].type == "final" and sum(e.type == "final" for e in events) == 1
    return events[-1].data


def text(events):
    return "".join(e.data["delta"] for e in events if e.type == "text")


def test_direct_answer_streams_text():
    loop, llm, *_, policy = make(["Good evening, sir."])
    events, messages = run(drive(loop, policy))
    assert text(events) == "Good evening, sir." and final(events)["stop_reason"] == "completed"
    assert sum(e.type == "text" for e in events) > 1, "text must stream incrementally"
    assert messages[-1] == {"role": "assistant", "content": "Good evening, sir."}


def test_react_runs_tool_calls_in_parallel_and_feeds_results_back():
    loop, llm, engine, calls, policy = make([
        [("lookup", {"q": "a", "seconds": 0.1}), ("lookup", {"q": "b", "seconds": 0.1})],
        "Both found.",
    ])
    started = time.monotonic()
    events, messages = run(drive(loop, policy))
    assert time.monotonic() - started < 0.19, "two independent 0.1s calls must overlap"
    assert sorted(calls) == ["a", "b"]
    data = final(events)
    assert (data["iterations"], data["tool_calls"], data["text"]) == (2, 2, "Both found.")
    assert [m["role"] for m in messages] == ["user", "assistant", "tool", "tool", "assistant"]
    # The second model call saw both results, in call order.
    tool_turns = [m["content"] for m in llm.calls[1]["messages"] if m["role"] == "tool"]
    assert '"A"' in tool_turns[0] and '"B"' in tool_turns[1]
    assert [e.type for e in events if e.type in ("tool_calls", "tool_result")] == ["tool_calls", "tool_result", "tool_result"]


def test_only_authorised_tools_are_offered_to_the_model():
    loop, llm, engine, _, policy = make(["Hi."])
    engine.registry.register(ToolSpec("admin_wipe", "Dangerous."), lambda: None)
    engine.permissions.grant("tester", tools=["lookup"])
    run(drive(loop, policy))
    assert llm.calls[0]["tools"] == ["lookup"]


def test_no_tool_protocol_falls_back_to_direct():
    loop, llm, *_ , policy = make(["Plain answer."], protocol="none")
    events, _ = run(drive(loop, policy))
    assert llm.calls[0]["tools"] == [] and final(events)["text"] == "Plain answer."


def test_iteration_limit_stops_a_runaway_loop_with_a_wrap_up_answer():
    turns = [[("lookup", {"q": f"q{i}"})] for i in range(3)] + ["I could only check three sources."]
    loop, llm, _, calls, _ = make(turns)
    events, _ = run(drive(loop, LoopPolicy(max_iterations=3)))
    data = final(events)
    assert data["stop_reason"] == "max_iterations" and data["iterations"] == 3 and len(calls) == 3
    assert data["text"] == "I could only check three sources."
    assert llm.calls[-1]["tools"] == [], "the wrap-up turn must not be able to call tools"


def test_identical_calls_are_refused_and_end_the_run():
    loop, llm, _, calls, _ = make([[("lookup", {"q": "same"})]] * 6 + ["Giving up."])
    events, _ = run(drive(loop, LoopPolicy(max_iterations=10, max_identical_calls=2, max_consecutive_errors=2)))
    data = final(events)
    assert calls == ["same", "same"], "the third identical call must not execute"
    assert data["stop_reason"] == "too_many_errors"
    refused = [e.data for e in events if e.type == "tool_result" and e.data["status"] == "denied"]
    assert refused and refused[0]["error"]["code"] == "repeated_call"


def test_tool_call_budget_is_enforced_across_a_batch():
    loop, llm, _, calls, _ = make([[("lookup", {"q": f"q{i}"}) for i in range(5)], "Done."])
    events, _ = run(drive(loop, LoopPolicy(max_tool_calls=2)))
    assert len(calls) == 2 and final(events)["tool_calls"] == 2
    codes = [e.data["error"]["code"] for e in events if e.type == "tool_result" and e.data["status"] == "denied"]
    assert codes == ["tool_budget_exhausted"] * 3


def test_token_budget_stops_before_overspending():
    loop, llm, *_ = make([[("lookup", {"q": "x" * 50})], "never reached"])
    events, _ = run(drive(loop, LoopPolicy(token_budget=60)))
    data = final(events)
    assert data["stop_reason"] == "token_budget" and len(llm.calls) == 1


def test_deadline_cancels_slow_tools():
    loop, llm, *_ = make([[("lookup", {"q": "slow", "seconds": 5})], "never reached"])
    started = time.monotonic()
    events, _ = run(drive(loop, LoopPolicy(deadline_s=0.15)))
    assert time.monotonic() - started < 1.0
    assert final(events)["stop_reason"] == "deadline"
    assert [e.data["status"] for e in events if e.type == "tool_result"] == ["timeout"]


def test_failing_tool_is_reported_to_the_model_which_recovers():
    loop, llm, *_ , policy = make([[("lookup", {"q": "fail"})], [("lookup", {"q": "plan-b"})], "Used the fallback."])
    events, messages = run(drive(loop, policy))
    assert final(events)["stop_reason"] == "completed"
    assert "ERROR (tool_failed)" in messages[2]["content"]


def test_stop_cancels_in_flight_tools_and_ends_the_run():
    async def scenario():
        loop, llm, engine, calls, policy = make([[("lookup", {"q": "slow", "seconds": 5})], "never"])
        control = ExecutionControl()

        async def on_event(event):
            if event.type == "tool_calls":
                asyncio.get_running_loop().call_later(0.05, control.stop, "operator pressed stop")

        started = time.monotonic()
        events, _ = await drive(loop, policy, control=control, on_event=on_event)
        return events, time.monotonic() - started, engine

    events, elapsed, engine = run(scenario())
    assert elapsed < 1.0 and final(events)["stop_reason"] == "stopped"
    assert engine.running() == []
    assert [e.data["status"] for e in events if e.type == "tool_result"] == ["cancelled"]


def test_suspend_parks_between_turns_and_resume_continues():
    async def scenario():
        loop, llm, engine, calls, policy = make([[("lookup", {"q": "a"})], "Resumed and done."])
        control = ExecutionControl()

        async def on_event(event):
            if event.type == "tool_calls":
                control.suspend()

        task = asyncio.ensure_future(drive(loop, policy, control=control, on_event=on_event))
        parked = await control.wait_parked(timeout=1)
        calls_while_parked = len(llm.calls)
        await asyncio.sleep(0.05)
        still_parked = control.parked and not task.done() and len(llm.calls) == calls_while_parked
        control.resume()
        events, _ = await asyncio.wait_for(task, 2)
        return parked, still_parked, calls, events

    parked, still_parked, calls, events = run(scenario())
    assert parked and still_parked
    assert calls == ["a"], "the in-flight tool call completes before the loop parks"
    assert final(events)["text"] == "Resumed and done."


def test_verification_rejects_then_accepts_and_withholds_unverified_text():
    loop, llm, *_ = make([
        [("lookup", {"q": "a"})],
        "Draft that ignores the evidence.",
        '{"complete": false, "issues": ["does not mention A"]}',
        "The answer is A.",
        '{"complete": true, "issues": []}',
    ])
    events, _ = run(drive(loop, LoopPolicy(verify=True)))
    assert text(events) == "The answer is A.", "a rejected draft must never be emitted"
    assert [e.data["complete"] for e in events if e.type == "verification"] == [False, True]
    assert final(events)["verified"] is True


PLAN = """Sure. {"steps": [
 {"id": "s1", "tool": "lookup", "args": {"q": "x", "seconds": 0.1}},
 {"id": "s2", "tool": "lookup", "args": {"q": "y", "seconds": 0.1}},
 {"id": "s3", "tool": "lookup", "args": {"q": {"$ref": "s1.answer"}}, "depends_on": ["s1", "s2"]}]}"""


def test_plan_execute_runs_the_graph_in_parallel_then_synthesises():
    loop, llm, _, calls, _ = make([PLAN, "Synthesised."])
    started = time.monotonic()
    events, _ = run(drive(loop, LoopPolicy(strategy="plan_execute")))
    assert time.monotonic() - started < 0.19
    [plan] = [e.data for e in events if e.type == "plan"]
    assert plan["levels"] == [["s1", "s2"], ["s3"]]
    assert calls[-1] == "X" and sorted(calls[:2]) == ["x", "y"], "s3 received s1's output"
    assert final(events)["text"] == "Synthesised."
    assert "[s3] lookup" in llm.calls[-1]["messages"][-1]["content"]


def test_plan_execute_replans_after_a_failed_step():
    first = '{"steps": [{"id": "a", "tool": "lookup", "args": {"q": "fail"}}, {"id": "b", "tool": "lookup", "args": {"q": "ok"}}]}'
    second = '{"steps": [{"id": "a2", "tool": "lookup", "args": {"q": "retry"}}]}'
    loop, llm, _, calls, _ = make([first, second, "Recovered."])
    events, _ = run(drive(loop, LoopPolicy(strategy="plan_execute")))
    assert sorted(calls) == ["fail", "ok", "retry"]
    assert [e.data["attempt"] for e in events if e.type == "plan"] == [1, 2]
    assert "Steps ['a'] did not succeed" in llm.calls[1]["messages"][-1]["content"]


def test_unusable_plan_falls_back_to_react():
    for bad_plan in ("I think we should look it up.", '{"steps": [{"id": "s1", "tool": "rm_rf", "args": {}}]}',
                     '{"steps": [{"id": "a", "tool": "lookup", "args": {"q": "1"}, "depends_on": ["a"]}]}'):
        loop, llm, _, calls, _ = make([bad_plan, [("lookup", {"q": "x"})], "Answered via react."])
        events, _ = run(drive(loop, LoopPolicy(strategy="plan_execute")))
        assert final(events)["text"] == "Answered via react." and calls == ["x"]


def test_loop_span_nests_llm_and_tool_spans_in_one_trace():
    loop, llm, engine, _, policy = make([[("lookup", {"q": "a"})], "Done."])
    run(drive(loop, policy))
    [trace] = engine.obs.traces.list_traces()
    kinds = [s["kind"] for s in engine.obs.traces.get_trace(trace["trace_id"])]
    assert kinds.count("llm") == 2 and kinds.count("tool") == 1 and kinds[0] == "loop"
    [root] = engine.obs.traces.tree(trace["trace_id"])
    assert root["attrs"]["stop_reason"] == "completed" and root["attrs"]["tool_calls"] == 1


# -- protocol helpers -----------------------------------------------------
def test_bracket_protocol_parsing_accepts_literals_only():
    [call] = parse_bracket_calls('[play_song(song_name="Back in Black")]')
    assert (call["name"], call["args"]) == ("play_song", {"song_name": "Back in Black"})
    two = parse_bracket_calls("[get_weather_report(city='Paris', date='today'), get_user_info(user_id=7)]")
    assert [c["name"] for c in two] == ["get_weather_report", "get_user_info"] and two[1]["args"] == {"user_id": 7}
    for not_a_call in ("Certainly, sir.", "[1, 2, 3]", "[f(x=__import__('os'))]", "[f(1)]", "[a.b(x=1)]", "[f(x=1"):
        assert parse_bracket_calls(not_a_call) == []


def test_bracket_history_and_prompt_rendering():
    history = [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "get_weather_report", "arguments": {"city": "Paris"}}}]},
        {"role": "tool", "tool_name": "get_weather_report", "content": '{"conditions": "rain"}'},
    ]
    flat = to_bracket_messages(history)
    assert flat[1] == {"role": "assistant", "content": "[get_weather_report(city='Paris')]"}
    assert flat[2]["role"] == "user" and "rain" in flat[2]["content"]
    assert parse_bracket_calls(flat[1]["content"])[0]["args"] == {"city": "Paris"}
    prompt = bracket_tool_prompt([ToolSpec("lookup", "Look up.", Q).to_llm_schema()])
    assert '"name": "lookup"' in prompt


def test_extract_json_tolerates_prose_and_fences():
    assert extract_json('Plan:\n```json\n{"a": [1, 2]}\n```') == {"a": [1, 2]}
    assert extract_json("noise { not json } then [1, 2]") == [1, 2]
