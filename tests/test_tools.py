import asyncio
import threading
import time

import pytest

from jarvis_core.errors import PermissionDenied, SchemaValidationError, ToolExecutionError
from jarvis_tools.builtin import calculate, register_builtin_tools
from jarvis_tools.contracts import ToolCall, ToolResult, ToolSpec
from jarvis_tools.fusion import ResultFusionEngine
from jarvis_tools.permissions import ToolPermissionManager
from jarvis_tools.scheduler import ParallelExecutionScheduler, PriorityLimiter, build_graph, execution_levels
from tests.conftest import run
from tests.support import build_engine

ARG_X = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}


def spec(name, **kw):
    return ToolSpec(name, f"{name} tool", kw.pop("schema", {"type": "object", "properties": {}}), **kw)


async def collect(engine, calls, principal="tester", **kw):
    return [r async for r in engine.run_batch(calls, principal, **kw)]


def engine_with_sleepers(**kw):
    engine = build_engine(**kw)
    log = []

    async def sleeper(x: int = 0, seconds: float = 0.1):
        log.append(("start", x, time.monotonic()))
        await asyncio.sleep(seconds)
        log.append(("end", x, time.monotonic()))
        return {"x": x, "double": x * 2}

    schema = {"type": "object", "properties": {"x": {"type": "integer"}, "seconds": {"type": "number"}}}
    engine.registry.register(spec("sleep", schema=schema), sleeper)
    engine.registry.register(spec("write", schema=schema, side_effects="write"), sleeper)
    engine.registry.register(spec("disk_a", schema=schema, resource_keys=("disk",)), sleeper)
    engine.registry.register(spec("disk_b", schema=schema, resource_keys=("disk",)), sleeper)
    return engine, log


# -- scheduler ------------------------------------------------------------
def test_independent_calls_run_in_parallel():
    engine, _ = engine_with_sleepers()
    started = time.monotonic()
    results = run(collect(engine, [ToolCall(f"c{i}", "sleep", {"x": i}) for i in range(4)]))
    elapsed = time.monotonic() - started
    assert all(r.ok for r in results)
    assert elapsed < 0.25, f"4 × 0.1s calls took {elapsed:.2f}s — they ran sequentially"
    assert engine.scheduler.peak_parallel == 4


def test_global_concurrency_limit_is_respected():
    engine, _ = engine_with_sleepers(concurrency=2)
    run(collect(engine, [ToolCall(f"c{i}", "sleep", {"x": i, "seconds": 0.05}) for i in range(6)]))
    assert engine.scheduler.peak_parallel == 2


def test_dependencies_order_execution_and_pipe_outputs():
    engine, log = engine_with_sleepers()
    calls = [
        ToolCall("a", "sleep", {"x": 2}),
        ToolCall("b", "sleep", {"x": {"$ref": "a.double"}}),            # implicit dependency via $ref
        ToolCall("c", "sleep", {"x": "{{b.double}}"}),                  # template keeps the upstream type
        ToolCall("d", "sleep", {"x": 9}, depends_on=("a",)),
    ]
    results = {r.call_id: r for r in run(collect(engine, calls))}
    assert results["b"].output == {"x": 4, "double": 8}
    assert results["c"].output == {"x": 8, "double": 16}
    starts = {x: t for kind, x, t in log if kind == "start"}
    ends = {x: t for kind, x, t in log if kind == "end"}
    assert starts[4] >= ends[2] and starts[8] >= ends[4] and starts[9] >= ends[2]
    assert execution_levels(build_graph(calls)) == [["a"], ["b", "d"], ["c"]]


def test_failure_only_skips_dependents():
    engine, _ = engine_with_sleepers()
    engine.registry.register(spec("boom"), lambda: 1 / 0)
    calls = [ToolCall("bad", "boom"), ToolCall("child", "sleep", {"x": 1}, depends_on=("bad",)),
             ToolCall("grandchild", "sleep", {"x": 1}, depends_on=("child",)), ToolCall("other", "sleep", {"x": 5})]
    results = {r.call_id: r for r in run(collect(engine, calls))}
    assert results["bad"].status == "error"
    assert results["child"].status == results["grandchild"].status == "skipped"
    assert results["other"].ok


@pytest.mark.parametrize("calls", [
    [ToolCall("a", "sleep", depends_on=("b",)), ToolCall("b", "sleep", depends_on=("a",))],
    [ToolCall("a", "sleep", depends_on=("ghost",))],
    [ToolCall("a", "sleep"), ToolCall("a", "sleep")],
    [ToolCall("a", "sleep", {"x": {"$ref": "a.x"}})],
])
def test_invalid_graphs_are_rejected_before_anything_runs(calls):
    engine, log = engine_with_sleepers()
    with pytest.raises(SchemaValidationError):
        run(collect(engine, calls))
    assert log == []


def test_side_effecting_tools_and_shared_resources_are_serialised():
    engine, log = engine_with_sleepers()

    def overlap(xs):
        spans = sorted((t, kind) for kind, x, t in log if x in xs)
        depth = peak = 0
        for _, kind in spans:
            depth += 1 if kind == "start" else -1
            peak = max(peak, depth)
        return peak

    run(collect(engine, [ToolCall("w1", "write", {"x": 1, "seconds": 0.03}), ToolCall("w2", "write", {"x": 2, "seconds": 0.03}),
                         ToolCall("d1", "disk_a", {"x": 3, "seconds": 0.03}), ToolCall("d2", "disk_b", {"x": 4, "seconds": 0.03})]))
    assert overlap({1, 2}) == 1, "write tool ran concurrently with itself"
    assert overlap({3, 4}) == 1, "two tools sharing a resource key overlapped"
    assert overlap({1, 2, 3, 4}) >= 2, "unrelated calls should still overlap"


def test_priority_orders_contended_slots():
    async def scenario():
        limiter = PriorityLimiter(1)
        order = []
        await limiter.acquire()

        async def waiter(name, priority):
            await limiter.acquire(priority)
            order.append(name)
            limiter.release()

        tasks = [asyncio.ensure_future(waiter(n, p)) for n, p in (("low", 0), ("high", 9), ("mid", 5))]
        await asyncio.sleep(0)
        limiter.release()
        await asyncio.gather(*tasks)
        return order, limiter.active

    order, active = run(scenario())
    assert order == ["high", "mid", "low"] and active == 0


def test_cancel_propagates_and_reports_every_call():
    async def scenario():
        engine, log = engine_with_sleepers()
        cancel = asyncio.Event()
        asyncio.get_running_loop().call_later(0.05, cancel.set)
        calls = [ToolCall("slow", "sleep", {"seconds": 5}), ToolCall("after", "sleep", {}, depends_on=("slow",)),
                 ToolCall("quick", "sleep", {"seconds": 0.01})]
        started = time.monotonic()
        results = {r.call_id: r for r in await collect(engine, calls, cancel=cancel)}
        return results, time.monotonic() - started, engine

    results, elapsed, engine = run(scenario())
    assert elapsed < 1
    assert results["quick"].ok
    assert results["slow"].status == results["after"].status == "cancelled"
    assert engine.running() == []


def test_deadline_returns_partial_results():
    engine, _ = engine_with_sleepers()
    calls = [ToolCall("quick", "sleep", {"seconds": 0.01}), ToolCall("slow", "sleep", {"seconds": 5})]
    results = {r.call_id: r for r in run(collect(engine, calls, deadline=time.monotonic() + 0.1))}
    assert results["quick"].ok and results["slow"].status == "timeout"


def test_abandoning_the_iterator_cancels_in_flight_calls():
    async def scenario():
        engine, log = engine_with_sleepers()
        batch = engine.run_batch([ToolCall("quick", "sleep", {"seconds": 0.01}), ToolCall("slow", "sleep", {"x": 7, "seconds": 5})], "tester")
        first = await batch.__anext__()
        await batch.aclose()
        await asyncio.sleep(0.02)
        return first, log, engine

    first, log, engine = run(scenario())
    assert first.call_id == "quick"
    assert ("end", 7) not in [(k, x) for k, x, _ in log]
    assert engine.running() == []


# -- engine ---------------------------------------------------------------
def test_arguments_are_validated_and_unknown_tools_get_a_hint():
    engine, _ = engine_with_sleepers()
    engine.registry.register(spec("needs_x", schema=ARG_X), lambda x: x)
    results = {r.call_id: r for r in run(collect(engine, [
        ToolCall("a", "needs_x", {}), ToolCall("b", "needs_x", {"x": "12"}), ToolCall("c", "sleeep", {})]))}
    assert results["a"].error["code"] == "schema_invalid"
    assert results["b"].output == 12
    assert results["c"].error["code"] == "not_found" and "sleep" in results["c"].error["message"]


def test_timeout_and_retry_policy():
    engine = build_engine()
    attempts = {"flaky": 0, "once": 0}

    def flaky():
        attempts["flaky"] += 1
        if attempts["flaky"] < 2:
            raise ConnectionError("blip")
        return "recovered"

    def non_idempotent():
        attempts["once"] += 1
        raise ConnectionError("blip")

    async def hang():
        await asyncio.sleep(5)

    engine.registry.register(spec("flaky", retries=2), flaky)
    engine.registry.register(spec("once", retries=2, idempotent=False, side_effects="none"), non_idempotent)
    engine.registry.register(spec("hang", timeout_s=0.05, retries=0), hang)
    engine.registry.register(spec("fatal", retries=3), lambda: (_ for _ in ()).throw(ToolExecutionError("bad input")))
    results = {r.call_id: r for r in run(collect(engine, [
        ToolCall("f", "flaky"), ToolCall("o", "once"), ToolCall("h", "hang"), ToolCall("x", "fatal")]))}
    assert results["f"].ok and results["f"].attempts == 2
    assert attempts["once"] == 1, "a non-idempotent tool must never be retried automatically"
    assert results["h"].status == "timeout"
    assert results["x"].attempts == 1, "non-retryable errors are not retried"


def test_output_schema_is_enforced():
    engine = build_engine()
    engine.registry.register(spec("bad_out", output_schema={"type": "object", "required": ["ok"]}), lambda: {"nope": 1})
    [result] = run(collect(engine, [ToolCall("a", "bad_out")]))
    assert result.error["code"] == "output_invalid" and result.attempts == 1


def test_results_carry_provenance_and_are_traced():
    engine = build_engine()
    engine.registry.register(spec("echo", schema=ARG_X, version=3), lambda x: x)

    async def scenario():
        with engine.obs.span("task", "task", agent_id="agent-7", task_id="task-1") as scope:
            return scope.span, await engine.execute(ToolCall("c1", "echo", {"x": 1}), "tester")

    parent, result = run(scenario())
    p = result.provenance
    assert (p["agent_id"], p["task_id"], p["tool"], p["tool_version"], p["trace_id"]) == ("agent-7", "task-1", "echo", 3, parent.trace_id)
    span = engine.obs.traces.get_span(p["span_id"])
    assert span["parent_id"] == parent.span_id and span["kind"] == "tool"
    assert engine.invocation("c1")["status"] == "ok"


def test_single_invocation_can_be_cancelled_and_retried():
    async def scenario():
        engine, _ = engine_with_sleepers()
        task = asyncio.ensure_future(engine.execute(ToolCall("c1", "sleep", {"x": 3, "seconds": 5}), "tester"))
        await asyncio.sleep(0.02)
        assert engine.running() == ["c1"]
        assert engine.cancel_invocation("c1") is True
        with pytest.raises(asyncio.CancelledError):
            await task
        assert engine.invocation("c1")["status"] == "cancelled"
        engine.registry.unregister("sleep")
        engine.registry.register(spec("sleep", schema={"type": "object", "properties": {"x": {"type": "integer"}, "seconds": {"type": "number"}}}),
                                 lambda x=0, seconds=0: {"x": x})
        return await engine.retry_invocation("c1", "c2"), engine.cancel_invocation("c1")

    retried, cancel_again = run(scenario())
    assert retried.ok and retried.provenance["retry_of"] == "c1"
    assert cancel_again is False


# -- permissions & approval ------------------------------------------------
def test_default_deny_and_capability_checks():
    perms = ToolPermissionManager()
    net = spec("fetch", capabilities={"network"})
    with pytest.raises(PermissionDenied):
        perms.check("nobody", net)
    perms.grant("a", tools=["fetch", "calc*"], capabilities=[])
    with pytest.raises(PermissionDenied, match="capabilities"):
        perms.check("a", net)
    perms.grant("a", tools=["fetch", "calc*"], capabilities=["network"], deny=["calc_secret"])
    perms.check("a", net)
    perms.check("a", spec("calc_sum"))
    assert not perms.allowed("a", spec("calc_secret"))
    assert not perms.allowed("a", spec("other"))


def test_delegated_grants_can_only_narrow():
    perms = ToolPermissionManager()
    perms.grant("root", tools=["read_*", "fetch"], capabilities=["network"])
    with pytest.raises(PermissionDenied):
        perms.derive("root", "child", tools=["*"], capabilities=["network", "browser"])  # root has no browser
    perms.derive("root", "child", tools=["*"], capabilities=["network"])
    assert perms.allowed("child", spec("read_file"))
    assert not perms.allowed("child", spec("delete_file")), "child '*' must not exceed the parent's patterns"

    perms.grant("operator", tools=["*"], admin=True)
    perms.derive("operator", "helper", tools=["fetch"], capabilities=["network"])
    assert perms.allowed("operator", spec("anything", capabilities={"browser"})), "an administrator holds every capability"
    assert perms.allowed("helper", spec("fetch", capabilities={"network"}))
    assert not perms.allowed("helper", spec("fetch2", capabilities={"browser"}))
    assert not perms.is_admin("helper"), "admin rights are never delegated"

    perms.derive("child", "grandchild", tools=["read_*"])
    assert not perms.allowed("grandchild", spec("fetch", capabilities={"network"}))

    perms.grant("root", tools=["fetch"], capabilities=["network"])  # narrowing the parent narrows descendants
    assert not perms.allowed("child", spec("read_file"))

    perms.revoke("root")
    assert perms.get("child") is None and perms.get("grandchild") is None


def test_engine_denies_unauthorised_calls_without_running_them():
    engine = build_engine()
    ran = []
    engine.registry.register(spec("secret"), lambda: ran.append(1))
    engine.permissions.grant("intern", tools=["public_*"])
    [result] = run(collect(engine, [ToolCall("a", "secret")], principal="intern"))
    assert result.status == "denied" and ran == []
    assert [s.name for s in engine.visible_tools("intern")] == []


def test_approval_modes():
    engine = build_engine(mode="auto_readonly")
    broker = engine.approvals
    assert not broker.needs_approval(spec("r", side_effects="read"))
    assert broker.needs_approval(spec("w", side_effects="write"))
    assert not broker.needs_approval(spec("w", side_effects="external", requires_approval=False))
    broker.mode = "ask"
    assert broker.needs_approval(spec("r", side_effects="read")) and not broker.needs_approval(spec("p", side_effects="none"))
    broker.mode = "auto"
    assert not broker.needs_approval(spec("w", side_effects="write"))


def test_side_effect_without_approver_is_denied_immediately():
    engine = build_engine(mode="auto_readonly")
    ran = []
    engine.registry.register(spec("wipe", side_effects="write"), lambda: ran.append(1))
    started = time.monotonic()
    [result] = run(collect(engine, [ToolCall("a", "wipe")]))
    assert result.status == "denied" and result.error["code"] == "approval_denied" and ran == []
    assert time.monotonic() - started < 0.5


def test_operator_approves_from_another_thread_and_decision_is_recorded():
    engine = build_engine(mode="auto_readonly")
    engine.registry.register(spec("deploy", side_effects="external"), lambda: "deployed")
    engine.approvals.attach_approver()
    decisions = iter([True, False])

    def operator():
        while True:
            pending = engine.approvals.pending()
            if pending:
                engine.approvals.resolve(pending[0]["id"], next(decisions), by="alice")
                return
            time.sleep(0.005)

    outcomes = []
    for _ in range(2):
        threading.Thread(target=operator, daemon=True).start()
        [result] = run(collect(engine, [ToolCall(f"c{len(outcomes)}", "deploy")]))
        outcomes.append(result)
    assert outcomes[0].ok and outcomes[0].provenance["approval"]["by"] == "alice"
    assert outcomes[1].status == "denied"
    assert [h["status"] for h in engine.approvals.history()] == ["approved", "denied"]
    assert engine.approvals.pending() == []


def test_unanswered_approval_expires():
    engine = build_engine(mode="ask")
    engine.approvals.timeout_s = 0.05
    engine.approvals.attach_approver()
    engine.registry.register(spec("r"), lambda: 1)
    [result] = run(collect(engine, [ToolCall("a", "r")]))
    assert result.error["code"] == "approval_expired"


# -- builtins & fusion ----------------------------------------------------
def test_calculator_is_not_an_eval():
    assert calculate("2 ^ 10 + sqrt(16)")["value"] == 1028
    for hostile in ("__import__('os').system('id')", "open('/etc/passwd')", "(1).__class__", "9 ** 9 ** 9"):
        with pytest.raises(ToolExecutionError):
            calculate(hostile)


def test_builtin_tools_register_with_declared_capabilities():
    engine = build_engine()
    register_builtin_tools(engine.registry)
    assert engine.registry.spec("get_weather_report").capabilities == {"network"}
    assert engine.registry.spec("play_song").side_effects == "external"
    engine.permissions.grant("offline", tools=["*"])
    assert {s.name for s in engine.visible_tools("offline")} == {"calculate", "get_current_time"}


def result(call_id, tool, output, status="ok", **prov):
    return ToolResult(call_id, tool, status, output, provenance=dict(prov, agent_id=prov.get("agent_id", "a1")))


def test_fusion_dedupes_ranks_and_keeps_provenance():
    fusion = ResultFusionEngine()
    fused = fusion.fuse([
        result("c1", "search_a", ["Mars has two moons, Phobos and Deimos", "Venus has no moons"]),
        result("c2", "search_b", {"results": ["Mars has two moons: Phobos and Deimos.", "Jupiter has many moons"]}),
        result("c3", "search_c", None, status="error"),
    ], query="how many moons does Mars have")
    top = fused.items[0]
    assert "Mars" in top.text and top.support == 2
    assert {s["call_id"] for s in top.sources} == {"c1", "c2"}
    assert len(fused.items) == 3 and fused.failed[0]["call_id"] == "c3"
    assert {p["call_id"] for p in fused.provenance} == {"c1", "c2", "c3"}


def test_fusion_detects_conflicts_within_tolerance():
    fusion = ResultFusionEngine()
    fused = fusion.fuse([
        result("a", "w1", {"city": "Paris", "temp": 20.0, "sky": "clear"}),
        result("b", "w2", {"city": "paris", "temp": 20.2, "sky": "Clear"}),
        result("c", "w3", {"city": "Paris", "temp": 27, "sky": "clear"}),
    ], key_fields=["city"])
    [conflict] = fused.conflicts
    assert conflict["field"] == "temp"
    assert sorted(len(v["sources"]) for v in conflict["variants"]) == [1, 2]
    assert "conflicting 'temp'" in fused.summary


def test_distill_is_extractive_and_bounded():
    fusion = ResultFusionEngine()
    text = "\n".join([f"Routine line number {i} about nothing." for i in range(40)]
                     + ["The deploy failed with error 503 on node 7.", "Budget approved: 1200 EUR."])
    out = fusion.distill(text, max_chars=300, query="why did the deploy fail")
    assert len(out) <= 360 and "error 503" in out
    assert all(line in text or line.startswith("[") for line in out.splitlines())
