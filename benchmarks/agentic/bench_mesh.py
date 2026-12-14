"""Delegation benchmark: one agent working through subtasks vs. parallel sub-agents.

Model and tool latency are simulated (``asyncio.sleep``; values below) — the
language model is a stub that replies instantly after the delay. What is
measured is the real runtime: task creation, grant derivation, the agent
loop, scheduling, tracing and child clean-up.

    python -m benchmarks.agentic.bench_mesh
"""

import asyncio
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from jarvis_agents.runtime import JarvisRuntime  # noqa: E402
from jarvis_core.config import build_config  # noqa: E402
from jarvis_core.db import Database  # noqa: E402
from jarvis_tools.contracts import ToolSpec  # noqa: E402
from tests.support import RoutedLLM, goal_of, tool_outputs  # noqa: E402

LLM_MS, TOOL_MS = 150, 300


def build(route, home):
    config = build_config({"home": home, "tools": {"approval_mode": "auto"},
                           "mesh": {"assistant_can_delegate": True, "max_children": 8, "max_delegations_per_task": 8},
                           "loop": {"max_iterations": 12, "max_tool_calls": 24, "max_identical_calls": 8}})
    runtime = JarvisRuntime(config, llm=RoutedLLM(route, delay=LLM_MS / 1000), db=Database(":memory:"))

    async def lookup(q: str):
        await asyncio.sleep(TOOL_MS / 1000)
        return {"q": q}

    runtime.registry.register(ToolSpec("mcp__bench__lookup", "Look up.", {
        "type": "object", "required": ["q"], "properties": {"q": {"type": "string"}}}), lookup)
    return runtime


def solo(n):
    def route(messages, tools):
        done = len(tool_outputs(messages))
        return "done" if done == n else [("mcp__bench__lookup", {"q": f"part {done}"})]
    return route


def delegated(n):
    def route(messages, tools):
        if goal_of(messages) == "go":
            return "done" if tool_outputs(messages) else [
                ("delegate_task", {"role": "researcher", "goal": f"part {i}"}) for i in range(n)]
        return "found" if tool_outputs(messages) else [("mcp__bench__lookup", {"q": goal_of(messages)})]
    return route


async def measure(route, home):
    runtime = build(route, home)
    started = time.perf_counter()
    final = [e async for e in runtime.respond("go")][-1].data
    elapsed = (time.perf_counter() - started) * 1000
    assert final["text"] == "done", final
    tasks = len(runtime.tasks.list())
    await runtime.close()
    return elapsed, tasks


async def overhead(home):
    """Cost of a delegation with zero model/tool latency: pure runtime overhead."""
    global LLM_MS
    saved, LLM_MS = LLM_MS, 0
    runtime = build(lambda m, t: "x", home)
    LLM_MS = saved
    samples = []
    for i in range(200):
        started = time.perf_counter()
        await runtime.delegation.delegate(runtime.assistant, "analyst", f"job {i}")
        samples.append((time.perf_counter() - started) * 1000)
    await runtime.close()
    samples.sort()
    return samples[len(samples) // 2], samples[int(len(samples) * 0.95)]


async def main():
    rows = []
    with tempfile.TemporaryDirectory() as home:
        for n in (2, 4, 8):
            one, _ = await measure(solo(n), home)
            many, tasks = await measure(delegated(n), home)
            rows.append({"subtasks": n, "single_agent_ms": round(one), "delegated_ms": round(many),
                         "speedup": round(one / many, 2), "tasks": tasks})
        p50, p95 = await overhead(home)
    print(f"simulated latency: model turn {LLM_MS} ms, tool call {TOOL_MS} ms")
    print(f"{'subtasks':>8} {'single agent':>13} {'delegated':>10} {'speedup':>8}")
    for r in rows:
        print(f"{r['subtasks']:>8} {r['single_agent_ms']:>10} ms {r['delegated_ms']:>7} ms {r['speedup']:>7}x")
    print(f"delegation overhead (create agent + grant + task + loop + clean-up): p50 {p50:.2f} ms, p95 {p95:.2f} ms")
    print(json.dumps({"rows": rows, "overhead_ms": {"p50": round(p50, 3), "p95": round(p95, 3)}}))


if __name__ == "__main__":
    asyncio.run(main())
