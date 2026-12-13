"""Pantheon benchmark: what the mesh and its governance cost, and what parallel branches buy.

The language model is a stub that answers after a fixed delay (``LLM_MS``);
tools sleep for ``TOOL_MS``. Everything else is the real runtime: relevance
scoring, the message bus with its inbox, the mission state store, the
governance review in front of every tool call, checkpoints and the ledger.

    python -m benchmarks.agentic.bench_pantheon
"""

import asyncio
import json
import os
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from jarvis_agents.runtime import JarvisRuntime  # noqa: E402
from jarvis_core.config import build_config  # noqa: E402
from jarvis_core.db import Database  # noqa: E402
from jarvis_pantheon.contracts import ExecutionContract, PantheonMessage  # noqa: E402
from jarvis_tools.contracts import ToolCall, ToolSpec  # noqa: E402
from tests.support import RoutedLLM  # noqa: E402

LLM_MS, TOOL_MS = 150, 0
AGENTS = ("artemis", "athena", "apollo", "hera", "demeter", "poseidon")


def build(home, *, pantheon=True, delay=LLM_MS / 1000):
    config = build_config({"home": home, "tools": {"approval_mode": "auto"},
                           "pantheon": {"enabled": pantheon, "llm_planning": False, "heartbeat_s": 0, "max_branches": 8,
                                        "rate_per_minute": 1_000_000}})  # HYPNOS would (rightly) throttle a benchmark loop
    runtime = JarvisRuntime(config, llm=RoutedLLM(lambda m, t: "done", delay=delay), db=Database(":memory:"))

    async def lookup(q: str):
        return {"q": q}

    runtime.registry.register(ToolSpec("lookup", "Look up.", {
        "type": "object", "required": ["q"], "properties": {"q": {"type": "string"}}}), lookup)
    runtime.permissions.grant("bench", tools=["lookup"])
    return runtime


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * q))]


async def tool_overhead(home, pantheon, n=400):
    runtime = build(home, pantheon=pantheon)
    await runtime.start()
    times = []
    for i in range(n):
        t = time.perf_counter()
        result = await runtime.engine.execute(ToolCall(f"c{i}", "lookup", {"q": str(i)}), "bench")
        times.append((time.perf_counter() - t) * 1e6)
        assert result.ok, result.error
    await runtime.close()
    return {"p50_us": round(statistics.median(times)), "p95_us": round(pct(times, 0.95))}


async def missions(home):
    out = {}
    for width in (2, 4, 6):
        row = {}
        for label, chain in (("sequential", True), ("parallel", False)):
            runtime = build(os.path.join(home, f"{label}{width}"))
            await runtime.start()
            plan = [{"id": a, "agent": a, "goal": f"part {i}", "depends_on": [AGENTS[i - 1]] if chain and i else []}
                    for i, a in enumerate(AGENTS[:width])]
            t = time.perf_counter()
            mission = await runtime.pantheon.mission({"intent": "benchmark", "plan": plan}, by="operator")
            row[f"{label}_ms"] = round((time.perf_counter() - t) * 1000)
            assert mission["status"] == "completed", mission.get("error")
            row["messages"] = runtime.pantheon.bus.snapshot()["delivered"]
            await runtime.close()
        row["speedup"] = round(row["sequential_ms"] / row["parallel_ms"], 2)
        out[f"{width}_branches"] = row
    return out


async def fixed_cost(home):
    """A whole mission with an instant model: what the Pantheon itself adds around the agents' work."""
    runtime = build(home, delay=0)
    await runtime.start()
    times = []
    for i in range(20):
        plan = [{"id": a, "agent": a, "goal": f"part {i}"} for a in AGENTS[:3]]
        t = time.perf_counter()
        await runtime.pantheon.mission({"intent": f"overhead {i}", "plan": plan}, by="operator")
        times.append((time.perf_counter() - t) * 1000)
    await runtime.close()
    return {"three_branch_mission_p50_ms": round(statistics.median(times), 1), "p95_ms": round(pct(times, 0.95), 1)}


async def micro(home):
    runtime = build(home)
    await runtime.start()
    p = runtime.pantheon
    objectives = ["Research the EV market, analyse the risks and plan a rollout", "what time is it",
                  "Fix the failing deployment pipeline and check the logs for a security breach",
                  "Write a friendly reply to my sister about the weekend"]
    t = time.perf_counter()
    for i in range(2000):
        p.relevance.select(objectives[i % 4])
    select_us = (time.perf_counter() - t) / 2000 * 1e6

    t = time.perf_counter()
    for i in range(500):
        await p.governance.review(ExecutionContract(operation="tool.invoke", actor="artemis", resource="lookup",
                                                    inputs={"q": str(i)}), interactive=False)
    review_us = (time.perf_counter() - t) / 500 * 1e6

    got = []

    async def sink(message):
        got.append(message.id)
        return {"ok": True}

    p.bus.register("bench", sink)
    t = time.perf_counter()
    for start in range(0, 1000, 100):  # batches below the per-partition backpressure limit (256)
        await asyncio.gather(*(p.bus.request(PantheonMessage(
            type="task.assign", source={"agentId": "zeus", "role": "orchestrator"},
            target={"agentId": "bench", "capability": None, "groupId": None}, payload={"i": i}), timeout=30)
            for i in range(start, start + 100)))
    bus_s = time.perf_counter() - t
    ledger = p.governance.ledger.verify()
    t = time.perf_counter()
    p.governance.ledger.verify()
    verify_ms = (time.perf_counter() - t) * 1000
    await runtime.close()
    return {"relevance_select_us": round(select_us), "governance_review_us": round(review_us),
            "bus_request_reply_per_s": round(1000 / bus_s), "bus_delivered": len(got),
            "ledger_verify_ms": round(verify_ms, 1), "ledger_records": ledger["records"]}


async def main():
    with tempfile.TemporaryDirectory() as home:
        results = {
            "simulated": {"llm_ms": LLM_MS, "tool_ms": TOOL_MS},
            "tool_call_without_pantheon": await tool_overhead(os.path.join(home, "a"), False),
            "tool_call_with_governance": await tool_overhead(os.path.join(home, "b"), True),
            "missions": await missions(home),
            "pantheon_fixed_cost": await fixed_cost(os.path.join(home, "c")),
            "micro": await micro(os.path.join(home, "d")),
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
