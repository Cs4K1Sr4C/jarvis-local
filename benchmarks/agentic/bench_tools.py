"""Micro-benchmarks for the tool engine.

Measures, on real engine code:

* per-call overhead of the full pipeline (authorise → validate → trace →
  execute) for a no-op tool;
* wall-clock time for batches of I/O-bound calls run one after another versus
  through the dependency-aware scheduler.

Tool latency is simulated with ``asyncio.sleep`` (labelled below); the
scheduling, validation and tracing being timed are the production code paths.

    python -m benchmarks.agentic.bench_tools
"""

import asyncio
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from jarvis_core.tracing import Observability  # noqa: E402
from jarvis_tools.contracts import ToolCall, ToolSpec  # noqa: E402
from jarvis_tools.engine import ToolExecutionEngine  # noqa: E402
from jarvis_tools.permissions import ApprovalBroker, ToolPermissionManager  # noqa: E402
from jarvis_tools.registry import ToolRegistry  # noqa: E402
from jarvis_tools.scheduler import ParallelExecutionScheduler  # noqa: E402

SCHEMA = {"type": "object", "properties": {"x": {"type": "integer"}, "ms": {"type": "number"}}}


def build(concurrency: int) -> ToolExecutionEngine:
    obs = Observability()
    registry, permissions = ToolRegistry(), ToolPermissionManager()
    permissions.grant("bench", tools=["*"])

    async def io_tool(x: int = 0, ms: float = 0.0):
        await asyncio.sleep(ms / 1000.0)
        return {"x": x}

    registry.register(ToolSpec("io", "simulated I/O", SCHEMA), io_tool)
    registry.register(ToolSpec("noop", "no-op", SCHEMA, side_effects="none"), lambda x=0, ms=0: x)
    return ToolExecutionEngine(registry, permissions, ApprovalBroker(obs, mode="auto"), obs,
                               scheduler=ParallelExecutionScheduler(concurrency))


async def overhead(n: int = 2000) -> dict:
    engine = build(8)
    samples = []
    for i in range(n):
        started = time.perf_counter()
        await engine.execute(ToolCall(f"c{i}", "noop", {"x": i}), "bench")
        samples.append((time.perf_counter() - started) * 1e6)
    samples.sort()
    return {"p50_us": statistics.median(samples), "p95_us": samples[int(n * 0.95)]}


async def batch(n: int, ms: float, concurrency: int, chain: bool = False) -> tuple:
    engine = build(concurrency)
    calls = [ToolCall(f"c{i}", "io", {"x": i, "ms": ms}) for i in range(n)]

    started = time.perf_counter()
    for call in calls:
        await engine.execute(ToolCall("s" + call.id, call.name, call.args), "bench")
    sequential = time.perf_counter() - started

    if chain:  # two independent chains of n/2 dependent steps
        half = n // 2
        calls = [ToolCall(f"c{i}", "io", {"x": i, "ms": ms},
                          depends_on=() if i in (0, half) else (f"c{i - 1}",)) for i in range(n)]
    started = time.perf_counter()
    results = [r async for r in engine.run_batch(calls, "bench")]
    scheduled = time.perf_counter() - started
    assert all(r.ok for r in results)
    return sequential, scheduled


async def main() -> None:
    o = await overhead()
    print(f"Engine overhead per call (no-op tool, full pipeline incl. tracing): "
          f"p50 {o['p50_us']:.0f} µs, p95 {o['p95_us']:.0f} µs\n")
    print("| Batch (simulated I/O per call) | Concurrency | Sequential | Scheduler | Speed-up |")
    print("|---|---|---|---|---|")
    for label, n, ms, concurrency, chain in [
        ("4 independent calls × 200 ms", 4, 200, 4, False),
        ("8 independent calls × 200 ms", 8, 200, 4, False),
        ("8 independent calls × 200 ms", 8, 200, 8, False),
        ("8 calls in 2 dependent chains × 200 ms", 8, 200, 4, True),
        ("32 independent calls × 50 ms", 32, 50, 8, False),
    ]:
        sequential, scheduled = await batch(n, ms, concurrency, chain)
        print(f"| {label} | {concurrency} | {sequential * 1000:.0f} ms | {scheduled * 1000:.0f} ms | {sequential / scheduled:.1f}× |")


if __name__ == "__main__":
    asyncio.run(main())
