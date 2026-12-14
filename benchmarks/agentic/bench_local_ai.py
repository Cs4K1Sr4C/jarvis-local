"""Local AI benchmark: what the model gateway, router and registry cost, and what resource-aware scheduling buys.

No GPU or model is involved: the language model is a stub with a fixed delay,
the inference server is a loopback stand-in and ``nvidia-smi`` is scripted. So
this measures the *platform* — routing, admission, lifecycle bookkeeping,
auditing — not inference speed. Model speed belongs to the Benchmark Studio,
which measures real runtimes on real hardware.

    python -m benchmarks.agentic.bench_local_ai
"""

import asyncio
import json
import os
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from tests.ai.fake_server import FakeServer  # noqa: E402
from tests.ai.helpers import OPERATOR, FakeSmi, collect, gguf_bytes, gpu, llama_meta, make_ai, write  # noqa: E402
from tests.support import RoutedLLM  # noqa: E402

N = 300


async def timed(n, fn):
    samples = []
    for _ in range(n):
        t = time.perf_counter()
        await fn()
        samples.append((time.perf_counter() - t) * 1000)
    samples.sort()
    return {"p50_ms": round(statistics.median(samples), 3), "p95_ms": round(samples[int(n * 0.95)], 3)}


async def main():
    out = {}
    with tempfile.TemporaryDirectory() as home:
        from pathlib import Path
        home = Path(home)
        stub = RoutedLLM(lambda messages, tools: "ok")
        runtime, ai, _ = make_ai(home, llm=stub, smi=FakeSmi(gpu(total=24000, used=1000)))
        messages = [{"role": "user", "content": "Summarise the plan in one line."}]

        # 1. a chat turn: the bare client vs. the same client behind the gateway (route + admit + stats + audit)
        async def direct():
            await collect(stub.chat(messages, model="base"))

        async def gateway():
            await collect(runtime.llm.chat(messages, model="@agent/athena", context={"principal": "agent:athena", "purpose": "bench"}))
        out["chat_turn_direct_client"] = await timed(N, direct)
        out["chat_turn_through_gateway"] = await timed(N, gateway)
        out["gateway_overhead_p50_ms"] = round(out["chat_turn_through_gateway"]["p50_ms"] - out["chat_turn_direct_client"]["p50_ms"], 3)

        # 2. routing alone, with a populated registry
        for i in range(40):
            ai.registry.register({"id": f"m{i}", "name": f"m{i}", "category": "llm", "format": "gguf", "runtime": {"backend": "llama-cpp"},
                                  "memory": {"weightsMB": 2000 + 500 * i}}, by=OPERATOR)

        async def route():
            ai.router.route("@agent/hephaestus", messages=messages)
        out["route_decision_41_models"] = await timed(N, route)

        # 3. discovery: header-only scan of 200 model files (nothing is loaded or executed)
        for i in range(200):
            write(home / "models" / f"scan-{i:03d}.Q4_K_M.gguf", gguf_bytes(llama_meta(f"Scan {i}"), payload=65536))
        t = time.perf_counter()
        result = await ai.scan(by=OPERATOR)
        out["scan_200_gguf_files_ms"] = round((time.perf_counter() - t) * 1000, 1)
        out["scan_registered"] = len(result["added"])

        # 4. concurrency: 16 requests for one served model that declares room for 4 at a time
        active = {"now": 0, "peak": 0}

        def slow(body):
            active["now"] += 1
            active["peak"] = max(active["peak"], active["now"])
            time.sleep(0.05)
            active["now"] -= 1
            return "done"
        server = FakeServer({"served": slow})
        ai.add_runtime("bench", "vllm", server.endpoint, by=OPERATOR)
        await ai.sync_runtime("bench", by=OPERATOR)
        ai.registry.update("bench/served", {"configuration": {"maxConcurrency": 4}}, by=OPERATOR)
        t = time.perf_counter()
        await asyncio.gather(*(collect(runtime.llm.chat(messages, model="bench/served")) for _ in range(16)))
        out["burst_16_requests_limit_4"] = {"wall_ms": round((time.perf_counter() - t) * 1000, 1), "peak_in_runtime": active["peak"], "declared_limit": 4}
        server.close()
        await runtime.close()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
