"""Micro-benchmarks for the memory subsystem.

Run with ``python -m jarvis_memory.bench``. Everything is measured in-process
with the default hashing embedder and an in-memory SQLite database; no model
is involved, so the numbers isolate the cost of the memory layer itself.
"""

import asyncio
import random
import statistics
import time
from typing import List, Tuple

from jarvis_core.config import MemoryConfig
from jarvis_core.db import Database
from jarvis_core.tracing import Observability
from jarvis_memory.manager import MemoryManager
from jarvis_memory.models import MemoryEntry
from jarvis_memory.text import estimate_tokens

_SUBJECTS = ["reactor", "suit", "workshop", "satellite", "garage", "server", "lab", "hangar", "drone", "cellar",
             "gauntlet", "thruster", "antenna", "battery", "coolant", "sensor", "firmware", "turbine", "vault", "relay"]
_VERBS = ["requires", "reported", "exceeded", "needs", "logged", "missed", "passed", "triggered", "scheduled", "lost"]
_OBJECTS = ["calibration", "maintenance", "a pressure warning", "an inspection", "replacement parts", "a firmware update",
            "thermal limits", "a diagnostics run", "power cycling", "alignment", "a safety review", "new shielding"]
_PLACES = ["in bay one", "on the roof", "at the Malibu site", "in the east wing", "near the loading dock",
           "on level three", "at the tower", "in the test chamber"]


def _sentence(rng: random.Random, i: int) -> str:
    return (f"The {rng.choice(_SUBJECTS)} {rng.choice(_SUBJECTS)} unit {i} {rng.choice(_VERBS)} "
            f"{rng.choice(_OBJECTS)} {rng.choice(_PLACES)}.")


def _percentile(values: List[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(len(ordered) * q))]


async def bench_retrieval(n: int, queries: int = 200) -> Tuple[float, float, float, str]:
    rng = random.Random(7)
    manager = MemoryManager(MemoryConfig(max_entries=10 ** 9), Database(), Observability())
    entries = [MemoryEntry(id="", kind="fact", scope="global", content=_sentence(rng, i)) for i in range(n)]
    started = time.perf_counter()
    for start in range(0, n, 500):
        manager.repository.add_many(entries[start:start + 500])
    ingest_ms = (time.perf_counter() - started) * 1000.0 / n
    await manager.search("warm the caches")
    latencies = []
    for _ in range(queries):
        query = f"{rng.choice(_SUBJECTS)} {rng.choice(_OBJECTS)} {rng.choice(_PLACES)}"
        t0 = time.perf_counter()
        await manager.search(query)
        latencies.append((time.perf_counter() - t0) * 1000.0)
    return ingest_ms, statistics.median(latencies), _percentile(latencies, 0.95), manager.keywords.backend


# (statement by the user, question asked much later, token that proves recall)
_PLANTED = [
    ("Call me Tony from now on.", "How should you address me?", "tony"),
    ("We decided to use PostgreSQL for the inventory service.", "Which database did we pick for inventory?", "postgresql"),
    ("Never deploy on Fridays.", "Is there a rule about when we deploy?", "fridays"),
    ("The budget for the workshop refit is 5000 dollars.", "What is the budget for the workshop refit?", "5000"),
    ("I need to renew the passport before the trip.", "What do I still need to renew?", "passport"),
    ("My sister Anna lives in Berlin.", "Where does my sister live?", "berlin"),
    ("The vault combination was changed to 7 14 21.", "What is the vault combination?", "7 14 21"),
    ("Pepper booked the board meeting for the Malibu office.", "Where is the board meeting?", "malibu"),
    ("The spare gauntlet is stored in locker 12.", "Where is the spare gauntlet stored?", "locker 12"),
    ("My favourite coffee is a double espresso.", "What is my favourite coffee?", "espresso"),
]


async def bench_conversation(turns: int = 60) -> Tuple[int, float, int, int, int]:
    rng = random.Random(11)
    manager = MemoryManager(MemoryConfig(), Database(), Observability())
    planted_at = {i * (turns // 2) // len(_PLANTED): fact for i, fact in enumerate(_PLANTED)}  # first half
    history_tokens = 0
    for turn in range(turns):
        user = planted_at[turn][0] if turn in planted_at else "Status question: " + _sentence(rng, turn)
        assistant = "Acknowledged, sir. " + _sentence(rng, turn + 1000)
        await manager.add_turn("bench", "user", user)
        await manager.add_turn("bench", "assistant", assistant)
        await manager.maybe_compact("bench")
        history_tokens += estimate_tokens(user) + estimate_tokens(assistant)
    context_tokens, recovered = [], 0
    for _, question, proof in _PLANTED:
        bundle = await manager.build_context("bench", question)
        context_tokens.append(bundle.token_estimate)
        text = " ".join(m["content"] for m in bundle.to_messages()).lower()
        recovered += proof in text
    levels = max((t["max_level"] for t in manager.list_threads()), default=0)
    return history_tokens, statistics.mean(context_tokens), recovered, len(_PLANTED), levels


def main() -> None:
    print("### Retrieval latency (hashing embedder, hybrid vector + keyword, top-4)\n")
    print("| entries | keyword backend | ingest per entry (ms) | search p50 (ms) | search p95 (ms) |")
    print("|---:|---|---:|---:|---:|")
    for n in (1000, 10000):
        ingest, p50, p95, backend = asyncio.run(bench_retrieval(n))
        print(f"| {n} | {backend} | {ingest:.3f} | {p50:.2f} | {p95:.2f} |")

    history, context, recovered, planted, levels = asyncio.run(bench_conversation())
    print("\n### 60-turn conversation: prompt size and recall\n")
    print("| metric | full history | build_context |")
    print("|---|---:|---:|")
    print(f"| prompt tokens (estimate, avg over {planted} questions) | {history} | {context:.0f} |")
    print(f"| reduction | - | {100 * (1 - context / history):.0f}% |")
    print(f"| planted facts recoverable from the prompt | {planted}/{planted} | {recovered}/{planted} |")
    print(f"| summary levels built | - | {levels} |")


if __name__ == "__main__":
    main()
