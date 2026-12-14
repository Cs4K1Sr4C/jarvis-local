"""Benchmark Studio engine: reproducible measurements of local models.

Every result records the exact workload (prompts, parameters, repetitions),
the hardware it ran on and the model revision, so a run can be repeated and
compared. Measured numbers are stored under ``benchmarks`` on the model and
labelled ``measured``; the registry's memory figures stay ``estimated`` until
a load has been observed.
"""

import asyncio
import statistics
import time
from typing import List, Optional

import numpy as np

from jarvis_agents.llm import estimate_tokens
from jarvis_ai.speech import wav_array, wav_bytes
from jarvis_core.errors import SchemaValidationError
from jarvis_core.ids import new_id

SUITE_VERSION = 1
PROMPTS = {
    "short": "Reply with one sentence: why is the sky blue?",
    "reasoning": "A train leaves at 09:40 and travels 150 km at 90 km/h, then waits 12 minutes, then travels 60 km at 80 km/h. "
                 "When does it arrive? Show the steps briefly.",
    "structured": "Return only JSON with the keys \"city\" (string) and \"population_millions\" (number) for the capital of Hungary.",
    "long": "Write about 200 words explaining how a heat pump works.",
}
_MIGRATIONS = ["""
CREATE TABLE ai_benchmarks (id TEXT PRIMARY KEY, model TEXT NOT NULL, kind TEXT NOT NULL, started REAL NOT NULL, data TEXT NOT NULL);
CREATE INDEX ai_benchmarks_model ON ai_benchmarks(model, started);
"""]


def _summary(values: List[float]) -> Optional[dict]:
    values = [v for v in values if v is not None]
    if not values:
        return None
    ordered = sorted(values)
    return {"mean": round(statistics.fmean(values), 2), "p50": round(ordered[len(ordered) // 2], 2), "min": round(ordered[0], 2),
            "max": round(ordered[-1], 2), "stdev": round(statistics.pstdev(values), 2) if len(values) > 1 else 0.0, "n": len(values)}


class BenchmarkEngine:
    def __init__(self, ai, db, obs):
        import json

        self._ai, self._db, self._obs, self._json = ai, db, obs, json
        db.migrate("ai_benchmarks", _MIGRATIONS)
        self.running: dict = {}

    # -- helpers ----------------------------------------------------------
    def _environment(self) -> dict:
        snap = self._ai.monitor.latest or self._ai.monitor.sample()
        return {"gpus": [{"name": g.name, "memoryMB": round(g.memory_total_mb)} for g in snap.gpus], "driver": snap.cuda.get("driver"),
                "cuda": snap.cuda.get("version"), "cpu": snap.cpu.get("model"), "suite": SUITE_VERSION}

    async def _watch(self, stop: asyncio.Event, peak: list, power: list) -> None:
        loop = asyncio.get_running_loop()
        while not stop.is_set():
            snap = await loop.run_in_executor(None, self._ai.monitor.sample)
            if snap.gpus:
                peak.append(max(g.memory_used_mb for g in snap.gpus))
                power.extend(g.power_w for g in snap.gpus if g.power_w is not None)
            try:
                await asyncio.wait_for(stop.wait(), 0.25)
            except asyncio.TimeoutError:
                pass

    def _store(self, model: str, kind: str, result: dict) -> dict:
        result = dict(result, id=new_id("bench"), model=model, kind=kind, basis="measured", environment=self._environment(),
                      revision=len(self._ai.registry.versions(model)))
        self._db.execute("INSERT INTO ai_benchmarks (id, model, kind, started, data) VALUES (?,?,?,?,?)",
                         (result["id"], model, kind, result["started"], self._json.dumps(result)))
        self._ai.registry.record_benchmark(model, kind, {k: result[k] for k in result if k in (
            "tokens_per_s", "ttft_ms", "latency_ms", "rtf", "peak_vram_mb", "texts_per_s", "seconds_per_image", "id", "started")})
        self._obs.emit("ai.benchmark.completed", {"id": result["id"], "model": model, "kind": kind})
        return result

    def history(self, model: Optional[str] = None, limit: int = 50) -> List[dict]:
        sql, params = "SELECT data FROM ai_benchmarks", []
        if model:
            sql, params = sql + " WHERE model = ?", [self._ai.registry.resolve(model)]
        return [self._json.loads(r["data"]) for r in self._db.query(sql + " ORDER BY started DESC LIMIT ?", params + [limit])]

    # -- suites -----------------------------------------------------------
    async def run(self, model_id: str, *, by: str, repetitions: int = 3, prompts: Optional[List[str]] = None, max_tokens: int = 256,
                  concurrency: int = 1, audio: Optional[bytes] = None, text: Optional[str] = None) -> dict:
        """Benchmark one model with the suite that fits its category. Operator-only: it occupies the GPU."""
        if not self._ai._is_admin(by):
            from jarvis_core.errors import PermissionDenied
            raise PermissionDenied("only the operator may run benchmarks")
        manifest = self._ai.registry.get(model_id)
        if not 1 <= repetitions <= 20 or not 1 <= concurrency <= 16:
            raise SchemaValidationError("repetitions must be 1–20 and concurrency 1–16")
        if manifest.id in self.running:
            raise SchemaValidationError(f"a benchmark of {manifest.id} is already running")
        self.running[manifest.id] = {"started": time.time(), "by": by}
        self._obs.emit("ai.benchmark.started", {"model": manifest.id, "by": by})
        stop, peak, power = asyncio.Event(), [], []
        watcher = asyncio.ensure_future(self._watch(stop, peak, power))
        try:
            if manifest.category in ("llm", "multimodal"):
                kind, result = "generation", await self._generation(manifest.id, prompts or list(PROMPTS), repetitions, max_tokens, concurrency)
            elif manifest.category == "embedding":
                kind, result = "embedding", await self._embedding(manifest.id, repetitions)
            elif manifest.category == "asr":
                kind, result = "transcription", await self._transcription(manifest.id, repetitions, audio)
            elif manifest.category == "tts":
                kind, result = "synthesis", await self._synthesis(manifest.id, repetitions, text)
            elif manifest.category == "image-generation":
                kind, result = "image", await self._image(manifest.id, repetitions)
            else:
                raise SchemaValidationError(f"there is no benchmark suite for {manifest.category} models")
        finally:
            stop.set()
            await watcher
            self.running.pop(manifest.id, None)
        result["peak_vram_mb"] = round(max(peak)) if peak else None
        result["mean_power_w"] = round(statistics.fmean(power), 1) if power else None
        if result["mean_power_w"] and result.get("total_tokens") and result.get("wall_s"):
            result["joules_per_token"] = round(result["mean_power_w"] * result["wall_s"] / result["total_tokens"], 3)
        return self._store(manifest.id, kind, result)

    async def _generation(self, model: str, prompts: List[str], repetitions: int, max_tokens: int, concurrency: int) -> dict:
        texts = [PROMPTS.get(p, p) for p in prompts]
        gateway = self._ai.gateway
        samples: List[dict] = []

        async def once(name: str, prompt: str) -> None:
            started, first, text, usage = time.monotonic(), None, [], None
            async for chunk in gateway.chat([{"role": "user", "content": prompt}], model=model,
                                            options={"temperature": 0.0, "max_tokens": max_tokens, "seed": 0}, context={"purpose": "benchmark"}):
                if chunk.text and first is None:
                    first = (time.monotonic() - started) * 1000.0
                text.append(chunk.text)
                usage = chunk.usage or usage
            total = time.monotonic() - started
            body = "".join(text)
            tokens = (usage or {}).get("completion_tokens") or estimate_tokens(body)
            generating = max(1e-6, total - (first or 0.0) / 1000.0)
            samples.append({"prompt": name, "ttft_ms": first, "latency_ms": total * 1000.0, "tokens": tokens, "tokens_per_s": tokens / generating,
                            "counted": "runtime" if (usage or {}).get("completion_tokens") else "estimated", "chars": len(body)})

        started, wall_start = time.time(), time.monotonic()
        await gateway.complete("Say OK.", model=model, context={"purpose": "benchmark-warmup"})  # load and warm up; not measured
        jobs = [(p, PROMPTS.get(p, p)) for p in prompts for _ in range(repetitions)]
        for start in range(0, len(jobs), concurrency):
            await asyncio.gather(*(once(name, prompt) for name, prompt in jobs[start:start + concurrency]))
        wall = time.monotonic() - wall_start
        per_prompt = {name: {"ttft_ms": _summary([s["ttft_ms"] for s in samples if s["prompt"] == name]),
                             "tokens_per_s": _summary([s["tokens_per_s"] for s in samples if s["prompt"] == name])} for name in prompts}
        return {"started": started, "workload": {"prompts": texts, "repetitions": repetitions, "max_tokens": max_tokens, "temperature": 0.0,
                                                 "seed": 0, "concurrency": concurrency},
                "ttft_ms": _summary([s["ttft_ms"] for s in samples]), "latency_ms": _summary([s["latency_ms"] for s in samples]),
                "tokens_per_s": round(statistics.fmean(s["tokens_per_s"] for s in samples), 2),
                "tokens_per_s_detail": _summary([s["tokens_per_s"] for s in samples]), "per_prompt": per_prompt,
                "total_tokens": sum(s["tokens"] for s in samples), "wall_s": round(wall, 3),
                "throughput_tokens_per_s": round(sum(s["tokens"] for s in samples) / wall, 2),
                "token_count": "runtime" if all(s["counted"] == "runtime" for s in samples) else "estimated (4 characters per token)"}

    async def _embedding(self, model: str, repetitions: int) -> dict:
        batch = [f"Sentence number {i} about local inference and GPU memory." for i in range(32)]
        started, times = time.time(), []
        await self._ai.gateway.embed(batch[:2], model=model)
        for _ in range(repetitions):
            t0 = time.monotonic()
            result = await self._ai.gateway.embed(batch, model=model)
            times.append((time.monotonic() - t0) * 1000.0)
        return {"started": started, "workload": {"batch": len(batch), "repetitions": repetitions}, "latency_ms": _summary(times),
                "texts_per_s": round(len(batch) / (statistics.fmean(times) / 1000.0), 1), "dimensions": len(result["vectors"][0])}

    async def _transcription(self, model: str, repetitions: int, audio: Optional[bytes]) -> dict:
        if audio is None:
            raise SchemaValidationError("an ASR benchmark needs a WAV recording (a synthetic tone would measure nothing useful)")
        samples, rate = wav_array(audio)
        seconds = samples.size / float(rate)
        started, times, text = time.time(), [], ""
        for _ in range(repetitions):
            t0 = time.monotonic()
            text = (await self._ai.gateway.transcribe(audio, model=model))["text"]
            times.append((time.monotonic() - t0) * 1000.0)
        return {"started": started, "workload": {"audio_s": round(seconds, 2), "repetitions": repetitions}, "latency_ms": _summary(times),
                "rtf": round(statistics.fmean(times) / 1000.0 / seconds, 4), "transcript": text}

    async def _synthesis(self, model: str, repetitions: int, text: Optional[str]) -> dict:
        text = text or "The quick brown fox jumps over the lazy dog, and then explains why."
        started, times, seconds = time.time(), [], 0.0
        for _ in range(repetitions):
            t0 = time.monotonic()
            audio = (await self._ai.gateway.synthesize(text, model=model))["audio"]
            times.append((time.monotonic() - t0) * 1000.0)
            samples, rate = wav_array(audio)
            seconds = samples.size / float(rate)
        return {"started": started, "workload": {"text": text, "repetitions": repetitions}, "latency_ms": _summary(times),
                "audio_s": round(seconds, 2), "rtf": round(statistics.fmean(times) / 1000.0 / seconds, 4) if seconds else None}

    async def _image(self, model: str, repetitions: int) -> dict:
        prompt, parameters = "A lighthouse on a cliff at dusk, photographic.", {"size": "512x512", "steps": 20, "seed": 0}
        started, times = time.time(), []
        for _ in range(repetitions):
            t0 = time.monotonic()
            await self._ai.gateway.generate_image(prompt, model=model, parameters=dict(parameters))
            times.append(time.monotonic() - t0)
        return {"started": started, "workload": {"prompt": prompt, "parameters": parameters, "repetitions": repetitions},
                "seconds_per_image": round(statistics.fmean(times), 3), "latency_ms": _summary([t * 1000.0 for t in times])}

    def compare(self, models: List[str], kind: str = "generation") -> List[dict]:
        """Latest measured result per model, side by side with the registry's estimate for the same model."""
        rows = []
        for model in models:
            manifest = self._ai.registry.get(model)
            latest = next((r for r in self.history(manifest.id) if r["kind"] == kind), None)
            estimate = self._ai.profiler.estimate(manifest)
            rows.append({"model": manifest.id, "measured": latest and {k: latest.get(k) for k in (
                "tokens_per_s", "ttft_ms", "latency_ms", "rtf", "peak_vram_mb", "texts_per_s", "seconds_per_image", "joules_per_token", "id")},
                "estimated": {"planMB": estimate["planMB"], "basis": estimate.get("basis", "estimated")},
                "measured_memory_mb": manifest.memory.get("measuredMB")})
        return rows


def tone(seconds: float = 1.0, rate: int = 16000) -> bytes:
    """A short WAV for wiring tests (not for ASR benchmarks)."""
    t = np.arange(int(seconds * rate)) / rate
    return wav_bytes(0.2 * np.sin(2 * np.pi * 440.0 * t).astype(np.float32), rate)
