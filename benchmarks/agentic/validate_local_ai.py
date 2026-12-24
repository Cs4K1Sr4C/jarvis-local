"""Acceptance run of the Local AI platform against *real* local runtimes (no stand-ins).

Everything in ``tests/ai`` uses scripted stand-ins so it can run anywhere.
This script is the other half: it starts the real kernel against a real
Ollama server, real faster-whisper and Piper models, and the real ffmpeg,
exercises every adapter through the gateway, and reports what it measured.
It needs no GPU — on a machine without one it validates the same code paths
on CPU, and says so.

    python -m benchmarks.agentic.validate_local_ai --home ~/.jarvis --llm smollm2:360m \\
        [--tool-llm qwen3:0.6b] [--embed all-minilm:22m] [--vision moondream:1.8b] [--json report.json]

``--home`` is a Jarvis home whose ``models/`` directory holds a faster-whisper
model directory and Piper voices (``*.onnx`` with ``*.onnx.json``). Checks
whose model or program is missing are reported as skipped, not passed.

While the checks run, every outgoing connection of this process is watched:
one to an address that is not on this machine fails the run.
"""

import argparse
import asyncio
import contextlib
import difflib
import ipaddress
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from jarvis_agents.llm import get_ollama_base_url  # noqa: E402
from jarvis_agents.runtime import OPERATOR, JarvisRuntime  # noqa: E402
from jarvis_ai.contracts import AIError, OfflineViolation  # noqa: E402
from jarvis_core.config import build_config  # noqa: E402
from jarvis_core.errors import JarvisError  # noqa: E402

SENTENCES = {"en": "The harbour crane is serviced every second Tuesday.", "de": "Der Hafenkran wird jeden zweiten Dienstag gewartet.",
             "hu": "A kikötői darut minden második kedden szervizelik."}


class Skip(Exception):
    pass


class ConnectionWatch:
    """Records the address of every socket connection this process opens; non-loopback ones are violations."""

    def __init__(self):
        self.local, self.external = 0, []
        self._original = socket.socket.connect

    def __enter__(self):
        watch = self

        def connect(sock, address):
            host = address[0] if isinstance(address, tuple) else None
            if host is not None:
                try:
                    loopback = ipaddress.ip_address(host).is_loopback
                except ValueError:
                    loopback = host == "localhost"
                if loopback:
                    watch.local += 1
                else:
                    watch.external.append(f"{host}:{address[1]}")
            return watch._original(sock, address)

        socket.socket.connect = connect
        return self

    def __exit__(self, *exc):
        socket.socket.connect = self._original


async def text_of(stream):
    parts, calls, model, first, started = [], [], None, None, time.monotonic()
    async for chunk in stream:
        if chunk.text and first is None:
            first = (time.monotonic() - started) * 1000
        parts.append(chunk.text)
        calls.extend(chunk.tool_calls)
        model = getattr(chunk, "model", model)
    return "".join(parts), calls, model, first, time.monotonic() - started


async def run(args) -> dict:
    results = []
    config = build_config({"home": args.home, "llm": {"model": args.llm, "autostart_ollama": False},
                           "ai": {"monitor_interval_s": 0, "min_residency_s": 0, "request_timeout_s": args.timeout, "load_timeout_s": args.timeout},
                           "pantheon": {"enabled": False}})
    rt = JarvisRuntime(config, db=__import__("jarvis_core.db", fromlist=["Database"]).Database(":memory:"))
    await rt.start()
    ai, gw = rt.ai, rt.ai.gateway
    ollama = get_ollama_base_url()

    async def check(name, fn):
        started = time.monotonic()
        try:
            detail = await fn()
            status = "pass"
        except Skip as exc:
            status, detail = "skip", str(exc)
        except (AssertionError, JarvisError, OSError, asyncio.TimeoutError, KeyError, ValueError) as exc:
            status, detail = "FAIL", f"{type(exc).__name__}: {exc}"
        results.append({"check": name, "status": status, "seconds": round(time.monotonic() - started, 2), "detail": detail})
        print(f"[{status:4}] {name} ({results[-1]['seconds']} s)\n       {detail}", flush=True)

    def need(model_id, what):
        if not model_id or not ai.registry.has(model_id):
            raise Skip(f"no {what} ({model_id or 'not given'}) is registered")
        return ai.registry.get(model_id).id

    def first(category, language=None):
        rows = [m for m in ai.registry.list(category=category) if m.files.get("path")
                and (language is None or any(code.lower().startswith(language) for code in m.languages))]
        return rows[0].id if rows else None

    def served_by(runtime: str, name: str):
        """The registry id of what ``runtime`` serves under ``name`` (ids are derived from names; they are not the names)."""
        return next((m.id for m in ai.registry.list() if m.runtime.get("provider") == runtime and m.runtime.get("served_name") == name), None)

    llm = "ollama/" + args.llm
    tool_llm = "ollama/" + args.tool_llm if args.tool_llm else None
    embed = "ollama/" + args.embed if args.embed else None

    async def hardware():
        data = ai.hardware()
        gpus = [f"{g['name']} {g['memory_total_mb']} MB" for g in data["gpus"]]
        assert data["cpu"]["cores"] > 0 and data["ram"]["total_mb"] > 0
        return f"GPUs: {gpus or 'none observable (CPU run)'}; {data['cpu']['cores']} cores, {data['ram']['total_mb']} MB RAM"

    async def discovery():
        report = await ai.scan(by=OPERATOR)
        kinds = {}
        for manifest in ai.registry.list():
            kinds[manifest.category] = kinds.get(manifest.category, 0) + 1
        return f"registered by category: {kinds}; quarantined by this scan: {report['quarantined']}"

    async def ollama_chat():
        need(llm, "language model")
        text, _, used, ttft, seconds = await text_of(gw.chat([{"role": "user", "content": "Reply with one short sentence about the sea."}],
                                                             model=llm, options={"max_tokens": 40}))
        assert text.strip() and used == llm, (text, used)
        slot = next(s for s in ai.resources.snapshot()["slots"] if s["model"] == llm)
        stats = gw.stats[llm]
        return (f"{len(text)} chars, first text after {ttft:.0f} ms, {stats['tokens_per_s']} tokens/s; "
                f"slot: planned {slot['planMB']:.0f} MB, measured {slot['measuredMB']} MB (None without a GPU)")

    async def ollama_lifecycle():
        need(llm, "language model")
        provider = gw.provider_for(ai.registry.get(llm))
        assert await provider.is_resident(ai.registry.get(llm)), "the model should be resident after a chat"
        await ai.unload(llm, by=OPERATOR)
        for _ in range(40):
            if not await provider.is_resident(ai.registry.get(llm)):
                break
            await asyncio.sleep(0.25)
        else:
            raise AssertionError("Ollama still lists the model as loaded 10 s after the unload")
        assert ai.registry.get(llm).status == "available"
        await ai.load(llm, by=OPERATOR)
        assert await provider.is_resident(ai.registry.get(llm)) and ai.registry.get(llm).status == "loaded"
        return "unloaded (Ollama's /api/ps confirmed it), then loaded again by the operator"

    async def cancel():
        need(llm, "language model")
        for _ in range(3):  # a small model sometimes answers in a few words; the check needs one that is still talking
            stream = gw.chat([{"role": "user", "content": "Write a long, detailed story about a lighthouse keeper."}], model=llm,
                             options={"max_tokens": 400})
            got, finished = 0, True
            async with contextlib.aclosing(stream):
                async for chunk in stream:
                    got += len(chunk.text)
                    if got:
                        finished = False
                        break
            await asyncio.sleep(0.3)
            last = gw.recent[-1]
            if finished or last["status"] == "ok":
                continue
            assert last["status"] == "cancelled" and not gw.active, last
            return f"stopped after the first {got} characters; the request is recorded as cancelled and nothing is left running"
        raise Skip("the model finished before it could be interrupted, three times")

    async def concurrency():
        need(llm, "language model")
        ai.registry.update(llm, {"configuration": dict(ai.registry.get(llm).configuration, maxConcurrency=2)}, by=OPERATOR)
        await ai.unload(llm, by=OPERATOR)  # the limit is read when the model is loaded
        peak = 0

        async def watch():
            nonlocal peak
            while True:
                slot = next((s for s in ai.resources.snapshot()["slots"] if s["model"] == llm), None)
                peak = max(peak, slot["active"] if slot else 0)
                await asyncio.sleep(0.01)

        watcher = asyncio.ensure_future(watch())
        started = time.monotonic()
        answers = await asyncio.gather(*(text_of(gw.chat([{"role": "user", "content": f"Name one colour. ({i})"}], model=llm,
                                                         options={"max_tokens": 12})) for i in range(6)))
        watcher.cancel()
        assert all(a[0].strip() for a in answers) and 1 <= peak <= 2, f"peak in flight: {peak}"
        return f"6 simultaneous requests, limit 2: never more than {peak} in the runtime at once; all answered in {time.monotonic() - started:.1f} s"

    async def tools():
        model = need(tool_llm, "tool-calling model")
        spec = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
                                                  "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
        protocol = await gw.tool_protocol(model)
        _, calls, _, _, _ = await text_of(gw.chat([{"role": "user", "content": "What is the weather in Budapest? Use the tool."}], model=model,
                                                 tools=spec, protocol=protocol, options={"temperature": 0}))
        assert calls and calls[0]["name"] == "get_weather" and "budapest" in json.dumps(calls[0]["args"]).lower(), calls
        return f"protocol '{protocol}': the model called get_weather({json.dumps(calls[0]['args'])})"

    async def openai_adapter():
        need(llm, "language model")
        ai.add_runtime("ollama-v1", "openai-compat", ollama, by=OPERATOR)
        synced = await ai.sync_runtime("ollama-v1", by=OPERATOR)
        served = served_by("ollama-v1", args.llm)
        assert served in synced["models"], synced
        text, _, used, ttft, _ = await text_of(gw.chat([{"role": "user", "content": "Say hello in German."}], model=served, options={"max_tokens": 24}))
        assert text.strip() and used == served
        usage = gw.recent[-1]
        notes = [f"chat streamed ({len(text)} chars, first text after {ttft:.0f} ms, usage {usage['prompt_tokens']}+{usage['completion_tokens']} tokens)"]
        if embed:
            vectors = (await gw.embed(["harbour", "crane"], model=served_by("ollama-v1", args.embed)))["vectors"]
            assert len(vectors) == 2 and len(vectors[0]) > 8
            notes.append(f"embeddings of width {len(vectors[0])}")
        if tool_llm:
            spec = [{"type": "function", "function": {"name": "get_weather", "description": "Get the current weather for a city.",
                                                      "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
            target = served_by("ollama-v1", args.tool_llm)
            ai.registry.update(target, {"capabilities": ["streaming", "chat", "tools"]}, by=OPERATOR)
            _, calls, _, _, _ = await text_of(gw.chat([{"role": "user", "content": "What is the weather in Budapest? Use the tool."}], model=target,
                                                     tools=spec, protocol="native", options={"temperature": 0}))
            assert calls and calls[0]["name"] == "get_weather", calls
            notes.append(f"native tool call get_weather({json.dumps(calls[0]['args'])})")
        return "the same server through its OpenAI-compatible API: " + "; ".join(notes)

    async def embeddings():
        model = need(embed, "embedding model")
        vectors = (await gw.embed(["a ship in the harbour", "a vessel at the dock", "quarterly tax return"], model=model))["vectors"]
        import numpy as np

        v = np.asarray(vectors)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        near, far = float(v[0] @ v[1]), float(v[0] @ v[2])
        assert near > far, (near, far)
        return f"width {v.shape[1]}; similar sentences {near:.2f}, unrelated {far:.2f}"

    spoken = {}

    async def speech(language):
        voice = first("tts", language) or (_ for _ in ()).throw(Skip(f"no Piper voice for '{language}' in the model directory"))
        if not shutil.which("piper"):
            raise Skip("the piper program is not installed")
        started = time.monotonic()
        audio = (await gw.synthesize(SENTENCES[language], model=voice, language=language))["audio"]
        tts_s = time.monotonic() - started
        from jarvis_ai.speech import wav_array

        samples, rate = wav_array(audio)
        seconds = samples.size / rate
        expected = (ai.registry.get(voice).configuration.get("defaultParameters") or {}).get("sampleRate")
        assert rate == expected, f"the WAV says {rate} Hz but the voice produces {expected} Hz"
        assert 1.5 < seconds < 12, f"{seconds:.1f} s of audio for one sentence"
        spoken[language] = audio
        asr = first("asr") or (_ for _ in ()).throw(Skip("synthesis works; no faster-whisper model to listen to it"))
        started = time.monotonic()
        heard = await gw.transcribe(audio, language=language, timestamps=True, model=asr)
        asr_s = time.monotonic() - started
        letters = lambda text: "".join(c for c in text.lower() if c.isalnum() or c == " ")  # noqa: E731
        match = difflib.SequenceMatcher(None, letters(SENTENCES[language]), letters(heard["text"])).ratio()
        # A similarity, not word accuracy: a tiny recogniser mishears words in a sentence that is otherwise clearly the same one.
        assert match >= 0.7, f"heard {heard['text']!r}: only {match:.2f} similar to what was spoken"
        assert heard["segments"] and heard["segments"][-1]["end"] <= seconds + 1.0
        return (f"{voice} spoke {seconds:.1f} s at {rate} Hz in {tts_s:.1f} s; {asr} heard: {heard['text']!r} "
                f"in {asr_s:.1f} s ({seconds / asr_s:.1f}x real time), {match:.2f} similar to the text spoken")

    async def language_detection():
        asr = first("asr") or (_ for _ in ()).throw(Skip("no faster-whisper model"))
        if "de" not in spoken:
            raise Skip("no German recording was produced")
        heard = await gw.transcribe(spoken["de"], model=asr)
        assert heard["language"] == "de", heard
        return f"German speech with no language given was detected as '{heard['language']}' (probability {heard.get('language_probability'):.2f})"

    async def retrieval():
        if ai.rag is None:
            raise Skip("persistent memory is disabled")
        need(llm, "language model")
        switched = ""
        if embed and ai.registry.has(embed):  # switch memory to the real embedding model, without a restart
            ai.assignments.set_workload("embedding", {"model": embed}, by=OPERATOR)
            switched = f"embedder switched at run time to {(await ai.rag.reindex(by=OPERATOR))['embedder']}; "
        await ai.rag.ingest("Crane Three is maintained by Nordhaven Services. The night shift starts at 22:00.", source="cranes.md", by=OPERATOR)
        await ai.rag.ingest("Nordhaven Services reports to Ilse Brandt, whose telephone extension is 4471.", source="org.md", by=OPERATOR)
        await ai.rag.ingest("The canteen serves soup on Mondays.", source="canteen.md", by=OPERATOR)
        found = await ai.rag.retrieve("Who maintains Crane Three?", by=OPERATOR, top_k=1, hops=2)
        sources = [p["source"] for p in found["passages"]]
        assert sources[0] == "cranes.md" and "org.md" in sources, sources
        facts = [f"{f['subject']} — {f['predicate']} — {f['object']}" for f in found["graph"]["facts"]]
        reply = await ai.rag.answer("Who maintains Crane Three?", by=OPERATOR, top_k=2, model=tool_llm if tool_llm and ai.registry.has(tool_llm) else llm)
        assert reply["text"] and "nordhaven" in reply["text"].lower(), reply["text"]
        return (f"{switched}embedder {found['embedder']}; top passage cranes.md, org.md added through the graph; facts: {facts}; "
                f"answer: {reply['text'].strip()[:140]!r} (cited: {[c['source'] for c in reply['citations']]})")

    async def graph_model():
        if ai.rag is None:
            raise Skip("persistent memory is disabled")
        model = need(tool_llm or llm, "language model")
        ai.assignments.set_workload("extraction", {"model": model}, by=OPERATOR)
        text = "Ilse Brandt manages the Pier Seven terminal. The terminal is owned by Nordhaven Services."
        found = await ai.rag.graph.extract(text, method="model", by=OPERATOR)
        triples = [f"{r['subject']} — {r['predicate']} — {r['object']}" for r in found["relations"]]
        note = "" if found["origin"] == "model" else " (the model's reply did not validate, so the pattern extractor was used — the designed fallback)"
        assert found["entities"], found
        return f"origin: {found['origin']}{note}; relations: {triples}"

    async def vision():
        if not args.vision:
            raise Skip("no vision model given (--vision)")
        if not shutil.which("ffmpeg"):
            raise Skip("ffmpeg is needed to draw the test image")
        png = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=256x256", "-frames:v", "1", "-f", "image2pipe",
                              "-vcodec", "png", "-"], capture_output=True, check=True).stdout
        notes = []
        native = need("ollama/" + args.vision, "vision model")
        assert ai.registry.get(native).category == "multimodal", "Ollama reports this model as a vision model; it should be registered as one"
        for label, model in (("Ollama's own API", native), ("the OpenAI-compatible API", served_by("ollama-v1", args.vision))):
            if model is None:
                continue
            ai.registry.update(model, {"category": "multimodal", "capabilities": ["chat", "vision"]}, by=OPERATOR)
            seen = await ai.multimodal.analyze_image(png, task="describe", model=model)
            assert "red" in seen["text"].lower(), seen["text"]
            notes.append(f"through {label} it answered {seen['text'].strip()[:60]!r}")
        return f"{args.vision} was shown a red square; " + "; ".join(notes)

    async def video():
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise Skip("ffmpeg and ffprobe are not installed")
        if "en" not in spoken or not first("asr"):
            raise Skip("needs an English Piper voice and a faster-whisper model for the sound track")
        with tempfile.TemporaryDirectory(dir=args.home) as folder:
            wav, clip = os.path.join(folder, "speech.wav"), os.path.join(folder, "clip.mp4")
            with open(wav, "wb") as out:
                out.write(spoken["en"])
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=320x240:d=3:r=10", "-f", "lavfi", "-i",
                            "testsrc=s=320x240:d=5:r=10", "-i", wav, "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v];[2:a]adelay=3000[a]",
                            "-map", "[v]", "-map", "[a]", "-c:v", "mpeg4", "-c:a", "aac", clip], capture_output=True, check=True)
            vision_model = served_by("ollama-v1", args.vision) if args.vision else None
            if vision_model is None:  # the sound-track half is still real; the picture half needs a vision model
                film = await _timeline_without_vision(ai, clip)
            else:
                film = await ai.multimodal.analyze_video_timeline(clip, model=vision_model, language="en", summarize=False)
        scenes = film["scenes"]
        assert len(scenes) == 2 and abs(scenes[0]["end"] - 3.0) < 0.3, scenes
        assert not scenes[0]["speech"] and scenes[1]["speech"], "the sentence starts at 3 s, so it belongs to the second scene"
        said = " ".join(x["text"] for x in scenes[1]["speech"])
        assert "tuesday" in said.lower() and abs(scenes[1]["speech"][0]["start"] - 3.0) < 0.5, scenes[1]["speech"]
        return (f"cut found at {scenes[0]['end']} s; speech placed in scene 2 ({scenes[1]['speech'][0]['start']} s): {said!r}; "
                f"picture described by {film['vision_model'] or 'no model (none given)'}")

    async def offline():
        need(llm, "language model")
        ai.configure({"offline_strict": True}, by=OPERATOR)
        try:
            text, *_ = await text_of(gw.chat([{"role": "user", "content": "Say yes."}], model=llm, options={"max_tokens": 8}))
            assert text.strip(), "a local model must still answer in offline-strict mode"
            try:
                ai.add_runtime("cloud", "openai-compat", "https://api.example.com", by=OPERATOR)
                raise AssertionError("a remote runtime was accepted in offline-strict mode")
            except OfflineViolation:
                pass
            ai.registry.quarantine(llm, "validation: simulate an unusable model", by=OPERATOR)
            try:
                await text_of(gw.chat([{"role": "user", "content": "hi"}], model="ghost-model-that-does-not-exist"))
                raise AssertionError("a request for an unknown model was answered")
            except AIError as exc:
                refused = type(exc).__name__
            finally:
                ai.registry.release(llm, by=OPERATOR)
        finally:
            ai.configure({"offline_strict": False}, by=OPERATOR)
        return f"local model answered; remote runtime refused; unknown model refused with {refused} (fail closed); {len(ai.policy.violations)} refusals recorded"

    def by_backend(category, backend):
        return next((m.id for m in ai.registry.list(category=category) if m.backend == backend and m.files.get("path")), None)

    async def onnx():
        import numpy as np

        embedder = by_backend("embedding", "onnxruntime") or (_ for _ in ()).throw(Skip("no ONNX embedding model in the model directory"))
        v = np.asarray((await gw.embed(["a ship in the harbour", "a vessel at the dock", "quarterly tax return"], model=embedder))["vectors"])
        near, far = float(v[0] @ v[1]), float(v[0] @ v[2])
        assert near > far + 0.2, (near, far)
        detail = gw.provider_for(ai.registry.get(embedder))._models[embedder].providers[0]
        notes = [f"{embedder} on {detail}: width {v.shape[1]}, similar {near:.2f}, unrelated {far:.2f}"]
        ranker = by_backend("reranker", "onnxruntime")
        if ranker:
            rows = (await gw.rerank("When is the crane serviced?", ["Pancakes need flour.", "The crane is serviced every second Tuesday.",
                                                                    "Budapest lies on the Danube."], model=ranker))["results"]
            assert rows[0]["index"] == 1 and rows[0]["score"] > 0.5 > rows[1]["score"], rows
            notes.append(f"{ranker} ranked the right passage first ({rows[0]['score']:.3f} against {rows[1]['score']:.3f})")
        return "; ".join(notes)

    async def transformers():
        model = next((m.id for m in ai.registry.list(category="llm") if m.format == "safetensors" and m.files.get("kind") == "directory"), None)
        if model is None:
            raise Skip("no safetensors language model directory in the model directory")
        if not (await gw.providers["transformers"].health()).ok:
            raise Skip("torch and transformers are not installed")
        text, _, used, ttft, seconds = await text_of(gw.chat([{"role": "user", "content": "Name the capital of France in one word."}],
                                                             model=model, options={"max_tokens": 24, "temperature": 0}))
        assert "paris" in text.lower() and used == model, (text, used)
        done = gw.recent[-1]
        stream = gw.chat([{"role": "user", "content": "Count from one to two hundred in words."}], model=model, options={"max_tokens": 200})
        async for chunk in stream:
            if chunk.text:
                gw.cancel(next(iter(gw.active)))
                break
        try:
            async for _ in stream:
                pass
        except JarvisError:
            pass
        assert gw.recent[-1]["status"] == "cancelled", gw.recent[-1]
        slot = next(s for s in ai.resources.snapshot()["slots"] if s["model"] == model)
        return (f"{model} in-process ({slot.get('detail') or 'loaded'}): {text.strip()!r}, {done['completion_tokens']} tokens at "
                f"{done['tokens_per_s']} tokens/s after loading; a second generation was cancelled mid-answer")

    async def speakers():
        import numpy as np

        from jarvis_ai.speech import resample, wav_array, wav_bytes

        voiceprint = next((m.id for m in ai.registry.list(category="audio") if "speaker-embedding" in m.capabilities), None)
        if voiceprint is None:
            raise Skip("no speaker-embedding model in the model directory")
        english, german = first("tts", "en"), first("tts", "de")
        if not (english and german and shutil.which("piper")):
            raise Skip("needs two Piper voices (English and German) to play two speakers")

        async def say(voice, text):
            samples, rate = wav_array((await gw.synthesize(text, model=voice))["audio"])
            return resample(samples, rate, 16000)
        a1 = await say(english, "Good morning. The harbour crane is serviced every second Tuesday, and the report is due on Friday.")
        b1 = await say(german, "Guten Morgen. Der Hafenkran wird jeden zweiten Dienstag gewartet, der Bericht ist am Freitag fällig.")
        a2 = await say(english, "Thank you. I will send the maintenance plan to the whole team this afternoon.")
        b2 = await say(german, "Sehr gut. Bitte schicken Sie mir auch die Liste der Ersatzteile.")
        gap = np.zeros(8000, dtype=np.float32)
        talk = wav_bytes(np.concatenate([a1, gap, b1, gap, a2, gap, b2]), 16000)
        started = time.monotonic()
        result = await ai.speakers.diarize(talk)
        took = time.monotonic() - started
        order = [t["speaker"] for t in result["turns"]]
        assert order == ["speaker 1", "speaker 2", "speaker 1", "speaker 2"], result["turns"]
        try:
            await ai.speakers.enroll("Second Voice", wav_bytes(b1, 16000), consent=False, by=OPERATOR)
            raise AssertionError("a voice was enrolled without consent")
        except JarvisError:
            pass
        await ai.speakers.enroll("Second Voice", wav_bytes(b1, 16000), consent=True, by=OPERATOR)
        try:
            await ai.speakers.identify(wav_bytes(b2, 16000))
            raise AssertionError("identification ran while it was switched off")
        except JarvisError:
            pass
        ai.speakers.set_identification(True, by=OPERATOR)
        try:
            known = await ai.speakers.identify(wav_bytes(b2, 16000))
            stranger = await ai.speakers.identify(wav_bytes(a2, 16000))
            named = [s["speaker"] for s in (await ai.speakers.diarize(talk))["speakers"]]
        finally:
            ai.speakers.set_identification(False, by=OPERATOR)
            ai.speakers.forget("Second Voice", by=OPERATOR)
        assert known["speaker"] == "Second Voice" and stranger["speaker"] is None and named == ["speaker 1", "Second Voice"], (known, stranger, named)
        return (f"{voiceprint}: four turns by two voices found in order in {took:.1f} s for {result['duration_s']:.0f} s of audio; enrolment "
                f"refused without consent; identification refused while off; once on, a new sentence by the enrolled voice matched "
                f"({known['score']}) and the other voice did not; voiceprint deleted afterwards")

    async def document_files():
        import io
        import zipfile

        if ai.rag is None:
            raise Skip("persistent memory is disabled")
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("word/document.xml", '<?xml version="1.0"?><w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/'
                             '2006/main"><w:body><w:p><w:r><w:t>Gantry Nine is inspected by Kestrel Marine every April.</w:t></w:r></w:p>'
                             '</w:body></w:document>')
        word = await ai.documents.ingest(buffer.getvalue(), "gantry.docx", by=OPERATOR)
        page = await ai.documents.ingest(b"<html><head><title>Tugs</title></head><body><h1>Tug roster</h1><script>x()</script>"
                                         b"<p>The tug Marlin is operated by Kestrel Marine.</p></body></html>", "tugs.html", by=OPERATOR)
        notes = [f"Word: {word['chunks']} chunk, {word['graph']['relations']} relation", f"HTML: title {page.get('title')!r}"]
        try:
            import pypdf  # noqa: F401

            from tests.ai.test_extensions import pdf
            sheet = await ai.documents.ingest(pdf(["Berth Four is dredged by Kestrel Marine in October."]), "berth.pdf", by=OPERATOR)
            notes.append(f"PDF: {sheet['pages']} page")
        except ImportError:
            notes.append("PDF: skipped (pypdf is not installed)")
        found = await ai.rag.retrieve("Who inspects Gantry Nine?", by=OPERATOR, top_k=1, hops=2)
        sources = [p["source"] for p in found["passages"]]
        assert sources[0] == "gantry.docx" and "tugs.html" in sources, sources  # the second through the graph, by way of Kestrel Marine
        return "; ".join(notes) + f"; question answered from {sources[0]}, with {sources[1:]} reached through the graph"

    async def text_workloads():
        model = need(tool_llm or llm, "language model")
        for workload in ("translation", "extraction", "summarization"):
            ai.assignments.set_workload(workload, {"model": model}, by=OPERATOR)
        german = await ai.text.translate("The ship arrives on Monday.", target="de")
        assert german["text"] and any(w in german["text"].lower() for w in ("schiff", "montag")), german["text"]
        schema = {"type": "object", "required": ["name", "extension"], "properties": {"name": {"type": "string"}, "extension": {"type": "string"}}}
        fields = await ai.text.extract("Please call Ilse Brandt on extension 4471 about the crane.", schema)
        assert fields["valid"] and "4471" in str(fields["data"]["extension"]) and "brandt" in fields["data"]["name"].lower(), fields
        label = await ai.text.classify("The crane broke down again and nobody answered the phone.", ["praise", "complaint", "question"])
        assert label["label"] == "complaint", label
        return (f"{model}: translated to {german['text'].strip()!r}; extracted {fields['data']} (schema-valid"
                f"{', after escalation' if fields['escalated'] else ''}); classified as '{label['label']}'")

    async def agents():
        from jarvis_ai.routing import AGENT_WORKLOADS

        need(llm, "language model")
        before = ai.assignments.get()
        answered = {}
        try:
            for agent in AGENT_WORKLOADS:
                ai.assignments.set_agent(agent, {"primary": llm}, by=OPERATOR)
            for agent in AGENT_WORKLOADS:
                text, _, used, _, _ = await text_of(gw.chat([{"role": "user", "content": "Reply with the single word: ready"}],
                                                           model=f"@agent/{agent}", context={"principal": f"agent:{agent}"},
                                                           options={"max_tokens": 8}))
                assert text.strip() and ai.registry.has(used), (agent, text, used)
                record = gw.recent[-1]
                assert record["agent"] == agent and record["model"] == llm, record
                answered[agent] = used
        finally:
            for agent in AGENT_WORKLOADS:
                ai.assignments.set_agent(agent, before["agents"].get(agent), by=OPERATOR)
        return f"all {len(answered)} agents answered through their assigned local model ({llm}); each request is recorded under its agent"

    async def recovery():
        need(llm, "language model")
        ai.add_runtime("dead", "openai-compat", "http://127.0.0.1:9", by=OPERATOR)  # nothing listens there
        ai.registry.register({"id": "dead/model", "name": "model", "category": "llm", "format": "served", "provider": "openai-compat",
                              "capabilities": ["chat"], "runtime": {"backend": "openai-compat", "provider": "dead", "served_name": "model",
                                                                    "endpoint": "http://127.0.0.1:9"}}, by=OPERATOR)
        before = ai.assignments.get()["workloads"].get("general")
        ai.assignments.set_workload("general", {"model": "dead/model", "fallback": [llm]}, by=OPERATOR)
        try:
            text, _, used, _, _ = await text_of(gw.chat([{"role": "user", "content": "Say yes."}], model="@default", options={"max_tokens": 8}))
            assert text.strip() and used == llm, (text, used)
            state = ai.registry.get("dead/model").status
            route = ai.router.route("@default", messages=[{"role": "user", "content": "x"}])
            again, _, used2, _, _ = await text_of(gw.chat([{"role": "user", "content": "Say yes."}], model="@default", options={"max_tokens": 8}))
            assert again.strip() and used2 == llm
        finally:
            ai.assignments.set_workload("general", before, by=OPERATOR)
            ai.remove_runtime("dead", by=OPERATOR)
            ai.registry.remove("dead/model", by=OPERATOR)
        return (f"the assigned model's runtime was down: the request was answered by the fallback {used}; the dead model is now '{state}' and "
                f"the router's first choice is {route.candidates[0].manifest.id}; the next request went straight to the fallback")

    async def voice_turn():
        asr, voice = first("asr"), first("tts", "en")
        if "en" not in spoken or not (asr and voice):
            raise Skip("needs an English recording, a faster-whisper model and a Piper voice")
        need(llm, "language model")
        started = time.monotonic()
        heard = await gw.transcribe(spoken["en"], language="en", model=asr)
        t_asr = time.monotonic() - started
        sentence, t_first, t_sentence = "", None, None
        async for chunk in gw.chat([{"role": "system", "content": "Answer in one short sentence."}, {"role": "user", "content": heard["text"]}],
                                   model=llm, options={"max_tokens": 48}):
            if chunk.text and t_first is None:
                t_first = time.monotonic() - started
            sentence += chunk.text
            if any(mark in sentence for mark in ".!?") and len(sentence) > 8:
                t_sentence = time.monotonic() - started
                gw.cancel(next(iter(gw.active), ""))  # the first sentence is enough to start speaking
                break
        assert sentence.strip(), "the model said nothing"
        audio = (await gw.synthesize(sentence.strip(), model=voice))["audio"]
        total = time.monotonic() - started
        assert len(audio) > 2000
        return (f"speech in → first audio out: {total:.2f} s (recognition {t_asr:.2f} s, first token at {t_first:.2f} s, first sentence at "
                f"{(t_sentence or total):.2f} s, synthesis {total - (t_sentence or t_first):.2f} s); all on CPU unless a GPU is listed above")

    with ConnectionWatch() as watch:
        await check("hardware detection", hardware)
        await check("model discovery (header-only scan)", discovery)
        await check("Ollama: streaming chat through the gateway", ollama_chat)
        await check("Ollama: unload and reload one model", ollama_lifecycle)
        await check("cancellation stops generation", cancel)
        await check("admission limit under concurrency", concurrency)
        await check("Ollama: native tool calling", tools)
        await check("Ollama: embeddings", embeddings)
        await check("OpenAI-compatible adapter (same server, /v1)", openai_adapter)
        for language in ("en", "de", "hu"):
            await check(f"Piper → faster-whisper round trip ({language})", lambda language=language: speech(language))
        await check("automatic language detection", language_detection)
        await check("retrieval with knowledge graph, real embeddings and a real answer", retrieval)
        await check("knowledge-graph extraction by a real model", graph_model)
        await check("vision model through the gateway", vision)
        await check("video timeline with real ffmpeg and real speech recognition", video)
        await check("ONNX Runtime: embeddings and reranking in-process", onnx)
        await check("Transformers: in-process generation and cancellation", transformers)
        await check("speaker diarization, and identification only with consent", speakers)
        await check("document files into the library (Word, HTML, PDF)", document_files)
        await check("text workloads: translation, extraction, classification", text_workloads)
        await check("all ten agents answer through assigned local models", agents)
        await check("model failure and recovery", recovery)
        await check("voice turn latency", voice_turn)
        await check("offline-strict fails closed", offline)

        async def sovereignty():
            assert not watch.external, f"connections left this machine: {sorted(set(watch.external))}"
            return f"{watch.local} connections were opened during the run, all to loopback addresses"

        await check("no connection left this machine", sovereignty)
    await rt.close()
    counts = {s: sum(r["status"] == s for r in results) for s in ("pass", "FAIL", "skip")}
    print(f"\n{counts['pass']} passed, {counts['FAIL']} failed, {counts['skip']} skipped")
    return {"results": results, "summary": counts, "gpu": bool(ai.hardware()["gpus"]), "ollama": ollama}


async def _timeline_without_vision(ai, clip: str) -> dict:
    """The video timeline with the picture described by nothing — used when no vision model was given."""
    class Blind:
        def __init__(self, gateway):
            self._gateway = gateway

        def __getattr__(self, name):
            return getattr(self._gateway, name)

        async def describe(self, images, prompt, **kwargs):
            return {"text": None, "model": None}

    service = type(ai.multimodal)(Blind(ai.gateway))
    return await service.analyze_video_timeline(clip, language="en", summarize=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--home", required=True, help="a Jarvis home directory; its models/ folder is scanned")
    parser.add_argument("--llm", required=True, help="an Ollama model that is already pulled, e.g. smollm2:360m")
    parser.add_argument("--tool-llm", help="an Ollama model that supports tool calling")
    parser.add_argument("--embed", help="an Ollama embedding model")
    parser.add_argument("--vision", help="an Ollama vision model")
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--json", help="write the report to this file")
    args = parser.parse_args()
    report = asyncio.run(run(args))
    if args.json:
        with open(args.json, "w", encoding="utf-8") as out:
            json.dump(report, out, indent=2, ensure_ascii=False)
    return 1 if report["summary"]["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
