"""Control API routes for the Local AI studio (hardware, models, assignments, runtimes, speech, benchmarks).

Reads return what the kernel's own registries and monitors hold. Writes are
performed by the same services inference uses, as the ``operator`` principal
(each service checks that itself), and are written to the governance ledger
before they take effect when the Pantheon is enabled.
"""

import asyncio
import base64
import time

from jarvis_agents.runtime import OPERATOR
from jarvis_ai.contracts import AGENT_SLOTS, CATEGORIES, LIFECYCLE, PROFILES, WORKLOADS
from jarvis_ai.providers.process import TEMPLATES
from jarvis_ai.routing import AGENT_WORKLOADS
from jarvis_ai.speech import describe_speech
from jarvis_core.errors import JarvisError, NotFound, SchemaValidationError

MAX_UPLOAD = 24 * 2**20


class Unavailable(JarvisError):
    code = "unavailable"


def _need(body: dict, *names: str) -> list:
    missing = [n for n in names if body.get(n) in (None, "")]
    if missing:
        raise SchemaValidationError(f"missing field(s): {', '.join(missing)}")
    return [body[n] for n in names]


def _blob(value, what: str) -> bytes:
    try:
        data = base64.b64decode(value or "", validate=True)
    except ValueError:
        raise SchemaValidationError(f"{what} must be base64") from None
    if not data or len(data) > MAX_UPLOAD:
        raise SchemaValidationError(f"{what} is empty or larger than 24 MB")
    return data


class LocalAIAPI:
    def __init__(self, api):
        self.rt = api.rt
        self._jobs: dict = {}
        self._tasks: set = set()
        r = api._route
        r("GET", "/api/ai", self.overview)
        r("POST", "/api/ai/settings", self.settings)
        r("GET", "/api/ai/hardware", self.hardware)
        r("GET", "/api/ai/models", self.models)
        r("POST", "/api/ai/models", self.register)
        r("GET", "/api/ai/model", self.model)
        r("POST", "/api/ai/model/{verb}", self.model_action)
        r("POST", "/api/ai/scan", self.scan)
        r("POST", "/api/ai/acquire", self.acquire)
        r("GET", "/api/ai/assignments", self.assignments)
        r("POST", "/api/ai/assignments/{kind}", self.assign)
        r("POST", "/api/ai/route", self.route)
        r("GET", "/api/ai/runtimes", self.runtimes)
        r("POST", "/api/ai/runtimes", self.add_runtime)
        r("DELETE", "/api/ai/runtimes/{id}", self.remove_runtime)
        r("POST", "/api/ai/runtimes/{id}/{verb}", self.runtime_action)
        r("GET", "/api/ai/inference", self.inference)
        r("POST", "/api/ai/inference/{id}/cancel", self.cancel)
        r("GET", "/api/ai/speech", self.speech)
        r("POST", "/api/ai/speech/profiles", self.save_profile)
        r("POST", "/api/ai/speech/profiles/{id}/{verb}", self.profile_action)
        r("POST", "/api/ai/speech/synthesize", self.synthesize)
        r("POST", "/api/ai/speech/transcribe", self.transcribe)
        r("GET", "/api/ai/speakers", self.speakers)
        r("POST", "/api/ai/speakers/{verb}", self.speaker_action)
        r("POST", "/api/ai/text/{verb}", self.text)
        r("GET", "/api/ai/benchmarks", self.benchmarks)
        r("POST", "/api/ai/benchmarks", self.benchmark)
        r("POST", "/api/ai/vision", self.vision)
        r("POST", "/api/ai/image", self.image)
        r("POST", "/api/ai/documents", self.ingest)
        r("POST", "/api/ai/retrieve", self.retrieve)
        r("POST", "/api/ai/reindex", self.reindex)
        r("GET", "/api/ai/graph", self.graph)
        r("POST", "/api/ai/audio", self.audio)
        r("POST", "/api/ai/video", self.video)
        r("POST", "/api/ai/spatial/{kind}", self.spatial)

    @property
    def ai(self):
        if self.rt.ai is None:
            raise Unavailable("local AI is disabled (ai.enabled = false)")
        return self.rt.ai

    def _audit(self, action: str, **detail) -> None:
        if self.rt.pantheon is not None:
            self.rt.pantheon.governance.ledger.append("operator.action", OPERATOR, dict(detail, action=action))

    # -- overview and settings ---------------------------------------------
    async def overview(self, q, b):
        ai = self.ai
        data = ai.snapshot()
        data["counts"] = {}
        for manifest in ai.registry.list():
            data["counts"][manifest.category] = data["counts"].get(manifest.category, 0) + 1
        data["settings_history"] = [h for key in ("offline_strict", "allow_external", "allow_downloads", "profile")
                                    for h in ({**row, "key": key} for row in ai.settings.history(key, 5))]
        data["profiles"] = list(PROFILES)
        data["config"] = {"allow_launch": ai.cfg.allow_launch, "launchers": list(ai.cfg.launchers), "model_dirs": ai.model_dirs,
                          "verify_checksums": ai.cfg.verify_checksums, "escalation": ai.cfg.escalation}
        return data

    async def settings(self, q, b):
        if not b:
            raise SchemaValidationError("no settings given")
        self._audit("ai.settings", changes=b)
        return self.ai.configure(b, by=OPERATOR)

    async def hardware(self, q, b):
        ai = self.ai
        data = ai.hardware()
        data["history"] = ai.monitor.history[-120:]
        data["resources"] = ai.resources.snapshot()
        data["thresholds"] = {"vram_critical": ai.cfg.vram_critical, "gpu_saturated": ai.cfg.gpu_saturated,
                              "temperature_limit_c": ai.cfg.temperature_limit_c, "vram_reserve_mb": ai.cfg.vram_reserve_mb}
        return data

    # -- models ------------------------------------------------------------
    async def models(self, q, b):
        ai = self.ai
        return {"models": ai.models(), "aliases": ai.registry.aliases(), "duplicates": ai.registry.duplicates(), "last_scan": ai.last_scan,
                "categories": list(CATEGORIES), "lifecycle": list(LIFECYCLE), "dirs": ai.model_dirs}

    async def register(self, q, b):
        self._audit("ai.model.register", model=b.get("id") or b.get("name"))
        return self.ai.registry.register(b, by=OPERATOR).to_dict()

    async def model(self, q, b):
        ai = self.ai
        (model_id,) = _need(q, "id")
        manifest = ai.registry.get(ai.registry.resolve(model_id))
        data = next(m for m in ai.models() if m["id"] == manifest.id)
        data["versions"] = ai.registry.versions(manifest.id)
        data["aliases"] = [alias for alias, target in ai.registry.aliases().items() if target == manifest.id]
        data["benchmark_history"] = ai.benchmarks.history(manifest.id, 10)
        data["slot"] = next((s for s in ai.resources.snapshot()["slots"] if s["model"] == manifest.id), None)
        used = ai.assignments.get()
        data["assigned_to"] = ([f"workload:{w}" for w, e in used["workloads"].items() if manifest.id in [e.get("model")] + list(e.get("fallback") or [])]
                               + [f"{a}:{slot}" for a, e in used["agents"].items() for slot in AGENT_SLOTS if e.get(slot) == manifest.id])
        return data

    async def model_action(self, q, b, verb):
        ai = self.ai
        (model_id,) = _need(b, "id")
        model_id = ai.registry.get(ai.registry.resolve(model_id)).id
        self._audit(f"ai.model.{verb}", model=model_id, reason=b.get("reason"))
        registry = ai.registry
        if verb == "validate":
            problem = await asyncio.get_running_loop().run_in_executor(None, lambda: registry.validate(model_id, deep=True))
            return {"model": model_id, "problem": problem, "status": registry.get(model_id).status}
        if verb == "quarantine":
            registry.quarantine(model_id, b.get("reason") or "quarantined by operator", by=OPERATOR)
        elif verb == "release":
            registry.release(model_id, by=OPERATOR, note=b.get("reason", ""))
        elif verb == "deprecate":
            registry.deprecate(model_id, by=OPERATOR, replacement=b.get("replacement"))
        elif verb == "restore":
            registry.transition(model_id, "available", reason="restored by operator")
        elif verb == "remove":
            registry.remove(model_id, by=OPERATOR)
            return {"removed": model_id}
        elif verb == "update":
            registry.update(model_id, b.get("changes") or {}, by=OPERATOR, note=b.get("note", "edited in the studio"))
        elif verb == "rollback":
            registry.rollback(model_id, int(_need(b, "revision")[0]), by=OPERATOR)
        elif verb == "alias":
            registry.alias(_need(b, "alias")[0], None if b.get("remove") else model_id, by=OPERATOR)
        elif verb == "load":
            await ai.load(model_id, by=OPERATOR)
        elif verb == "unload":
            await ai.unload(model_id, by=OPERATOR)
        elif verb in ("pin", "unpin"):
            ai.resources.pin(model_id, verb == "pin")
        else:
            raise NotFound(f"unknown model action '{verb}'")
        return await self.model({"id": model_id}, {})

    async def scan(self, q, b):
        self._audit("ai.scan")
        return await self.ai.scan(by=OPERATOR)

    async def acquire(self, q, b):
        url, sha256 = _need(b, "url", "sha256")
        self._audit("ai.acquire", url=url, sha256=sha256)
        return await self.ai.acquire(url, sha256=sha256, by=OPERATOR, filename=b.get("filename"))

    # -- assignments and routing ---------------------------------------------
    async def assignments(self, q, b):
        ai = self.ai
        agents = self.rt.pantheon.registry.ids() if self.rt.pantheon is not None else list(AGENT_WORKLOADS)
        return {"assignments": ai.assignments.get(), "history": ai.assignments.history()[:15], "workloads": dict(WORKLOADS),
                "slots": list(AGENT_SLOTS), "agents": agents, "leanings": {a: list(AGENT_WORKLOADS.get(a, ())) for a in agents},
                "recommended": ai.router.recommend(agents), "profile": ai.router.profile, "default_model": ai.default_model,
                "models": [{"id": m.id, "category": m.category, "status": m.status} for m in ai.registry.list()],
                "effective": {a: [c.to_dict() for c in ai.router.route(f"@agent/{a}").candidates[:3]] for a in agents}}

    async def assign(self, q, b, kind):
        ai = self.ai
        self._audit(f"ai.assign.{kind}", target=b.get("workload") or b.get("agent") or b.get("version"), entry=b.get("entry"))
        if kind == "workload":
            ai.assignments.set_workload(_need(b, "workload")[0], b.get("entry"), by=OPERATOR)
        elif kind == "agent":
            ai.assignments.set_agent(_need(b, "agent")[0], b.get("entry"), by=OPERATOR)
        elif kind == "rollback":
            ai.assignments.rollback(int(_need(b, "version")[0]), by=OPERATOR)
        elif kind == "recommended":  # apply the suggestion as a whole; still just ordinary, reversible assignments
            agents = self.rt.pantheon.registry.ids() if self.rt.pantheon is not None else list(AGENT_WORKLOADS)
            ai.assignments.apply(ai.router.recommend(agents), by=OPERATOR, note="recommended assignments")
        else:
            raise NotFound(f"unknown assignment kind '{kind}'")
        return await self.assignments(q, {})

    async def route(self, q, b):
        """Explain, without running anything, which models a request would be offered to and why."""
        messages = [{"role": "user", "content": b.get("text") or ""}]
        return self.ai.router.route(b.get("model") or "@default", messages=messages, agent=b.get("agent") or None,
                                    purpose=b.get("purpose") or None, language=b.get("language") or None).to_dict()

    # -- runtimes ------------------------------------------------------------
    async def runtimes(self, q, b):
        ai = self.ai
        return {"runtimes": await ai.health(), "managed": ai.runtimes.list(), "templates": {k: " ".join(v) for k, v in TEMPLATES.items()},
                "allow_launch": ai.cfg.allow_launch, "launchers": list(ai.cfg.launchers), "mode": ai.policy.mode(),
                "backends": ["vllm", "llama-cpp", "tensorrt-llm", "triton", "triton-kserve", "ollama", "openai-compat", "faster-whisper", "piper"]}

    async def add_runtime(self, q, b):
        name, endpoint = _need(b, "name", "endpoint")
        self._audit("ai.runtime.add", runtime=name, endpoint=endpoint)
        entry = self.ai.add_runtime(name, b.get("backend") or "openai-compat", endpoint, by=OPERATOR)
        try:
            entry["sync"] = await self.ai.sync_runtime(name, by=OPERATOR)
        except JarvisError as exc:
            entry["sync"] = {"error": str(exc)}
        return entry

    async def remove_runtime(self, q, b, id):
        self._audit("ai.runtime.remove", runtime=id)
        self.ai.remove_runtime(id, by=OPERATOR)

    async def runtime_action(self, q, b, id, verb):
        ai = self.ai
        self._audit(f"ai.runtime.{verb}", runtime=id, model=b.get("model"))
        if verb == "sync":
            return await ai.sync_runtime(id, by=OPERATOR)
        if verb == "launch":
            model, backend = _need(b, "model", "backend")
            return await ai.launch(id, model, backend, by=OPERATOR, devices=b.get("devices"))
        if verb == "stop":
            await ai.runtimes.stop(id, by_admin=True)
            return ai.runtimes.status(id)
        if verb == "restart":
            return await ai.runtimes.restart(id, by_admin=True)
        if verb == "log":
            return {"log": self.rt.obs.redactor.redact(ai.runtimes.log(id))}
        raise NotFound(f"unknown runtime action '{verb}'")

    async def inference(self, q, b):
        return self.ai.gateway.snapshot()

    async def cancel(self, q, b, id):
        self._audit("ai.inference.cancel", request=id)
        if not self.ai.gateway.cancel(id):
            raise NotFound("that request is not running")

    # -- speech --------------------------------------------------------------
    async def speech(self, q, b):
        data = describe_speech(self.ai)
        speech = self.rt.services.get("speech")
        data["engines"] = speech.providers.describe() if speech is not None and hasattr(speech, "providers") else []
        return data

    async def save_profile(self, q, b):
        (name,) = _need(b, "name")
        self._audit("ai.voice.save", profile=name)
        return self.ai.voice.save(name, b.get("values") or {}, by=OPERATOR)

    async def profile_action(self, q, b, id, verb):
        self._audit(f"ai.voice.{verb}", profile=id)
        if verb == "activate":
            return self.ai.voice.activate(id, by=OPERATOR)
        if verb == "delete":
            return self.ai.voice.delete(id, by=OPERATOR)
        raise NotFound(f"unknown profile action '{verb}'")

    async def synthesize(self, q, b):
        (text,) = _need(b, "text")
        if len(text) > 600:
            raise SchemaValidationError("the test sentence is limited to 600 characters")
        profile = self.ai.voice.active()
        started = time.monotonic()
        result = await self.ai.gateway.synthesize(text, voice=b.get("voice") or profile["voice"], speed=float(b.get("speed") or profile["speed"]),
                                                  language=profile["language"], model=b.get("model") or profile["tts_model"])
        return {"audio": base64.b64encode(result["audio"]).decode(), "format": "wav", "model": result["model"],
                "ms": round((time.monotonic() - started) * 1000.0, 1)}

    async def transcribe(self, q, b):
        profile = self.ai.voice.active()
        started = time.monotonic()
        audio = _blob(b.get("audio"), "audio")
        result = await self.ai.gateway.transcribe(audio, language=b.get("language") or profile["language"],
                                                  timestamps=True, model=b.get("model") or profile["asr_model"])
        if b.get("diarize"):
            voices = await self.ai.speakers.diarize(audio, segments=result.get("segments") or None,
                                                    max_speakers=int(b["max_speakers"]) if b.get("max_speakers") else None)
            result = dict(result, segments=voices.get("segments", result.get("segments")), speakers=voices["speakers"],
                          turns=voices["turns"], speaker_model=voices["model"])
        return dict(result, ms=round((time.monotonic() - started) * 1000.0, 1))

    async def speakers(self, q, b):
        return self.ai.speakers.describe()

    async def speaker_action(self, q, b, verb):
        speakers = self.ai.speakers
        if verb == "diarize":
            return await speakers.diarize(_blob(b.get("audio"), "audio"), model=b.get("model"),
                                          max_speakers=int(b["max_speakers"]) if b.get("max_speakers") else None)
        if verb == "identify":
            return await speakers.identify(_blob(b.get("audio"), "audio"), model=b.get("model"))
        if verb == "enroll":
            (name,) = _need(b, "name")
            self._audit("ai.speaker.enroll", name=name, consent=b.get("consent") is True)  # the recording itself is never logged
            return await speakers.enroll(name, _blob(b.get("audio"), "audio"), consent=b.get("consent"), by=OPERATOR, model=b.get("model"))
        if verb == "forget":
            (name,) = _need(b, "name")
            self._audit("ai.speaker.forget", name=name)
            speakers.forget(name, by=OPERATOR)
            return speakers.describe()
        if verb == "identification":
            self._audit("ai.speaker.identification", enabled=bool(b.get("enabled")))
            speakers.set_identification(bool(b.get("enabled")), by=OPERATOR)
            return speakers.describe()
        raise NotFound(f"unknown speaker action '{verb}'")

    async def text(self, q, b, verb):
        """Translation, summarisation, classification and structured extraction on the assigned local models."""
        service = self.ai.text
        (text,) = _need(b, "text")
        if verb == "translate":
            return await service.translate(text, target=_need(b, "target")[0], source=b.get("source"), model=b.get("model"))
        if verb == "summarize":
            return await service.summarize(text, sentences=int(b.get("sentences") or 3), language=b.get("language"), model=b.get("model"))
        if verb == "classify":
            return await service.classify(text, b.get("labels"), model=b.get("model"))
        if verb == "extract":
            return await service.extract(text, _need(b, "schema")[0], instructions=b.get("instructions"), model=b.get("model"))
        raise NotFound(f"unknown text operation '{verb}'")

    # -- benchmarks ----------------------------------------------------------
    async def benchmarks(self, q, b):
        ai = self.ai
        history = ai.benchmarks.history(q.get("model") or None, 60)
        jobs = [dict(job, model=model) for model, job in self._jobs.items()]
        return {"history": history, "running": ai.benchmarks.running, "jobs": jobs,
                "models": [{"id": m.id, "category": m.category, "status": m.status} for m in ai.registry.list()],
                "compare": {kind: ai.benchmarks.compare(sorted({r["model"] for r in history if r["kind"] == kind and ai.registry.has(r["model"])}), kind)
                            for kind in sorted({r["kind"] for r in history})}}

    async def benchmark(self, q, b):
        """Start a benchmark in the background; progress and the result arrive as events and through GET."""
        ai = self.ai
        (model,) = _need(b, "model")
        model = ai.registry.get(ai.registry.resolve(model)).id
        self._audit("ai.benchmark", model=model)
        options = {k: b[k] for k in ("repetitions", "prompts", "max_tokens", "concurrency", "text") if b.get(k) is not None}
        if b.get("audio"):
            options["audio"] = _blob(b["audio"], "audio")
        self._jobs[model] = {"state": "running", "started": time.time()}

        async def run():
            try:
                result = await ai.benchmarks.run(model, by=OPERATOR, **options)
                self._jobs[model] = {"state": "completed", "id": result["id"], "finished": time.time()}
            except Exception as exc:  # reported to the operator, not swallowed
                self._jobs[model] = {"state": "failed", "error": str(exc), "finished": time.time()}
                self.rt.obs.emit("ai.benchmark.failed", {"model": model, "error": str(exc)})

        task = asyncio.ensure_future(run())
        self._tasks.add(task)  # keep a reference so the task is not collected mid-run
        task.add_done_callback(self._tasks.discard)
        return {"started": model}

    # -- multimodal and documents ---------------------------------------------
    async def vision(self, q, b):
        image = _blob(b.get("image"), "image")
        if b.get("task") == "scene":
            return await self.ai.multimodal.analyze_scene(image, model=b.get("model"))
        return await self.ai.multimodal.analyze_image(image, task=b.get("task") or "describe", prompt=b.get("prompt"), model=b.get("model"))

    async def image(self, q, b):
        (prompt,) = _need(b, "prompt")
        params = {k: b[k] for k in ("size", "steps", "seed", "cfg_scale", "negative_prompt") if b.get(k) is not None}
        result = await self.ai.multimodal.generate_image(prompt, model=b.get("model"), **params)
        return dict(result, images=[base64.b64encode(i).decode() for i in result["images"]])

    def _rag(self):
        if self.ai.rag is None:
            raise Unavailable("document retrieval needs persistent memory (memory.enabled)")
        return self.ai.rag

    async def ingest(self, q, b):
        """Add a document: ``text`` + ``source``, or a ``file`` (base64) + ``filename`` (PDF, Word, HTML, … or an image)."""
        if b.get("file"):
            (filename,) = _need(b, "filename")
            data = _blob(b.get("file"), "file")
            self._audit("ai.document.ingest", source=filename, bytes=len(data))
            if b.get("preview"):  # read the file and show what would be stored, without storing it
                document = await self.ai.documents.read(data, filename)
                return dict(document, text=document["text"][:4000], preview=True)
            return await self.ai.documents.ingest(data, filename, by=OPERATOR, title=b.get("title"), metadata=b.get("metadata"),
                                                  graph=b.get("graph", "pattern"))
        text, source = _need(b, "text", "source")
        self._audit("ai.document.ingest", source=source, chars=len(text))
        return await self._rag().ingest(text, source=source, by=OPERATOR, title=b.get("title"), metadata=b.get("metadata"),
                                        graph=b.get("graph", "pattern"))

    async def retrieve(self, q, b):
        (query,) = _need(b, "query")
        if b.get("answer"):
            return await self._rag().answer(query, by=OPERATOR, top_k=int(b.get("top_k") or 5), graph=b.get("graph", True) is not False,
                                            hops=int(b.get("hops") or 1))
        return await self._rag().retrieve(query, by=OPERATOR, top_k=int(b.get("top_k") or 5), where=b.get("where"),
                                          graph=b.get("graph", True) is not False, hops=int(b.get("hops") or 1))

    async def reindex(self, q, b):
        self._audit("ai.reindex")
        return await self._rag().reindex(by=OPERATOR)

    async def graph(self, q, b):
        """The knowledge graph: totals, one entity's relations (``?entity=``), or the facts a question reaches (``?q=``)."""
        graph = self._rag().graph
        if q.get("entity"):
            return graph.neighbours(q["entity"], principal=OPERATOR)
        if q.get("q"):
            return graph.query(q["q"], principal=OPERATOR, hops=int(q.get("hops") or 1))
        return dict(graph.stats(principal=OPERATOR), retrieval=self._rag().stats)

    async def audio(self, q, b):
        return await self.ai.multimodal.analyze_audio(_blob(b.get("audio"), "audio"), task=b.get("task") or "describe", prompt=b.get("prompt"),
                                                      labels=b.get("labels"), model=b.get("model"))

    async def video(self, q, b):
        """Analyse a video file that is already on this machine, inside the Jarvis home directory or a model directory."""
        import os

        (path,) = _need(b, "path")
        real = os.path.realpath(os.path.expanduser(path))
        roots = [os.path.realpath(self.ai.home)] + [os.path.realpath(d) for d in self.ai.model_dirs]
        if not any(real == root or real.startswith(root + os.sep) for root in roots):
            raise SchemaValidationError("the video must be inside the Jarvis home directory")
        self._audit("ai.video", path=real)
        return await self.ai.multimodal.analyze_video_timeline(
            real, max_scenes=int(b.get("max_scenes") or 12), scene_threshold=float(b.get("scene_threshold") or 0.3),
            transcribe=b.get("transcribe", True) is not False, language=b.get("language"), model=b.get("model"),
            summarize=b.get("summarize", True) is not False)

    async def spatial(self, q, b, kind):
        spatial = self.ai.spatial
        if kind == "mesh":
            return spatial.mesh(_blob(b.get("file"), "file"), _need(b, "format")[0])
        if kind == "scene":
            return await spatial.scene(_need(b, "scene")[0], question=b.get("question"), up=b.get("up") or "y", model=b.get("model"),
                                       context={"principal": OPERATOR})
        if kind == "configuration":
            schema, values = _need(b, "schema", "values")
            return await spatial.configure(schema, values, request=b.get("request"), model=b.get("model"), context={"principal": OPERATOR})
        raise NotFound(f"unknown spatial operation '{kind}'")
