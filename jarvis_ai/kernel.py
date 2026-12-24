"""Local AI kernel: one object that owns hardware, models, runtimes and inference.

Built by :class:`jarvis_agents.runtime.JarvisRuntime` and exposed as
``runtime.ai``. Everything else in the application talks to
``runtime.ai.gateway`` (which is also ``runtime.llm``).
"""

import asyncio
import hashlib
import logging
import os
import re
import shutil
import time
import urllib.request
from typing import Callable, List, Optional
from urllib.parse import urlsplit

from jarvis_ai.contracts import AIError, ModelUnavailable, OfflineViolation, UNSAFE_FORMATS
from jarvis_ai.discovery import slug
from jarvis_ai.gateway import InferenceGateway
from jarvis_ai.hardware import HardwareDetector, HardwareMonitor, HardwareProfiler
from jarvis_ai.providers.ollama import LLMClientProvider, OllamaProvider
from jarvis_ai.providers.openai_compat import OpenAICompatProvider
from jarvis_ai.providers.process import ManagedRuntimes, free_port
from jarvis_ai.registry import ModelRegistry
from jarvis_ai.resources import GPUResourceManager
from jarvis_ai.routing import Assignments, EscalationManager, ModelRouter
from jarvis_ai.security import LocalExecutionPolicy
from jarvis_ai.settings import AISettings
from jarvis_core.errors import PermissionDenied, SchemaValidationError

logger = logging.getLogger(__name__)

_NAME = re.compile(r"^[a-z0-9][a-z0-9._\-]{0,40}$")
_ID = re.compile(r"^[a-z0-9][a-z0-9._:\-/]*$")
_MAX_DOWNLOAD = 64 * 2**30
_UNSAFE_SUFFIXES = (".pt", ".pth", ".bin", ".pkl", ".pickle", ".ckpt", ".py", ".sh", ".exe")
SETTINGS_KEYS = {"offline_strict": bool, "allow_external": bool, "allow_downloads": bool, "profile": str,
                 "approved_sources": list, "require_permissive_license": bool}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # a redirect could leave the approved source
        return None


def _fetch(url: str, destination: str, limit: int = _MAX_DOWNLOAD) -> None:
    opener = urllib.request.build_opener(_NoRedirect)
    with opener.open(url, timeout=60) as response, open(destination, "wb") as out:  # noqa: S310 (https and host are checked by policy)
        total = 0
        while True:
            block = response.read(1 << 20)
            if not block:
                return
            total += len(block)
            if total > limit:
                raise SchemaValidationError("download exceeds the size limit")
            out.write(block)


class OfflineGuard:
    """Tool-engine guard: in offline-strict mode, no tool that reaches the network may run, whoever asks."""

    def __init__(self, policy: LocalExecutionPolicy):
        self.policy = policy

    async def before_tool(self, call, spec, principal: str, args: dict) -> Optional[dict]:
        if self.policy.offline_strict and ({"network", "browser"} & set(spec.capabilities) or spec.source == "mcp"):
            try:
                self.policy._refuse("tool", f"offline-strict: {spec.name} can reach outside this machine and is disabled",
                                    tool=spec.name, principal=principal)
            except OfflineViolation as exc:
                raise PermissionDenied(str(exc)) from exc
        return None

    async def after_tool(self, call, spec, principal: str, output, provenance: dict):
        return output


class LocalAI:
    def __init__(self, config, db, obs, *, client, default_model: str, is_admin: Callable[[str], bool], injected: bool = False,
                 detector: Optional[HardwareDetector] = None, ollama_endpoint: Optional[str] = None):
        self.config, self.cfg, self._obs, self._is_admin, self._db = config, config.ai, obs, is_admin, db
        cfg = config.ai
        self.home = str(config.home)
        self.model_dirs = [os.path.expanduser(d) for d in cfg.model_dirs] or [os.path.join(self.home, "models")]
        self.settings = AISettings(db, obs, is_admin=is_admin)
        self.registry = ModelRegistry(db, obs, is_admin=is_admin, verify_checksums=cfg.verify_checksums)
        self.detector = detector or HardwareDetector(storage_paths=self.model_dirs)
        self.profiler = HardwareProfiler()
        self.monitor = HardwareMonitor(self.detector, obs, cfg)
        self.resources = GPUResourceManager(self.registry, self.monitor, self.profiler, cfg, obs)
        self.policy = LocalExecutionPolicy(cfg, self.settings, obs)
        self.assignments = Assignments(self.settings, self.registry)
        self.escalation = EscalationManager(db, obs)
        self.default_name = default_model
        self.default_model = self._default_id(default_model, injected)
        self.router = ModelRouter(self.registry, self.assignments, self.settings, cfg, resources=self.resources, policy=self.policy,
                                  default_model=self.default_model, outcomes=self.escalation.success_rate)
        self.gateway = InferenceGateway(self.registry, self.router, self.resources, self.policy, self.escalation, cfg, obs,
                                        default_client=client)
        self.runtimes = ManagedRuntimes(cfg, self.home, obs)
        self.injected = injected
        if injected:
            default = LLMClientProvider(client, name="default", backend="default")
        else:
            default = OllamaProvider(client, ollama_endpoint or "http://127.0.0.1:11434", policy=self.policy, timeout_s=cfg.load_timeout_s)
            self.gateway.add_provider(default)
        self.gateway.providers["default"] = default
        self._register_default()
        for entry in self.settings.get("runtimes", []):
            self._attach_runtime(entry)
        from jarvis_ai.speech import FasterWhisperProvider, InteractionProfiles, PiperProvider

        self.voice = InteractionProfiles(self.settings, self.registry)
        self.gateway.add_provider(FasterWhisperProvider())
        self.gateway.add_provider(PiperProvider(allowed=tuple(cfg.launchers)))
        from jarvis_ai.providers.onnx import OnnxRuntimeProvider
        from jarvis_ai.providers.transformers import TransformersProvider
        from jarvis_ai.speakers import SpeakerService

        self.gateway.add_provider(OnnxRuntimeProvider())
        self.gateway.add_provider(TransformersProvider())
        self.speakers = SpeakerService(self.gateway, db, self.settings, obs, is_admin=is_admin)
        from jarvis_ai.bench import BenchmarkEngine
        from jarvis_ai.multimodal import MultimodalService

        self.multimodal = MultimodalService(self.gateway)
        from jarvis_ai.spatial import SpatialService

        self.spatial = SpatialService(self.gateway)
        from jarvis_ai.documents import DocumentService, TextService

        self.documents = DocumentService(self)
        self.text = TextService(self.gateway)
        self.benchmarks = BenchmarkEngine(self, db, obs)
        self.rag = None  # set by attach_memory when persistent memory is enabled
        self.loop: Optional[asyncio.AbstractEventLoop] = None
        self.started = False
        self.last_scan: Optional[dict] = None

    # -- the configured default model -------------------------------------
    @staticmethod
    def _default_id(name: str, injected: bool) -> str:
        base = name.lower() if _ID.match(name.lower()) else slug(name)
        return base if injected else "ollama/" + base

    def _register_default(self) -> None:
        if self.registry.has(self.default_model):
            return
        backend = "default" if self.injected else "ollama"
        self.registry.register({"id": self.default_model, "name": self.default_name, "category": "llm",
                                "format": "client" if self.injected else "ollama", "provider": backend,
                                "runtime": {"backend": backend, "provider": "default", "served_name": self.default_name},
                                "capabilities": ["streaming", "chat"], "lifecycle": {"status": "available"},
                                # Whatever serves the default model queued requests itself before; keep it that way.
                                "configuration": {"maxConcurrency": 16},
                                "provenance": {"source": "config", "key": "llm.model"}}, by="system", note="configured default model")
        if self.default_name != self.default_model and not self.registry.has(self.default_name):
            self.registry.alias(self.default_name, self.default_model, by="system")

    # -- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        if self.started:
            return
        self.started = True
        self.loop = loop = asyncio.get_running_loop()
        await loop.run_in_executor(None, self.monitor.sample)
        self.monitor.start()
        self.resources.start()
        if self.cfg.scan_on_start:
            try:
                await self.scan(by="system")
            except Exception as exc:  # a broken model directory must not stop the assistant from starting
                logger.warning("Local AI: model scan failed: %s", exc)
        for name in [p for p in self.gateway.providers if p != "default"]:
            try:
                await asyncio.wait_for(self.sync_runtime(name, by="system"), 6)
            except (AIError, asyncio.TimeoutError, OSError) as exc:
                logger.info("Local AI: runtime %s is not reachable (%s).", name, exc)

    async def close(self) -> None:
        await self.monitor.stop()
        await self.resources.close()
        await self.runtimes.close()

    def call_sync(self, coroutine, timeout: Optional[float] = None):
        """Run a gateway call from a worker thread (the speech pipeline's threads) and wait for it."""
        loop = self.loop
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if loop is None or loop is running:
            coroutine.close()
            raise ModelUnavailable("local speech engines are used from the speech pipeline's worker threads, after the runtime has started")
        return asyncio.run_coroutine_threadsafe(coroutine, loop).result(timeout or self.cfg.request_timeout_s * 2)

    def speech_engines(self) -> tuple:
        """(recognition provider, synthesis provider) for the existing speech registries."""
        from jarvis_ai.speech import LocalRecognitionProvider, LocalSynthesisProvider

        return LocalRecognitionProvider(self), LocalSynthesisProvider(self)

    def embedder(self, fallback):
        """The memory store's embedder: a registered local embedding model when one is assigned, else ``fallback``."""
        from jarvis_ai.rag import GatewayEmbedder

        return GatewayEmbedder(self, fallback)

    def attach_memory(self, memory) -> None:
        from jarvis_ai.graph import KnowledgeGraph
        from jarvis_ai.rag import LocalRAG

        graph = KnowledgeGraph(self._db, self._obs, gateway=self.gateway, can_read=memory.policy.can_read)
        self.rag = LocalRAG(self, memory, self._obs, graph=graph)

    def attach_speech(self, synthesis_registry) -> None:
        """Offer the local TTS engine to the speech pipeline; the active interaction profile decides whether it goes first."""
        engine = self.speech_engines()[1]

        def order(*_):
            synthesis_registry.register(engine, default=bool(self.voice.active()["local_tts"]))

        order()
        self._obs.bus.subscribe(lambda e: order() if e.data.get("key") == "voice_interaction" else None, types=("ai.settings",))

    def recorder_options(self) -> dict:
        """Keyword arguments for the microphone recorder, from the active interaction profile."""
        from jarvis_ai.speech import InteractionProfiles

        profile = self.voice.active()
        options = InteractionProfiles.endpointing(profile)
        if profile["local_asr"]:
            options["provider"] = self.speech_engines()[0]
        return options

    # -- models -----------------------------------------------------------
    async def scan(self, *, by: str, directories: Optional[List[str]] = None) -> dict:
        """Look for model files in the configured directories. Reads headers only; nothing found is executed."""
        if by != "system" and not self._is_admin(by):
            raise PermissionDenied("only the operator may scan for models")
        roots = [d for d in (directories or self.model_dirs) if os.path.isdir(d)]
        self.last_scan = await asyncio.get_running_loop().run_in_executor(None, lambda: self.registry.scan(roots, by=by))
        self.last_scan.update(roots=roots, at=time.time())
        return self.last_scan

    async def load(self, model_id: str, *, by: str) -> dict:
        """Load a model now (warm-up) instead of on first use. Same checks as an inference request."""
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may load models by hand")
        manifest = self.registry.get(model_id)
        route = self.router.route(manifest.id)
        candidate = next((c for c in route.candidates if c.manifest.id == manifest.id), None)
        if candidate is None:
            raise ModelUnavailable(f"{manifest.id} cannot be loaded: {route.rejected.get(manifest.id, 'not selectable')}")
        provider = await self.gateway._admit(candidate)
        slot = await self.resources.ensure_loaded(self.registry.get(manifest.id), provider)
        return slot.to_dict()

    async def unload(self, model_id: str, *, by: str) -> None:
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may unload models by hand")
        await self.resources.unload(self.registry.get(model_id).id, reason=f"unloaded by {by}")

    async def acquire(self, url: str, *, sha256: str, by: str, filename: Optional[str] = None,
                      fetch: Callable[[str, str], None] = _fetch) -> dict:
        """Download a model file from an approved source, verify it, then register it. Never part of inference."""
        host = self.policy.check_download(url, by=by, is_admin=self._is_admin(by))
        if not re.fullmatch(r"[0-9a-fA-F]{64}", sha256 or ""):
            raise SchemaValidationError("a SHA-256 of the expected file is required to acquire a model")
        name = os.path.basename(filename or urlsplit(url).path)
        if not name or name.startswith(".") or name.lower().endswith(_UNSAFE_SUFFIXES):
            raise SchemaValidationError(f"'{name}' is not a file type that may be acquired (formats that can carry code are refused)")
        target_dir = self.model_dirs[0]
        incoming = os.path.join(target_dir, ".incoming")
        os.makedirs(incoming, exist_ok=True)
        partial = os.path.join(incoming, name + ".part")
        self._obs.emit("ai.acquire.started", {"host": host, "file": name, "by": by})

        def work() -> str:
            fetch(url, partial)
            digest = hashlib.sha256()
            with open(partial, "rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            return digest.hexdigest()

        try:
            digest = await asyncio.get_running_loop().run_in_executor(None, work)
            if digest != sha256.lower():
                raise SchemaValidationError("the downloaded file does not match the expected SHA-256; it was discarded")
            final = os.path.join(target_dir, name)
            if os.path.exists(final):
                raise SchemaValidationError(f"{name} already exists in the model directory")
            shutil.move(partial, final)
        except Exception as exc:
            if os.path.exists(partial):
                os.remove(partial)
            self._obs.emit("ai.acquire.failed", {"host": host, "file": name, "error": str(exc)})
            raise
        report = await self.scan(by="system")
        self._obs.emit("ai.acquire.completed", {"host": host, "file": name, "sha256": digest, "by": by})
        return {"file": final, "sha256": digest, "added": report["added"], "quarantined": report["quarantined"]}

    # -- runtimes ---------------------------------------------------------
    def _attach_runtime(self, entry: dict):
        if entry["backend"] == "ollama":
            client = self.gateway._default_client
            provider = OllamaProvider(client, entry["endpoint"], name=entry["name"], policy=self.policy, timeout_s=self.cfg.load_timeout_s)
        elif entry["backend"] == "triton-kserve":  # Triton's own protocol; "triton" and "tensorrt-llm" mean their OpenAI front ends
            from jarvis_ai.providers.triton import TritonProvider

            provider = TritonProvider(entry["name"], entry["endpoint"], policy=self.policy, timeout_s=self.cfg.request_timeout_s)
        else:
            provider = OpenAICompatProvider(entry["name"], entry["endpoint"], backend=entry["backend"], policy=self.policy,
                                            timeout_s=self.cfg.request_timeout_s)
        self.gateway.add_provider(provider)
        return provider

    def add_runtime(self, name: str, backend: str, endpoint: str, *, by: str) -> dict:
        """Register an inference server that is already running (vLLM, llama.cpp, TensorRT-LLM, Triton, a speech server…)."""
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may register runtimes")
        if not _NAME.match(name or "") or name == "default":
            raise SchemaValidationError("runtime names are lowercase letters, digits, '.', '_' or '-'")
        if urlsplit(endpoint).scheme not in ("http", "https"):
            raise SchemaValidationError("a runtime endpoint is an http(s) URL")
        self.policy.check_endpoint(endpoint, purpose="runtime registration")
        entry = {"name": name, "backend": backend or "openai-compat", "endpoint": endpoint.rstrip("/")}
        entries = [e for e in self.settings.get("runtimes", []) if e["name"] != name] + [entry]
        self.settings.set("runtimes", entries, by=by, note=f"runtime {name} → {entry['endpoint']}")
        self._attach_runtime(entry)
        return entry

    def remove_runtime(self, name: str, *, by: str) -> None:
        if not self._is_admin(by):
            raise PermissionDenied("only the operator may remove runtimes")
        self.settings.set("runtimes", [e for e in self.settings.get("runtimes", []) if e["name"] != name], by=by, note=f"removed runtime {name}")
        self.gateway.providers.pop(name, None)

    async def sync_runtime(self, name: str, *, by: str) -> dict:
        """Ask a runtime what it serves and register those models (as served models; their files are the runtime's business)."""
        provider = self.gateway.providers.get(name)
        if provider is None:
            raise ModelUnavailable(f"no runtime '{name}'")
        if by != "system" and not self._is_admin(by):
            raise PermissionDenied("only the operator may synchronise runtimes")
        added = []
        if isinstance(provider, OllamaProvider):
            found = await provider.installed()
        elif hasattr(provider, "index"):  # a model repository: list what it holds, loaded or not
            from jarvis_ai.discovery import guess_category
            found = [{"id": slug(f"{name}/{row['name']}"), "name": row["name"], "category": guess_category(row["name"], default="llm"),
                      "format": "served", "provider": provider.backend, "capabilities": ["streaming", "chat"],
                      "runtime": {"backend": provider.backend, "provider": name, "served_name": row["name"], "endpoint": provider.endpoint}}
                     for row in await provider.index()]
        else:
            health = await provider.health()
            if not health.ok:
                raise ModelUnavailable(f"runtime {name} is not answering: {health.detail}")
            from jarvis_ai.discovery import guess_category
            found = [{"id": slug(f"{name}/{served}"), "name": served, "category": guess_category(served, default="llm"), "format": "served",
                      "provider": provider.backend, "capabilities": ["streaming", "chat"],
                      "runtime": {"backend": provider.backend, "provider": name, "served_name": served, "endpoint": provider.endpoint}}
                     for served in health.models]
        for data in found:
            data["runtime"] = dict(data["runtime"], provider=name)
            data["runtime"] = {k: v for k, v in data["runtime"].items() if v is not None}
            data["files"] = {k: v for k, v in (data.get("files") or {}).items() if v is not None}
            data["provenance"] = {"source": "runtime", "runtime": name}
            if not self.registry.has(data["id"]):
                self.registry.register(data, by="system", note=f"served by {name}")
                added.append(data["id"])
        return {"runtime": name, "models": [d["id"] for d in found], "added": added}

    async def launch(self, name: str, model_id: str, backend: str, *, by: str, port: Optional[int] = None,
                     devices: Optional[List[str]] = None, wait_s: float = 90.0) -> dict:
        """Start a runtime process for a registered model from an approved launcher, then register its endpoint."""
        manifest = self.registry.get(model_id)
        self.policy.check_model(manifest)
        if manifest.files.get("path"):
            problem = await asyncio.get_running_loop().run_in_executor(None, self.registry.validate, manifest.id)
            if problem:
                raise ModelUnavailable(f"{manifest.id} failed its integrity check: {problem}")
        port = port or free_port()
        argv = self.runtimes.command(backend, manifest, port=port)
        status = await self.runtimes.start(name, argv, port=port, by_admin=self._is_admin(by), devices=devices, wait_s=wait_s)
        self.add_runtime(name, backend, status["endpoint"], by=by)
        self.registry.update(manifest.id, {"runtime": dict(manifest.runtime, provider=name, endpoint=status["endpoint"])}, by=by,
                             note=f"served by managed runtime {name}")
        return status

    async def health(self) -> List[dict]:
        async def one(name, provider):
            try:
                health = await asyncio.wait_for(provider.health(), 5)
                return {"name": name, "backend": provider.backend, "endpoint": getattr(provider, "endpoint", None), "ok": health.ok,
                        "detail": health.detail, "models": list(health.models or ())}
            except Exception as exc:
                return {"name": name, "backend": provider.backend, "endpoint": getattr(provider, "endpoint", None), "ok": False,
                        "detail": str(exc), "models": []}
        providers = {n: p for n, p in self.gateway.providers.items() if not (n == "default" and p.name != "default")}
        managed = {m["name"]: m for m in self.runtimes.list()}
        rows = await asyncio.gather(*(one(n, p) for n, p in providers.items()))
        return [dict(r, managed=managed.get(r["name"])) for r in rows]

    # -- configuration ----------------------------------------------------
    def configure(self, changes: dict, *, by: str) -> dict:
        """Change global switches (offline-strict, external access, acquisition, routing profile, approved sources)."""
        from jarvis_ai.contracts import PROFILES

        for key, value in changes.items():
            kind = SETTINGS_KEYS.get(key)
            if kind is None or not isinstance(value, kind):
                raise SchemaValidationError(f"'{key}' is not a setting, or has the wrong type")
            if key == "profile" and value not in PROFILES:
                raise SchemaValidationError(f"unknown routing profile '{value}'")
            if key == "approved_sources" and not all(isinstance(v, str) and re.fullmatch(r"[a-z0-9.\-]+", v) for v in value):
                raise SchemaValidationError("approved sources are host names")
        for key, value in changes.items():
            self.settings.set(key, value, by=by)
        return self.policy.mode()

    # -- Pantheon ---------------------------------------------------------
    def attach_pantheon(self, pantheon) -> None:
        """Let POSEIDON's scheduler see GPU pressure, and put model and security events on the governed audit ledger."""
        ledger, guard = pantheon.governance.ledger, pantheon.guard

        def agent_of(principal):
            if not principal:
                return None
            actor, _ = guard.identify(principal)
            return actor if actor in pantheon.registry.ids() else None

        self.gateway.agent_of = agent_of
        self.gateway.audit = lambda record: ledger.append("ai.inference", record.get("agent") or record.get("principal") or "system", record)
        self.policy.listeners.append(lambda record: ledger.append("ai.security.blocked", "ares", record))

        def on_model(event: str, data: dict) -> None:
            if event == "ai.model.quarantined":
                ledger.append(event, "ares", data)  # integrity is ARES' call, whoever noticed
            elif event in ("ai.model.registered", "ai.model.removed") or event == "ai.model.state" and data.get("to") == "failed":
                ledger.append(event, data.get("by") or "poseidon", data)

        self.registry.listeners.append(on_model)
        self._obs.bus.subscribe(lambda e: ledger.append("ai.settings.changed", e.data.get("by") or "system", e.data), types=("ai.settings",))
        maximum = pantheon.capacity.max_branches

        def throttle() -> int:
            pressure = self.monitor.pressure()
            if pressure["saturated"] or pressure["thermal"]:
                return 1
            return max(1, maximum // 2) if pressure["vram"] else maximum

        pantheon.capacity.throttle = throttle

    # -- views ------------------------------------------------------------
    def hardware(self) -> dict:
        snap = self.monitor.latest or self.monitor.sample()
        data = snap.to_dict()
        data["pressure"] = self.monitor.pressure()
        data["profiles"] = [self.profiler.profile(g, reserve_mb=self.cfg.vram_reserve_mb) for g in snap.gpus]
        return data

    def models(self) -> List[dict]:
        out = []
        for manifest in self.registry.list():
            data = manifest.to_dict()
            plan = self.resources.plan(manifest)
            data["estimate"] = plan["estimate"]
            data["fit"] = {"managed": plan["managed"], "fits": plan["fits"], "reason": plan["reason"], "needMB": plan["needMB"],
                           "basis": "measured" if manifest.memory.get("measuredMB") else "estimated"}
            data["stats"] = self.gateway.stats.get(manifest.id)
            data["status"], data["backend"] = manifest.status, manifest.backend
            out.append(data)
        return out

    def snapshot(self) -> dict:
        return {"mode": self.policy.mode(), "profile": self.router.profile, "default_model": self.default_model,
                "hardware": self.hardware(), "resources": self.resources.snapshot(), "inference": self.gateway.snapshot(),
                "assignments": self.assignments.get(), "violations": self.policy.violations[-30:],
                "runtimes": [{"name": n, "backend": p.backend, "endpoint": getattr(p, "endpoint", None)} for n, p in self.gateway.providers.items()
                             if not (n == "default" and p.name != "default")],
                "models": {"total": len(self.registry.list()), "aliases": self.registry.aliases(), "duplicates": self.registry.duplicates()},
                "last_scan": self.last_scan, "contract": __import__("jarvis_ai.contracts", fromlist=["CONTRACT_VERSION"]).CONTRACT_VERSION,
                "unsafe_formats": list(UNSAFE_FORMATS)}
