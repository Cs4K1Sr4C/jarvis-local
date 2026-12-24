"""Typed, versioned contracts of the local AI layer.

Everything that crosses a boundary — registry ↔ router, gateway ↔ runtime
adapter, API ↔ dashboard — is one of the shapes below. Adapters for new
backends implement the provider protocols; nothing else in the application
knows which runtime serves a model.
"""

import dataclasses
import time
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Dict, List, Optional, Protocol, Tuple, runtime_checkable

from jarvis_core.errors import JarvisError
from jarvis_core.schema import validate

CONTRACT_VERSION = 1

CATEGORIES = ("llm", "asr", "tts", "audio", "vision", "image-generation", "video", "embedding", "reranker",
              "multimodal", "classification", "specialized")

# Discovered → Validated → Registered → Available → Loading → Loaded → Executing → Idle → Unloading
LIFECYCLE = ("discovered", "validated", "registered", "available", "downloading", "loading", "loaded", "executing",
             "idle", "unloading", "unavailable", "failed", "quarantined", "deprecated")
TRANSITIONS = {
    "discovered": {"validated", "quarantined", "failed", "unavailable"},
    "validated": {"registered", "quarantined", "unavailable"},
    "registered": {"available", "quarantined", "deprecated", "unavailable"},
    "downloading": {"discovered", "failed"},
    "available": {"loading", "unavailable", "quarantined", "deprecated", "failed"},
    "loading": {"loaded", "failed", "available"},
    "loaded": {"executing", "idle", "unloading", "failed"},
    "executing": {"idle", "loaded", "failed", "unloading"},
    "idle": {"executing", "unloading", "failed", "loaded"},
    "unloading": {"available", "failed"},
    "unavailable": {"available", "discovered", "quarantined", "deprecated"},
    "failed": {"available", "loading", "quarantined", "unavailable", "deprecated"},
    "quarantined": {"available", "deprecated"},  # release is an operator decision
    "deprecated": {"available"},
}
RESIDENT = ("loading", "loaded", "executing", "idle", "unloading")  # states in which a model occupies memory
USABLE = ("available", "loaded", "executing", "idle", "loading")  # states a router may select

# Formats whose loaders can run code embedded in the file. They are recorded, never loaded.
UNSAFE_FORMATS = ("pickle",)

WORKLOADS = {
    "general": "llm", "reasoning": "llm", "fast": "llm", "code": "llm", "translation": "llm", "summarization": "llm",
    "extraction": "llm", "evaluation": "llm", "security": "llm", "document": "multimodal",
    "asr": "asr", "tts": "tts", "audio": "audio", "speaker": "audio", "vision": "vision", "image-generation": "image-generation",
    "video": "video", "embedding": "embedding", "reranking": "reranker", "classification": "classification",
}
AGENT_SLOTS = ("primary", "secondary", "specialized", "fast", "fallback", "embedding")
PROFILES = ("performance", "quality", "balanced", "memory_constrained", "offline_strict")


class AIError(JarvisError):
    code = "ai_failed"


class ModelUnavailable(AIError):
    code = "model_unavailable"


class InsufficientResources(AIError):
    code = "insufficient_resources"


class OfflineViolation(AIError):
    """A request would have left the machine while policy forbids it. Never retried, never downgraded."""

    code = "offline_violation"


class RuntimeFailure(AIError):
    code = "runtime_failed"

    def __init__(self, message: str, *, retryable: bool = True, oom: bool = False):
        super().__init__(message)
        self.retryable, self.oom = retryable, oom


MANIFEST_SCHEMA = {
    "type": "object", "required": ["id", "name", "category", "format", "runtime"],
    "properties": {
        "id": {"type": "string", "minLength": 1, "pattern": r"^[a-z0-9][a-z0-9._:\-/]*$"},
        "name": {"type": "string", "minLength": 1},
        "version": {"type": "string"},
        "category": {"enum": list(CATEGORIES)},
        "provider": {"type": "string"}, "architecture": {"type": "string"}, "format": {"type": "string"},
        "capabilities": {"type": "array", "items": {"type": "string"}},
        "supportedTasks": {"type": "array", "items": {"type": "string"}},
        "languages": {"type": "array", "items": {"type": "string"}},
        "hardwareRequirements": {"type": "object"},
        "runtime": {"type": "object", "required": ["backend"], "properties": {"backend": {"type": "string", "minLength": 2}}},
        "configuration": {"type": "object"}, "lifecycle": {"type": "object"}, "files": {"type": "object"},
        "license": {"type": "object"}, "provenance": {"type": "object"}, "memory": {"type": "object"},
        "benchmarks": {"type": "object"}, "security": {"type": "object"}, "compatibility": {"type": "object"},
        "quality": {"type": "number", "minimum": 0, "maximum": 1},
        "aliases": {"type": "array", "items": {"type": "string"}},
    },
}


@dataclass
class ModelManifest:
    """One local model: what it is, what it needs, how it is run, and what is known about it.

    ``memory`` holds *estimates* (``estimated: true``) until a runtime reports
    what the model actually uses; ``benchmarks`` only ever holds measurements.
    """

    id: str
    name: str
    category: str
    format: str  # gguf | safetensors | onnx | tensorrt | ctranslate2 | ollama | remote | pickle …
    runtime: Dict[str, Any]  # backend, endpoint?, deviceIds?, quantization?, served_name?
    version: str = "1"
    provider: str = "local"
    architecture: str = "unknown"
    capabilities: Tuple[str, ...] = ()  # tools, json, vision, streaming, …
    supportedTasks: Tuple[str, ...] = ()
    languages: Tuple[str, ...] = ()
    hardwareRequirements: Dict[str, Any] = field(default_factory=lambda: {"supportedPrecisions": [], "cudaRequired": False})
    configuration: Dict[str, Any] = field(default_factory=dict)  # maxContextLength, maxBatchSize, temperature, defaultParameters
    lifecycle: Dict[str, Any] = field(default_factory=lambda: {"status": "discovered"})
    files: Dict[str, Any] = field(default_factory=dict)  # path, sizeBytes, sha256, mtime
    license: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)  # source, discoveredAt, registeredBy
    memory: Dict[str, Any] = field(default_factory=dict)  # weightsMB, perTokenKVMB, overheadMB, estimated, measuredMB
    benchmarks: Dict[str, Any] = field(default_factory=dict)
    security: Dict[str, Any] = field(default_factory=lambda: {"classification": "internal"})
    compatibility: Dict[str, Any] = field(default_factory=dict)
    quality: float = 0.5  # prior used by the router until benchmarks say otherwise
    aliases: Tuple[str, ...] = ()

    @property
    def status(self) -> str:
        return self.lifecycle.get("status", "discovered")

    @property
    def backend(self) -> str:
        return self.runtime.get("backend", "")

    def to_dict(self) -> dict:
        data = dataclasses.asdict(self)
        for key in ("capabilities", "supportedTasks", "languages", "aliases"):
            data[key] = list(data[key])
        return data

    @classmethod
    def from_dict(cls, data: dict) -> "ModelManifest":
        validate(data, MANIFEST_SCHEMA, path="model")
        known = {f.name for f in dataclasses.fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        for key in ("capabilities", "supportedTasks", "languages", "aliases"):
            if key in values:
                values[key] = tuple(values[key])
        return cls(**values)


# -- inference ---------------------------------------------------------------

@dataclass
class GenerationRequest:
    model: str  # the name the runtime serves the model under
    messages: List[dict]
    tools: Optional[List[dict]] = None
    protocol: str = "none"
    parameters: Dict[str, Any] = field(default_factory=dict)  # temperature, top_p, max_tokens, stop, seed …
    timeout_s: float = 120.0
    request_id: str = ""


@dataclass
class GenerationChunk:
    text: str = ""
    tool_calls: List[dict] = field(default_factory=list)
    done: bool = False
    usage: Optional[dict] = None
    finish_reason: Optional[str] = None


@dataclass
class GenerationResponse:
    text: str
    tool_calls: List[dict] = field(default_factory=list)
    usage: Optional[dict] = None
    finish_reason: Optional[str] = None


@dataclass
class RuntimeHealth:
    ok: bool
    backend: str
    endpoint: Optional[str] = None
    detail: str = ""
    models: Tuple[str, ...] = ()  # what the runtime says it is serving
    latency_ms: Optional[float] = None
    checked_at: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        data = dataclasses.asdict(self)
        data["models"] = list(self.models)
        return data


@dataclass
class ModelRuntime:
    """What a provider reports after loading a model."""

    model_id: str
    served_name: str
    device_ids: Tuple[str, ...] = ()
    memory_mb: Optional[float] = None  # measured by the runtime; None when it cannot tell
    context_length: Optional[int] = None
    detail: str = ""


@runtime_checkable
class InferenceProvider(Protocol):
    """A text-generation / embedding runtime. One instance per endpoint or process."""

    name: str
    backend: str
    endpoint: Optional[str]  # None for in-process providers

    async def initialize(self) -> None: ...
    async def load_model(self, manifest: ModelManifest) -> ModelRuntime: ...
    async def unload_model(self, manifest: ModelManifest) -> None: ...
    def stream(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]: ...
    async def tool_protocol(self, manifest: ModelManifest) -> str: ...
    async def embed(self, manifest: ModelManifest, texts: List[str]) -> List[List[float]]: ...
    async def health(self) -> RuntimeHealth: ...
    async def dispose(self) -> None: ...


# Other modalities get their own contracts instead of being squeezed through text generation.

class RerankProvider(Protocol):
    async def rerank(self, manifest: ModelManifest, query: str, documents: List[str], top_n: Optional[int] = None) -> List[dict]:
        """``[{"index", "score"}]`` best first."""


class TranscriptionProvider(Protocol):
    async def transcribe(self, manifest: ModelManifest, audio: bytes, *, language: Optional[str] = None,
                         timestamps: bool = False) -> dict:
        """``{"text", "language", "segments": [{"start", "end", "text"}]}``; ``audio`` is a WAV file's bytes."""


class SynthesisProvider(Protocol):
    async def synthesize(self, manifest: ModelManifest, text: str, *, voice: Optional[str] = None,
                         speed: float = 1.0, format: str = "wav") -> bytes: ...


class VisionProvider(Protocol):
    async def describe(self, manifest: ModelManifest, images: List[bytes], prompt: str, *, parameters: Optional[dict] = None) -> str: ...


class AudioUnderstandingProvider(Protocol):
    async def describe_audio(self, manifest: ModelManifest, audio: bytes, prompt: str, *, parameters: Optional[dict] = None) -> str: ...


@runtime_checkable
class ClassificationProvider(Protocol):
    async def classify(self, manifest: ModelManifest, texts: List[str], *, top_k: int = 3) -> List[dict]: ...


@runtime_checkable
class SpeakerEmbeddingProvider(Protocol):
    async def speaker_embedding(self, manifest: ModelManifest, features: list) -> List[List[float]]: ...


@runtime_checkable
class ImageGenerationProvider(Protocol):
    async def generate_image(self, manifest: ModelManifest, prompt: str, *, parameters: Optional[dict] = None,
                             init_image: Optional[bytes] = None, mask: Optional[bytes] = None) -> List[bytes]: ...


def supports(provider: Any, operation: str) -> bool:
    """Whether ``provider`` implements an optional operation (rerank, transcribe, synthesize, describe, generate_image)."""
    return callable(getattr(provider, operation, None))
