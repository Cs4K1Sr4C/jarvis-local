"""Ollama, and the adapter that lets any existing :class:`~jarvis_agents.llm.LLMClient` act as a runtime.

Ollama is the one backend here that can be told to load and unload a model
and that reports how much VRAM each loaded model holds (``/api/ps``), so its
adapter gives the resource manager real numbers.
"""

import asyncio
from typing import AsyncIterator, List, Optional

from jarvis_ai.contracts import GenerationChunk, GenerationRequest, ModelManifest, ModelRuntime, RuntimeFailure, RuntimeHealth
from jarvis_ai.providers import http

_OPTIONS = {"temperature": "temperature", "top_p": "top_p", "max_tokens": "num_predict", "stop": "stop", "seed": "seed",
            "context": "num_ctx"}


class LLMClientProvider:
    """Wraps an ``LLMClient`` (the scripted test client, or the Ollama SDK client) as an inference provider."""

    backend = "llm-client"
    holds_models = True

    def __init__(self, client, *, name: str = "default", endpoint: Optional[str] = None, backend: Optional[str] = None):
        self.client, self.name, self.endpoint = client, name, endpoint
        self.backend = backend or self.backend

    @staticmethod
    def served(manifest: ModelManifest) -> str:
        return manifest.runtime.get("served_name") or manifest.name

    async def initialize(self) -> None:
        return None

    async def is_resident(self, manifest: ModelManifest) -> bool:
        return True

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        return ModelRuntime(manifest.id, self.served(manifest), detail="managed by the client")

    async def unload_model(self, manifest: ModelManifest) -> None:
        return None

    async def tool_protocol(self, manifest: ModelManifest) -> str:
        return await self.client.tool_protocol(self.served(manifest))

    async def stream(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        options = {_OPTIONS[k]: v for k, v in request.parameters.items() if k in _OPTIONS and v is not None}
        kwargs = {"options": options} if options else {}
        async for chunk in self.client.chat(request.messages, model=request.model, tools=request.tools, protocol=request.protocol, **kwargs):
            yield GenerationChunk(text=chunk.text, tool_calls=list(chunk.tool_calls), done=chunk.done, usage=chunk.usage)

    async def embed(self, manifest: ModelManifest, texts: List[str]) -> List[List[float]]:
        raise RuntimeFailure(f"{self.name} cannot produce embeddings", retryable=False)

    async def health(self) -> RuntimeHealth:
        return RuntimeHealth(True, self.backend, self.endpoint, detail="in-process client")

    async def dispose(self) -> None:
        return None


class OllamaProvider(LLMClientProvider):
    """Ollama over its local HTTP API: chat through the existing client, lifecycle and memory through REST."""

    backend = "ollama"
    holds_models = False

    def __init__(self, client, endpoint: str, *, name: str = "ollama", policy=None, timeout_s: float = 120.0):
        super().__init__(client, name=name, endpoint=endpoint.rstrip("/"))
        self._policy, self._timeout = policy, timeout_s

    def _url(self, path: str) -> str:
        if self._policy is not None:
            self._policy.check_endpoint(self.endpoint)
        return self.endpoint + path

    async def _resident(self) -> dict:
        data = await http.acall(self._url("/api/ps"), timeout=5)
        return {m.get("name"): m for m in data.get("models", [])}

    async def is_resident(self, manifest: ModelManifest) -> bool:
        try:
            return self.served(manifest) in await self._resident()
        except RuntimeFailure:
            return False

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        served = self.served(manifest)
        ensure = getattr(self.client, "_ensure_client", None)
        if ensure is not None:  # starts the local Ollama server if the client is configured to
            await asyncio.get_running_loop().run_in_executor(None, ensure)
        keep = -1 if manifest.configuration.get("residency") == "pinned" else "30m"
        options = {"num_ctx": manifest.configuration["maxContextLength"]} if manifest.configuration.get("maxContextLength") else {}
        route = "/api/embed" if manifest.category == "embedding" else "/api/generate"
        body = {"model": served, "keep_alive": keep, **({"input": "warm-up"} if manifest.category == "embedding" else {"options": options})}
        await http.acall(self._url(route), body, timeout=self._timeout)
        info = (await self._resident()).get(served) or {}
        vram = info.get("size_vram")
        return ModelRuntime(manifest.id, served, memory_mb=vram / 2**20 if vram else None,
                            context_length=info.get("context_length"), detail="loaded by Ollama")

    async def unload_model(self, manifest: ModelManifest) -> None:
        await http.acall(self._url("/api/generate"), {"model": self.served(manifest), "keep_alive": 0}, timeout=30)

    async def embed(self, manifest: ModelManifest, texts: List[str]) -> List[List[float]]:
        data = await http.acall(self._url("/api/embed"), {"model": self.served(manifest), "input": texts}, timeout=self._timeout)
        return data.get("embeddings") or []

    async def describe(self, manifest: ModelManifest, images: List[bytes], prompt: str, *, parameters: Optional[dict] = None) -> str:
        """Image understanding with an Ollama vision model (llava, moondream, …): images travel base64-encoded in the chat message."""
        import base64

        options = {k: v for k, v in (parameters or {}).items() if k in ("temperature", "top_p", "seed") and v is not None}
        if (parameters or {}).get("max_tokens"):
            options["num_predict"] = parameters["max_tokens"]
        body = {"model": self.served(manifest), "stream": False, "options": options,
                "messages": [{"role": "user", "content": prompt, "images": [base64.b64encode(image).decode() for image in images]}]}
        data = await http.acall(self._url("/api/chat"), body, timeout=self._timeout)
        return (data.get("message") or {}).get("content") or ""

    async def _capabilities(self, name: str) -> list:
        try:
            return list((await http.acall(self._url("/api/show"), {"model": name}, timeout=5)).get("capabilities") or [])
        except RuntimeFailure:
            return []  # an older server: fall back to what the name and family suggest

    async def health(self) -> RuntimeHealth:
        try:
            data = await http.acall(self._url("/api/tags"), timeout=3)
            return RuntimeHealth(True, self.backend, self.endpoint, models=tuple(m.get("name", "") for m in data.get("models", [])))
        except RuntimeFailure as exc:
            return RuntimeHealth(False, self.backend, self.endpoint, detail=str(exc))

    async def installed(self) -> List[dict]:
        """Models Ollama has pulled, as registry descriptions (read from Ollama's own listing; nothing is executed)."""
        data = await http.acall(self._url("/api/tags"), timeout=5)
        out = []
        for item in data.get("models", []):
            details = item.get("details") or {}
            family = (details.get("family") or "").lower()
            name = item.get("name", "")
            declared = await self._capabilities(name)  # what Ollama itself says the model can do
            if "embedding" in declared or not declared and ("bert" in family or "embed" in name):
                category = "embedding"
            else:
                category = "multimodal" if "vision" in declared else "llm"
            capabilities = ["streaming", "chat"] + [c for c in ("tools", "vision", "thinking") if c in declared]
            out.append({"id": "ollama/" + name.lower(), "name": name, "category": category, "format": "ollama",
                        "architecture": family or "unknown", "provider": "ollama",
                        "runtime": {"backend": self.name, "served_name": name, "quantization": (details.get("quantization_level") or "").lower() or None},
                        "files": {"sizeBytes": item.get("size"), "sha256": (item.get("digest") or "").replace("sha256:", "") or None, "kind": "ollama"},
                        "compatibility": {"sizeLabel": details.get("parameter_size")},
                        "capabilities": [] if category == "embedding" else capabilities})
        return out
