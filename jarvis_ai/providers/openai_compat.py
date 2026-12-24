"""Adapter for runtimes that speak the OpenAI HTTP API on a local port.

That covers vLLM, llama.cpp's ``llama-server``, TensorRT-LLM's and Triton's
OpenAI-compatible frontends, LocalAI, and speech servers built on
faster-whisper or Piper that expose ``/v1/audio/*``. Which of the optional
routes a given server implements is discovered by calling it: an operation
the server does not offer fails with the server's own error.

These servers hold their model in memory for as long as they run, so
``load_model`` verifies that the model is being served (and warms it up) and
``unload_model`` does nothing; the adapter says so through ``resident``.
"""

import base64
import json
import time
from typing import AsyncIterator, List, Optional

from jarvis_ai.contracts import GenerationChunk, GenerationRequest, ModelManifest, ModelRuntime, RuntimeFailure, RuntimeHealth
from jarvis_ai.providers import http
from jarvis_core.ids import new_id

_PARAMS = ("temperature", "top_p", "max_tokens", "stop", "seed", "presence_penalty", "frequency_penalty", "response_format")


class OpenAICompatProvider:
    holds_models = True  # the server process owns the memory; we cannot load or unload individual models

    def __init__(self, name: str, endpoint: str, *, backend: str = "openai-compat", api_key: Optional[str] = None,
                 policy=None, timeout_s: float = 120.0):
        self.name, self.backend, self.endpoint = name, backend, endpoint.rstrip("/")
        self._base = self.endpoint if self.endpoint.endswith("/v1") else self.endpoint + "/v1"
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._policy, self._timeout = policy, timeout_s

    def _url(self, path: str) -> str:
        if self._policy is not None:
            self._policy.check_endpoint(self.endpoint)  # every request, so a policy change takes effect immediately
        return self._base + path

    @staticmethod
    def served(manifest: ModelManifest) -> str:
        return manifest.runtime.get("served_name") or manifest.name

    async def initialize(self) -> None:
        await self.health()

    async def health(self) -> RuntimeHealth:
        started = time.monotonic()
        try:
            data = await http.acall(self._url("/models"), headers=self._headers, timeout=5)
            models = tuple(m.get("id", "") for m in data.get("data", []))
            return RuntimeHealth(True, self.backend, self.endpoint, models=models, latency_ms=round((time.monotonic() - started) * 1000, 1))
        except RuntimeFailure as exc:
            return RuntimeHealth(False, self.backend, self.endpoint, detail=str(exc))

    async def is_resident(self, manifest: ModelManifest) -> bool:
        return self.served(manifest) in (await self.health()).models

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        health = await self.health()
        if not health.ok:
            raise RuntimeFailure(f"{self.name} is not reachable at {self.endpoint}: {health.detail}")
        served = self.served(manifest)
        if health.models and served not in health.models:
            raise RuntimeFailure(f"{self.name} does not serve '{served}' (it serves: {', '.join(health.models)})", retryable=False)
        return ModelRuntime(manifest.id, served, detail="held by the runtime process")

    async def unload_model(self, manifest: ModelManifest) -> None:
        return None

    async def tool_protocol(self, manifest: ModelManifest) -> str:
        return "native" if "tools" in manifest.capabilities else "bracket"

    async def stream(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        body = {"model": request.model, "messages": _messages(request.messages), "stream": True,
                "stream_options": {"include_usage": True}}
        body.update({k: v for k, v in request.parameters.items() if k in _PARAMS and v is not None})
        if request.tools and request.protocol == "native":
            body["tools"] = request.tools
        calls: dict = {}
        usage, finish = None, None
        async for line in http.stream_lines(self._url("/chat/completions"), body, headers=self._headers, timeout=request.timeout_s):
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                event = json.loads(data)
            except ValueError:
                continue
            if event.get("error"):
                raise http.failure(RuntimeError(json.dumps(event["error"])), self.name)
            usage = event.get("usage") or usage
            for choice in event.get("choices") or []:
                delta = choice.get("delta") or {}
                finish = choice.get("finish_reason") or finish
                for call in delta.get("tool_calls") or []:
                    slot = calls.setdefault(call.get("index", 0), {"id": None, "name": "", "arguments": ""})
                    slot["id"] = call.get("id") or slot["id"]
                    function = call.get("function") or {}
                    slot["name"] += function.get("name") or ""
                    slot["arguments"] += function.get("arguments") or ""
                if delta.get("content"):
                    yield GenerationChunk(text=delta["content"])
        parsed = []
        for _, slot in sorted(calls.items()):
            try:
                args = json.loads(slot["arguments"]) if slot["arguments"].strip() else {}
            except ValueError:
                raise RuntimeFailure(f"{self.name}: the model produced malformed tool arguments for {slot['name']}", retryable=True) from None
            parsed.append({"id": slot["id"] or new_id("call"), "name": slot["name"], "args": args})
        yield GenerationChunk(tool_calls=parsed, done=True, finish_reason=finish, usage=usage and {
            "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": usage.get("completion_tokens")})

    async def embed(self, manifest: ModelManifest, texts: List[str]) -> List[List[float]]:
        data = await http.acall(self._url("/embeddings"), {"model": self.served(manifest), "input": texts},
                                headers=self._headers, timeout=self._timeout)
        rows = sorted(data.get("data", []), key=lambda row: row.get("index", 0))
        if len(rows) != len(texts):
            raise RuntimeFailure(f"{self.name}: asked for {len(texts)} embeddings, got {len(rows)}", retryable=False)
        return [row["embedding"] for row in rows]

    async def rerank(self, manifest: ModelManifest, query: str, documents: List[str], top_n: Optional[int] = None) -> List[dict]:
        data = await http.acall(self._url("/rerank"), {"model": self.served(manifest), "query": query, "documents": documents,
                                                       "top_n": top_n or len(documents)}, headers=self._headers, timeout=self._timeout)
        rows = [{"index": r["index"], "score": r.get("relevance_score", r.get("score", 0.0))} for r in data.get("results", [])]
        return sorted(rows, key=lambda r: -r["score"])

    async def transcribe(self, manifest: ModelManifest, audio: bytes, *, language: Optional[str] = None, timestamps: bool = False) -> dict:
        body, headers = http.multipart({"model": self.served(manifest), "language": language,
                                        "response_format": "verbose_json" if timestamps else "json"},
                                       {"file": ("audio.wav", audio, "audio/wav")})
        data = await http.acall(self._url("/audio/transcriptions"), body, headers=dict(self._headers, **headers), timeout=self._timeout)
        return {"text": data.get("text", ""), "language": data.get("language") or language,
                # "speaker" is passed through for servers that diarise (it is not part of the OpenAI format)
                "segments": [dict({"start": s.get("start"), "end": s.get("end"), "text": s.get("text", "")},
                                  **({"speaker": s["speaker"]} if s.get("speaker") is not None else {})) for s in data.get("segments") or []]}

    async def synthesize(self, manifest: ModelManifest, text: str, *, voice: Optional[str] = None, speed: float = 1.0, format: str = "wav") -> bytes:
        return await http.acall(self._url("/audio/speech"), {"model": self.served(manifest), "input": text, "voice": voice or "default",
                                                             "speed": speed, "response_format": format},
                                headers=self._headers, timeout=self._timeout, raw=True)

    async def describe(self, manifest: ModelManifest, images: List[bytes], prompt: str, *, parameters: Optional[dict] = None) -> str:
        content = [{"type": "text", "text": prompt}] + [
            {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(image).decode()}} for image in images]
        body = {"model": self.served(manifest), "messages": [{"role": "user", "content": content}]}
        body.update({k: v for k, v in (parameters or {}).items() if k in _PARAMS})
        data = await http.acall(self._url("/chat/completions"), body, headers=self._headers, timeout=self._timeout)
        return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

    async def describe_audio(self, manifest: ModelManifest, audio: bytes, prompt: str, *, parameters: Optional[dict] = None) -> str:
        """Ask an audio-language model about a recording (WAV), using the ``input_audio`` content part of the chat API."""
        content = [{"type": "text", "text": prompt},
                   {"type": "input_audio", "input_audio": {"data": base64.b64encode(audio).decode(), "format": "wav"}}]
        body = {"model": self.served(manifest), "messages": [{"role": "user", "content": content}]}
        body.update({k: v for k, v in (parameters or {}).items() if k in _PARAMS})
        data = await http.acall(self._url("/chat/completions"), body, headers=self._headers, timeout=self._timeout)
        return ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

    async def generate_image(self, manifest: ModelManifest, prompt: str, *, parameters: Optional[dict] = None,
                             init_image: Optional[bytes] = None, mask: Optional[bytes] = None) -> List[bytes]:
        params = dict(parameters or {})
        body = {"model": self.served(manifest), "prompt": prompt, "n": params.pop("n", 1), "response_format": "b64_json",
                "size": params.pop("size", "1024x1024")}
        body.update(params)  # steps, sampler, seed, cfg_scale … are passed through for servers that accept them
        if init_image is not None:
            form, headers = http.multipart({k: v for k, v in body.items() if not isinstance(v, (dict, list))},
                                           dict({"image": ("image.png", init_image, "image/png")},
                                                **({"mask": ("mask.png", mask, "image/png")} if mask else {})))
            data = await http.acall(self._url("/images/edits"), form, headers=dict(self._headers, **headers), timeout=self._timeout * 3)
        else:
            data = await http.acall(self._url("/images/generations"), body, headers=self._headers, timeout=self._timeout * 3)
        return [base64.b64decode(item["b64_json"]) for item in data.get("data", []) if item.get("b64_json")]

    async def dispose(self) -> None:
        return None


def _messages(messages: List[dict]) -> List[dict]:
    """The loop's message shape → OpenAI's (tool calls carry JSON-string arguments and ids)."""
    out = []
    for message in messages:
        if message.get("tool_calls"):
            calls = [{"id": c.get("id") or new_id("call"), "type": "function",
                      "function": {"name": c["function"]["name"], "arguments": json.dumps(c["function"].get("arguments") or {})}}
                     for c in message["tool_calls"]]
            out.append({"role": "assistant", "content": message.get("content") or None, "tool_calls": calls})
        elif message.get("role") == "tool":
            out.append({"role": "tool", "content": str(message.get("content") or ""),
                        "tool_call_id": message.get("tool_call_id") or message.get("id") or "call"})
        else:
            out.append({"role": message["role"], "content": message.get("content") or ""})
    # Tool results must reference the id of the call they answer; pair them up in order when the loop did not carry ids.
    pending: list = []
    for message in out:
        if message.get("tool_calls"):
            pending = [c["id"] for c in message["tool_calls"]]
        elif message["role"] == "tool" and message["tool_call_id"] == "call" and pending:
            message["tool_call_id"] = pending.pop(0)
    return out
