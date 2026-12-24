"""Native adapter for NVIDIA Triton Inference Server (KServe v2 HTTP protocol and Triton's extensions).

Triton's OpenAI-compatible front end is covered by
:mod:`jarvis_ai.providers.openai_compat`. This adapter talks to the server's
own protocol instead, which is what a plain ``tritonserver`` exposes on port
8000, including when it serves TensorRT-LLM engines:

* health and metadata — ``GET v2/health/ready``, ``GET v2/models/<m>``
* model repository extension — ``POST v2/repository/index`` and
  ``…/models/<m>/load|unload``, so individual models can be loaded and
  evicted when the server runs with ``--model-control-mode=explicit``
* generate extension — ``POST v2/models/<m>/generate_stream`` (server-sent
  events) for language models
* inference — ``POST v2/models/<m>/infer`` for embedding models
* statistics extension — ``GET v2/models/<m>/stats``

What a language model's inputs are called is the model repository's choice
(the TensorRT-LLM examples use ``max_tokens`` in one configuration and
``sampling_param_max_tokens`` in another), so sampling parameters are mapped
onto whichever input names the model's metadata declares; the manifest's
``runtime.inputs`` overrides the mapping. The generate endpoint takes text,
not chat messages: the conversation is rendered with ``runtime.promptFormat``
(``chatml``, ``llama3``, ``mistral`` or ``plain``).

Written from Triton's protocol documentation and tested against a loopback
stand-in; it has not been run against a real ``tritonserver`` here.
"""

import json
import time
from typing import AsyncIterator, Dict, List, Optional
from urllib.parse import quote

from jarvis_ai.contracts import GenerationChunk, GenerationRequest, ModelManifest, ModelRuntime, RuntimeFailure, RuntimeHealth
from jarvis_ai.providers import http

# Our parameter → the input names Triton model repositories commonly use for it, most specific first.
_INPUT_NAMES = {
    "max_tokens": ("max_tokens", "sampling_param_max_tokens", "max_new_tokens"),
    "temperature": ("temperature", "sampling_param_temperature"),
    "top_p": ("top_p", "sampling_param_top_p"),
    "top_k": ("top_k", "sampling_param_top_k"),
    "seed": ("random_seed", "seed", "sampling_param_random_seed", "sampling_param_seed"),
    "stop": ("stop_words", "stop_words_list"),
    "presence_penalty": ("presence_penalty", "sampling_param_presence_penalty"),
    "frequency_penalty": ("frequency_penalty", "sampling_param_frequency_penalty"),
    "repetition_penalty": ("repetition_penalty", "sampling_param_repetition_penalty"),
}
PROMPT_FORMATS = ("chatml", "llama3", "mistral", "plain")


def render_prompt(messages: List[dict], style: str = "chatml") -> str:
    """Turn chat messages into the single text the generate endpoint takes."""
    if style not in PROMPT_FORMATS:
        raise RuntimeFailure(f"unknown prompt format '{style}' (known: {', '.join(PROMPT_FORMATS)})", retryable=False)
    turns = [(m.get("role", "user"), m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content") or ""))
             for m in messages]
    if style == "chatml":
        return "".join(f"<|im_start|>{role}\n{text}<|im_end|>\n" for role, text in turns) + "<|im_start|>assistant\n"
    if style == "llama3":
        return ("<|begin_of_text|>" + "".join(f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>" for role, text in turns)
                + "<|start_header_id|>assistant<|end_header_id|>\n\n")
    if style == "mistral":
        out, system = "<s>", ""
        for role, text in turns:
            if role == "system":
                system += text + "\n\n"
            elif role == "assistant":
                out += f" {text}</s>"
            else:
                out += f"[INST] {system}{text} [/INST]"
                system = ""
        return out
    return "\n".join(f"{role.capitalize()}: {text}" for role, text in turns) + "\nAssistant:"


class TritonProvider:
    backend = "triton-kserve"
    holds_models = False  # with explicit model control the adapter loads and unloads single models

    def __init__(self, name: str, endpoint: str, *, backend: str = "triton-kserve", policy=None, timeout_s: float = 120.0):
        self.name, self.backend, self.endpoint = name, backend, endpoint.rstrip("/")
        self._policy, self._timeout = policy, timeout_s
        self._metadata: Dict[str, dict] = {}
        self._manifests: Dict[str, ModelManifest] = {}
        self.explicit_control: Optional[bool] = None  # learned from the first load or unload the server accepts or refuses

    def _url(self, path: str) -> str:
        if self._policy is not None:
            self._policy.check_endpoint(self.endpoint)  # every request, so a policy change takes effect immediately
        return self.endpoint + "/v2" + path

    @staticmethod
    def served(manifest: ModelManifest) -> str:
        return manifest.runtime.get("served_name") or manifest.name

    def _model(self, manifest_or_name, suffix: str = "") -> str:
        name = manifest_or_name if isinstance(manifest_or_name, str) else self.served(manifest_or_name)
        version = None if isinstance(manifest_or_name, str) else manifest_or_name.runtime.get("modelVersion")
        return self._url(f"/models/{quote(name, safe='')}" + (f"/versions/{quote(str(version), safe='')}" if version else "") + suffix)

    # -- server and repository ----------------------------------------------
    async def initialize(self) -> None:
        await self.health()

    async def index(self) -> List[dict]:
        """The model repository: every model the server knows, ready or not."""
        rows = await http.acall(self._url("/repository/index"), {}, timeout=5)
        return [{"name": r.get("name", ""), "version": r.get("version"), "state": r.get("state") or "UNAVAILABLE", "reason": r.get("reason", "")}
                for r in (rows if isinstance(rows, list) else [])]

    async def health(self) -> RuntimeHealth:
        started = time.monotonic()
        try:
            await http.acall(self._url("/health/ready"), timeout=5, raw=True)
            try:
                ready = tuple(sorted({r["name"] for r in await self.index() if r["state"] == "READY"}))
            except RuntimeFailure:
                ready = ()  # a server without the repository extension is still a healthy server
            return RuntimeHealth(True, self.backend, self.endpoint, models=ready, latency_ms=round((time.monotonic() - started) * 1000, 1))
        except RuntimeFailure as exc:
            return RuntimeHealth(False, self.backend, self.endpoint, detail=str(exc))

    async def metadata(self, manifest: ModelManifest) -> dict:
        served = self.served(manifest)
        if served not in self._metadata:
            self._metadata[served] = await http.acall(self._model(manifest), timeout=10)
        return self._metadata[served]

    async def is_resident(self, manifest: ModelManifest) -> bool:
        self._manifests[self.served(manifest)] = manifest
        try:
            await http.acall(self._model(manifest, "/ready"), timeout=5, raw=True)
            return True
        except RuntimeFailure:
            return False

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        served = self.served(manifest)
        if not await self.is_resident(manifest):
            try:
                await http.acall(self._url(f"/repository/models/{quote(served, safe='')}/load"), {}, timeout=self._timeout)
                self.explicit_control = True
            except RuntimeFailure as exc:
                if "explicit model load" in str(exc).lower():
                    self.explicit_control = False
                    raise RuntimeFailure(f"{self.name} does not serve '{served}' and is not running with --model-control-mode=explicit, "
                                         "so it cannot be asked to load it", retryable=False) from None
                raise
            if not await self.is_resident(manifest):
                raise RuntimeFailure(f"{self.name} accepted the load of '{served}' but the model did not become ready", retryable=True)
        self._metadata.pop(served, None)
        meta = await self.metadata(manifest)
        return ModelRuntime(manifest.id, served, detail=f"Triton model, platform {meta.get('platform') or 'unknown'}")

    async def unload_model(self, manifest: ModelManifest) -> None:
        served = self.served(manifest)
        try:
            await http.acall(self._url(f"/repository/models/{quote(served, safe='')}/unload"), {}, timeout=60)
            self.explicit_control = True
        except RuntimeFailure as exc:
            if "explicit model" not in str(exc).lower():
                raise
            self.explicit_control = False  # the server polls its repository: the model stays, and that is the server's decision
        self._metadata.pop(served, None)

    async def statistics(self, manifest: ModelManifest) -> dict:
        """Triton's own counters for one model: executions and where the time went (queue vs. compute)."""
        data = await http.acall(self._model(manifest, "/stats"), timeout=5)
        row = (data.get("model_stats") or [{}])[0]
        stats = row.get("inference_stats") or {}
        mean = lambda key: (round(stats[key]["ns"] / stats[key]["count"] / 1e6, 3)  # noqa: E731
                            if stats.get(key, {}).get("count") else None)
        return {"inferences": row.get("inference_count", 0), "executions": row.get("execution_count", 0),
                "queue_ms": mean("queue"), "compute_ms": mean("compute_infer"), "failures": (stats.get("fail") or {}).get("count", 0)}

    # -- generation -----------------------------------------------------------
    async def tool_protocol(self, manifest: ModelManifest) -> str:
        return "bracket"  # the generate endpoint has no tool-call channel; the gateway uses the text convention

    async def _inputs(self, manifest: ModelManifest) -> set:
        return {i.get("name") for i in (await self.metadata(manifest)).get("inputs") or []}

    async def stream(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        # The request names the served model; the manifest seen when it was loaded says how to talk to it.
        manifest = self._manifests.get(request.model) or ModelManifest.from_dict({
            "id": request.model, "name": request.model, "category": "llm", "format": "served", "runtime": {"backend": self.backend}})
        runtime = manifest.runtime
        declared = await self._inputs(manifest)
        text_input = runtime.get("textInput") or ("text_input" if "text_input" in declared or not declared else next(iter(sorted(declared))))
        body: dict = {text_input: render_prompt(request.messages, runtime.get("promptFormat") or "chatml")}
        if "stream" in declared:
            body["stream"] = True
        overrides = runtime.get("inputs") or {}
        for key, value in (request.parameters or {}).items():
            if value is None or key not in _INPUT_NAMES:
                continue
            target = overrides.get(key) or next((n for n in _INPUT_NAMES[key] if n in declared), None)
            if target is None:
                continue  # the model has no such input: sending it would be rejected
            body[target] = value if key != "stop" or isinstance(value, list) else [value]
        mode = runtime.get("streamMode") or "auto"
        sent = ""
        async for line in http.stream_lines(self._model(manifest, "/generate_stream"), body, timeout=request.timeout_s):
            if not line.startswith("data:"):
                continue
            try:
                event = json.loads(line[5:].strip())
            except ValueError:
                continue
            if event.get("error"):  # the status line said 200; an error can still arrive as an event
                raise http.failure(RuntimeError(str(event["error"])), self.name)
            text = event.get(runtime.get("textOutput") or "text_output")
            if not isinstance(text, str) or not text:
                continue
            if mode == "cumulative" or mode == "auto" and sent and len(text) > len(sent) and text.startswith(sent):
                text, sent = text[len(sent):], text  # this model repeats everything so far in each event
            else:
                sent += text
            if text:
                yield GenerationChunk(text=text)
        yield GenerationChunk(done=True, finish_reason="stop", usage=None)

    # -- embeddings -----------------------------------------------------------
    async def embed(self, manifest: ModelManifest, texts: List[str]) -> List[List[float]]:
        meta = await self.metadata(manifest)
        inputs, outputs = meta.get("inputs") or [], meta.get("outputs") or []
        source = next((i for i in inputs if i.get("datatype") == "BYTES"), None)
        target = next((o for o in outputs if str(o.get("datatype", "")).startswith("FP")), None)
        if source is None or target is None:
            raise RuntimeFailure(f"{self.name}: '{self.served(manifest)}' has no text input and floating-point output; it is not an "
                                 "embedding model this adapter can call", retryable=False)
        shape = [len(texts), 1] if len(source.get("shape") or []) >= 2 else [len(texts)]
        body = {"inputs": [{"name": source["name"], "shape": shape, "datatype": "BYTES", "data": list(texts)}],
                "outputs": [{"name": target["name"]}]}
        data = await http.acall(self._model(manifest, "/infer"), body, timeout=self._timeout)
        out = next((o for o in data.get("outputs") or [] if o.get("name") == target["name"]), None)
        if out is None or not out.get("data"):
            raise RuntimeFailure(f"{self.name}: no '{target['name']}' output in the reply", retryable=False)
        flat = out["data"]
        if len(flat) % len(texts):
            raise RuntimeFailure(f"{self.name}: {len(flat)} values cannot be {len(texts)} embeddings", retryable=False)
        width = len(flat) // len(texts)
        return [flat[i * width:(i + 1) * width] for i in range(len(texts))]

    async def dispose(self) -> None:
        return None
