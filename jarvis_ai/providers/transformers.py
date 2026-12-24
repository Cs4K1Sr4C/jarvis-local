"""Hugging Face Transformers, in-process: text generation and embeddings from a safetensors model directory.

For models that no inference server is serving. A dedicated server (vLLM, llama.cpp, Triton) batches concurrent requests
and is the better choice under load; this adapter runs one generation at a time per model and says so through its
concurrency limit.

Safety: only safetensors weights are loaded (``use_safetensors=True``), repository code is never executed
(``trust_remote_code=False``) and nothing is fetched (``local_files_only=True``).
"""
from __future__ import annotations

import asyncio
import importlib.util
import threading
from typing import AsyncIterator, Callable, Iterator, List, Optional

from jarvis_ai.contracts import GenerationChunk, GenerationRequest, ModelManifest, ModelRuntime, RuntimeFailure, RuntimeHealth

_DTYPES = {"fp16": "float16", "bf16": "bfloat16", "fp32": "float32"}
_END = object()


class TorchEngine:
    """One loaded model. Everything that touches torch lives here, so the adapter above can be tested without it."""

    def __init__(self, path: str, *, kind: str, device: Optional[str], precision: Optional[str]):
        try:
            import torch
            import transformers
        except ImportError:
            raise RuntimeFailure("the torch and transformers packages are not installed", retryable=False) from None
        self._torch = torch
        transformers.utils.logging.disable_progress_bar()  # a server process has no terminal to draw one on
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        on_gpu = self.device.startswith("cuda")
        dtype = getattr(torch, _DTYPES.get(precision or "", "float16" if on_gpu else "float32"))
        before = torch.cuda.memory_allocated() if on_gpu else 0
        common = dict(local_files_only=True, trust_remote_code=False)
        self.tokenizer = transformers.AutoTokenizer.from_pretrained(path, **common)
        loader = transformers.AutoModelForCausalLM if kind == "llm" else transformers.AutoModel
        key = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"  # renamed in Transformers 5
        self.model = loader.from_pretrained(path, use_safetensors=True, **{key: dtype}, **common).to(self.device).eval()
        self.memory_mb = round((torch.cuda.memory_allocated() - before) / 2**20, 1) if on_gpu else None
        self.context_length = getattr(self.model.config, "max_position_embeddings", None)
        self.detail = f"{self.device}/{str(dtype).split('.')[-1]}"

    def generate(self, messages: List[dict], parameters: dict, stop: threading.Event) -> Iterator[str]:
        import transformers

        torch, tokenizer = self._torch, self.tokenizer
        clean = [{"role": m.get("role", "user"), "content": m.get("content") or ""} for m in messages]
        if getattr(tokenizer, "chat_template", None):
            prompt = tokenizer.apply_chat_template(clean, tokenize=False, add_generation_prompt=True)
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in clean) + "\nassistant:"
        inputs = tokenizer(prompt, return_tensors="pt").to(self.device)
        streamer = transformers.TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)

        class Stop(transformers.StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return stop.is_set()

        temperature = parameters.get("temperature")
        sample = temperature is not None and float(temperature) > 0
        options = dict(inputs, streamer=streamer, max_new_tokens=int(parameters.get("max_tokens") or 512), do_sample=sample,
                       stopping_criteria=transformers.StoppingCriteriaList([Stop()]),
                       pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
        if sample:
            options["temperature"] = float(temperature)
            if parameters.get("top_p") is not None:
                options["top_p"] = float(parameters["top_p"])
        if parameters.get("seed") is not None:
            torch.manual_seed(int(parameters["seed"]))
        failure: List[BaseException] = []

        def run() -> None:
            try:
                with torch.inference_mode():
                    output = self.model.generate(**options)
                self.completion_tokens = int(output.shape[-1]) - self.prompt_tokens
            except BaseException as exc:  # reported on the consuming side
                failure.append(exc)
                streamer.end()

        worker = threading.Thread(target=run, name="transformers-generate", daemon=True)
        self.prompt_tokens, self.completion_tokens = int(inputs["input_ids"].shape[-1]), None
        worker.start()
        try:
            for piece in streamer:
                if piece:
                    yield piece
        finally:
            stop.set()
            worker.join(timeout=30)
        if failure:
            raise failure[0]

    def embed(self, texts: List[str]) -> List[List[float]]:
        torch = self._torch
        rows: List[List[float]] = []
        for start in range(0, len(texts), 16):
            batch = self.tokenizer(list(texts[start:start + 16]), padding=True, truncation=True, return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            rows.extend(torch.nn.functional.normalize(pooled.float(), dim=-1).cpu().tolist())
        return rows

    def close(self) -> None:
        self.model = None
        if self.device.startswith("cuda"):
            self._torch.cuda.empty_cache()


class TransformersProvider:
    name = backend = "transformers"
    endpoint = None
    holds_models = False

    def __init__(self, *, engine_factory: Optional[Callable] = None):
        self._factory = engine_factory or TorchEngine
        self._engines: dict = {}
        self._busy: dict = {}

    @staticmethod
    def served(manifest: ModelManifest) -> str:
        return manifest.id

    async def initialize(self) -> None:
        return None

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        path = manifest.files.get("path")
        if not path or manifest.format != "safetensors":
            raise RuntimeFailure(f"{manifest.id}: the Transformers adapter loads safetensors model directories only", retryable=False)
        kind = "llm" if manifest.category in ("llm", "multimodal") else "encoder"

        def make():
            return self._factory(path, kind=kind, device=manifest.runtime.get("device"), precision=manifest.runtime.get("quantization"))
        try:
            engine = await asyncio.get_running_loop().run_in_executor(None, make)
        except RuntimeFailure:
            raise
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            raise RuntimeFailure(f"Transformers could not load {manifest.id}: {text[:300]}", oom="out of memory" in text.lower()) from exc
        self._engines[manifest.id] = engine
        self._busy[manifest.id] = asyncio.Lock()
        return ModelRuntime(manifest.id, manifest.name, memory_mb=getattr(engine, "memory_mb", None),
                            context_length=getattr(engine, "context_length", None), detail=getattr(engine, "detail", ""))

    async def unload_model(self, manifest: ModelManifest) -> None:
        engine = self._engines.pop(manifest.id, None)
        self._busy.pop(manifest.id, None)
        if engine is not None and hasattr(engine, "close"):
            await asyncio.get_running_loop().run_in_executor(None, engine.close)

    async def is_resident(self, manifest: ModelManifest) -> bool:
        return manifest.id in self._engines

    async def tool_protocol(self, manifest: ModelManifest) -> str:
        return "bracket"

    async def stream(self, request: GenerationRequest) -> AsyncIterator[GenerationChunk]:
        engine = self._engines.get(request.model)
        if engine is None:
            raise RuntimeFailure(f"{request.model} is not loaded")
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def pump() -> None:
            try:
                for piece in engine.generate(request.messages, dict(request.parameters), stop):
                    loop.call_soon_threadsafe(queue.put_nowait, piece)
                loop.call_soon_threadsafe(queue.put_nowait, _END)
            except BaseException as exc:
                loop.call_soon_threadsafe(queue.put_nowait, exc)

        async with self._busy[request.model]:  # one generation at a time per model: the weights are shared, the KV cache is not
            worker = loop.run_in_executor(None, pump)
            produced = 0
            try:
                while True:
                    item = await queue.get()
                    if item is _END:
                        break
                    if isinstance(item, BaseException):
                        text = f"{type(item).__name__}: {item}"
                        raise RuntimeFailure(f"Transformers failed: {text[:300]}", oom="out of memory" in text.lower()) from item
                    produced += 1
                    yield GenerationChunk(text=item)
            finally:
                stop.set()  # also on cancellation: the generation thread checks it between tokens
                await asyncio.shield(worker)
            limit = int(request.parameters.get("max_tokens") or 512)
            tokens = getattr(engine, "completion_tokens", None) or produced
            yield GenerationChunk(text="", done=True, finish_reason="length" if tokens >= limit else "stop",
                                  usage={"prompt_tokens": getattr(engine, "prompt_tokens", None), "completion_tokens": tokens})

    async def embed(self, manifest: ModelManifest, texts: List[str]) -> List[List[float]]:
        engine = self._engines.get(manifest.id)
        if engine is None:
            raise RuntimeFailure(f"{manifest.id} is not loaded")
        try:
            return await asyncio.get_running_loop().run_in_executor(None, engine.embed, list(texts))
        except Exception as exc:
            raise RuntimeFailure(f"Transformers failed: {type(exc).__name__}: {exc}") from exc

    async def health(self) -> RuntimeHealth:
        ok = self._factory is not TorchEngine or all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
        return RuntimeHealth(ok, self.backend, detail="" if ok else "the torch and transformers packages are not installed",
                             models=tuple(self._engines))

    async def dispose(self) -> None:
        for engine in list(self._engines.values()):
            if hasattr(engine, "close"):
                engine.close()
        self._engines.clear()
