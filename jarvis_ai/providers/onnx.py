"""ONNX Runtime, in-process: embeddings, cross-encoder reranking, text classification, speaker embeddings.

The session runs on the first execution provider that is both requested and present: TensorRT (only when the manifest asks,
because building an engine takes minutes), CUDA, then CPU. Which one was actually used is reported back in the load detail —
a CUDA build of onnxruntime silently falls back to CPU when its libraries are missing, and that should be visible.

An ONNX file is a graph of declared operators, not code: loading one does not execute anything from the model file. Text
models need the ``tokenizer.json`` that sits next to the graph; it is read with the ``tokenizers`` package.
"""
from __future__ import annotations

import asyncio
import importlib.util
import json
import os
from typing import Callable, List, Optional

import numpy as np

from jarvis_ai.contracts import ModelManifest, ModelRuntime, RuntimeFailure, RuntimeHealth

_PREFERRED = ("CUDAExecutionProvider", "CPUExecutionProvider")
_MAX_BATCH = 32


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=-1, keepdims=True)


class _Loaded:
    def __init__(self, session, tokenizer, config: dict, providers: List[str]):
        self.session, self.tokenizer, self.config, self.providers = session, tokenizer, config, providers
        self.inputs = [i.name for i in session.get_inputs()]
        self.outputs = [o.name for o in session.get_outputs()]


class OnnxRuntimeProvider:
    name = backend = "onnxruntime"
    endpoint = None
    holds_models = False

    def __init__(self, *, session_factory: Optional[Callable] = None, tokenizer_factory: Optional[Callable] = None):
        self._session_factory, self._tokenizer_factory = session_factory, tokenizer_factory
        self._models: dict = {}

    # -- loading ----------------------------------------------------------
    @staticmethod
    def graph_path(manifest: ModelManifest) -> str:
        path = manifest.files.get("path")
        if not path:
            raise RuntimeFailure(f"{manifest.id} has no local files", retryable=False)
        if os.path.isdir(path):
            wanted = manifest.runtime.get("file")
            names = sorted(n for n in os.listdir(path) if n.lower().endswith(".onnx"))
            chosen = wanted if wanted in names else ("model.onnx" if "model.onnx" in names else (names[0] if names else None))
            if not chosen:
                raise RuntimeFailure(f"{manifest.id}: no .onnx file in {path}", retryable=False)
            return os.path.join(path, chosen)
        return path

    def _execution_providers(self, manifest: ModelManifest) -> List[str]:
        import onnxruntime as ort

        available = ort.get_available_providers()
        wanted = list(manifest.runtime.get("executionProviders") or [])
        if manifest.runtime.get("device") == "cpu":
            wanted = ["CPUExecutionProvider"]
        chosen = [p for p in (wanted or _PREFERRED) if p in available]
        if "CPUExecutionProvider" not in chosen:
            chosen.append("CPUExecutionProvider")
        return chosen

    def _open(self, manifest: ModelManifest) -> _Loaded:
        graph = self.graph_path(manifest)
        directory = os.path.dirname(graph)
        config = {}
        if os.path.isfile(os.path.join(directory, "config.json")):
            with open(os.path.join(directory, "config.json"), encoding="utf-8") as handle:
                config = json.load(handle)
        if self._session_factory is not None:
            session, used = self._session_factory(graph), ["stand-in"]
        else:
            try:
                import onnxruntime as ort
            except ImportError:
                raise RuntimeFailure("the onnxruntime package is not installed", retryable=False) from None
            options = ort.SessionOptions()
            threads = manifest.runtime.get("threads")
            if threads:
                options.intra_op_num_threads = int(threads)
            session = ort.InferenceSession(graph, sess_options=options, providers=self._execution_providers(manifest))
            used = list(session.get_providers())
        tokenizer = None
        tokenizer_file = os.path.join(directory, "tokenizer.json")
        if self._tokenizer_factory is not None:
            tokenizer = self._tokenizer_factory(directory)
        elif os.path.isfile(tokenizer_file):
            try:
                from tokenizers import Tokenizer
            except ImportError:
                raise RuntimeFailure("the tokenizers package is not installed", retryable=False) from None
            tokenizer = Tokenizer.from_file(tokenizer_file)
            limit = int(manifest.configuration.get("maxContextLength") or config.get("max_position_embeddings") or 512)
            tokenizer.enable_truncation(max_length=min(limit, 8192))
            pad = config.get("pad_token_id") or 0
            tokenizer.enable_padding(pad_id=pad, pad_token=tokenizer.id_to_token(pad) or "[PAD]")
        return _Loaded(session, tokenizer, config, used)

    async def initialize(self) -> None:
        return None

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        try:
            loaded = await asyncio.get_running_loop().run_in_executor(None, self._open, manifest)
        except RuntimeFailure:
            raise
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            raise RuntimeFailure(f"ONNX Runtime could not load {manifest.id}: {text[:300]}", oom="allocate" in text.lower()) from exc
        self._models[manifest.id] = loaded
        return ModelRuntime(manifest.id, manifest.name, detail=loaded.providers[0])

    async def unload_model(self, manifest: ModelManifest) -> None:
        self._models.pop(manifest.id, None)

    async def is_resident(self, manifest: ModelManifest) -> bool:
        return manifest.id in self._models

    def _get(self, manifest: ModelManifest, *, text: bool = True) -> _Loaded:
        loaded = self._models.get(manifest.id)
        if loaded is None:
            raise RuntimeFailure(f"{manifest.id} is not loaded")
        if text and loaded.tokenizer is None:
            raise RuntimeFailure(f"{manifest.id} has no tokenizer.json next to its graph", retryable=False)
        return loaded

    async def _run(self, work):
        try:
            return await asyncio.get_running_loop().run_in_executor(None, work)
        except RuntimeFailure:
            raise
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            raise RuntimeFailure(f"ONNX Runtime failed: {text[:300]}", oom="allocate" in text.lower()) from exc

    # -- text -------------------------------------------------------------
    @staticmethod
    def _feed(loaded: _Loaded, encodings) -> dict:
        feed = {"input_ids": np.array([e.ids for e in encodings], dtype=np.int64),
                "attention_mask": np.array([e.attention_mask for e in encodings], dtype=np.int64),
                "token_type_ids": np.array([e.type_ids for e in encodings], dtype=np.int64)}
        return {k: v for k, v in feed.items() if k in loaded.inputs}

    async def embed(self, manifest: ModelManifest, texts: List[str]) -> List[List[float]]:
        loaded = self._get(manifest)
        pooling = manifest.runtime.get("pooling", "mean")

        def work() -> List[List[float]]:
            rows: List[List[float]] = []
            for start in range(0, len(texts), _MAX_BATCH):
                encodings = loaded.tokenizer.encode_batch(list(texts[start:start + _MAX_BATCH]))
                feed = self._feed(loaded, encodings)
                outputs = dict(zip(loaded.outputs, loaded.session.run(None, feed)))
                if "sentence_embedding" in outputs:
                    vectors = np.asarray(outputs["sentence_embedding"], dtype=np.float32)
                else:
                    hidden = next((np.asarray(v) for v in outputs.values() if np.asarray(v).ndim == 3), None)
                    if hidden is None:
                        raise RuntimeFailure(f"{manifest.id} does not produce token embeddings; is it an embedding model?", retryable=False)
                    if pooling == "cls":
                        vectors = hidden[:, 0]
                    else:
                        mask = feed["attention_mask"][..., None].astype(np.float32)
                        vectors = (hidden * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1e-9)
                norms = np.linalg.norm(vectors, axis=1, keepdims=True)
                rows.extend((vectors / np.maximum(norms, 1e-12)).astype(np.float32).tolist())
            return rows
        return await self._run(work)

    def _logits(self, loaded: _Loaded, pairs: list) -> np.ndarray:
        parts = []
        for start in range(0, len(pairs), _MAX_BATCH):
            encodings = loaded.tokenizer.encode_batch(pairs[start:start + _MAX_BATCH])
            parts.append(np.asarray(loaded.session.run(None, self._feed(loaded, encodings))[0], dtype=np.float32))
        logits = np.concatenate(parts) if parts else np.zeros((0, 1), dtype=np.float32)
        return logits.reshape(len(pairs), -1)

    async def rerank(self, manifest: ModelManifest, query: str, documents: List[str], top_n: Optional[int] = None) -> List[dict]:
        loaded = self._get(manifest)

        def work() -> List[dict]:
            logits = self._logits(loaded, [(query, d) for d in documents])
            # One logit: relevance. Two or more: the last class is "relevant".
            scores = 1 / (1 + np.exp(-logits[:, 0])) if logits.shape[1] == 1 else _softmax(logits)[:, -1]
            rows = sorted(({"index": i, "score": round(float(s), 6)} for i, s in enumerate(scores)), key=lambda r: -r["score"])
            return rows[:top_n or len(rows)]
        return await self._run(work)

    async def classify(self, manifest: ModelManifest, texts: List[str], *, top_k: int = 3) -> List[dict]:
        loaded = self._get(manifest)
        names = {int(k): v for k, v in (loaded.config.get("id2label") or {}).items()}

        def work() -> List[dict]:
            logits = self._logits(loaded, list(texts))
            if logits.shape[1] == 1:
                raise RuntimeFailure(f"{manifest.id} has a single output; it is a reranker, not a classifier", retryable=False)
            results = []
            for row in _softmax(logits):
                order = np.argsort(-row)[:top_k]
                scores = [{"label": names.get(int(i), f"LABEL_{int(i)}"), "score": round(float(row[i]), 4)} for i in order]
                results.append({"label": scores[0]["label"], "score": scores[0]["score"], "scores": scores})
            return results
        return await self._run(work)

    # -- audio ------------------------------------------------------------
    async def speaker_embedding(self, manifest: ModelManifest, features: List[np.ndarray]) -> List[List[float]]:
        """One unit-length voice embedding per feature matrix (frames × mel bins, as the model was trained on)."""
        loaded = self._get(manifest, text=False)

        def work() -> List[List[float]]:
            rows = []
            for matrix in features:
                output = loaded.session.run(None, {loaded.inputs[0]: np.asarray(matrix, dtype=np.float32)[None]})[0]
                vector = np.asarray(output, dtype=np.float32).reshape(-1)
                rows.append((vector / max(float(np.linalg.norm(vector)), 1e-12)).tolist())
            return rows
        return await self._run(work)

    # -- health -----------------------------------------------------------
    async def health(self) -> RuntimeHealth:
        ok = self._session_factory is not None or importlib.util.find_spec("onnxruntime") is not None
        detail = ""
        if ok and self._session_factory is None:
            import onnxruntime as ort
            detail = "execution providers: " + ", ".join(ort.get_available_providers())
        return RuntimeHealth(ok, self.backend, detail=detail if ok else "the onnxruntime package is not installed", models=tuple(self._models))

    async def dispose(self) -> None:
        self._models.clear()
