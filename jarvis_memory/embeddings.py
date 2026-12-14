"""Embedders: turn text into unit vectors for similarity search."""

import math
import zlib
from collections import Counter
from typing import List, Optional, Protocol, runtime_checkable

import numpy as np

from jarvis_memory.text import is_content_word, stem, words


# Whole words dominate; bigrams add phrase sensitivity, character trigrams add
# tolerance for inflection and typos without drowning out the word signal.
_WEIGHTS = {"w": 1.0, "b": 0.5, "c": 0.25}


@runtime_checkable
class Embedder(Protocol):
    """``embed`` returns a float32 array of shape ``(len(texts), dim)`` with L2-normalised rows."""

    name: str
    is_remote: bool

    @property
    def dim(self) -> int: ...

    def embed(self, texts: List[str]) -> np.ndarray: ...


class HashingEmbedder:
    """Dependency-free embedder based on signed feature hashing.

    Features are stemmed words, adjacent-word bigrams and within-word character
    trigrams, weighted with sublinear term frequency. This is *vector-style*
    lexical matching: it is robust to inflection, word order and typos, and
    costs microseconds, but it has no notion of synonymy — "automobile" will
    not find "car". Configure ``llm.embed_model`` (see :class:`OllamaEmbedder`)
    for genuinely semantic recall.

    Hashing uses CRC32 rather than ``hash()``: Python salts ``hash()`` per
    process, which would make vectors persisted by one run meaningless to the
    next.
    """

    is_remote = False

    def __init__(self, dim: int = 384):
        self._dim = int(dim)
        self.name = f"hashing-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    @staticmethod
    def _features(text: str) -> Counter:
        feats: Counter = Counter()
        previous: Optional[str] = None
        for word in words(text):
            if not is_content_word(word):
                previous = None
                continue
            term = stem(word)
            feats["w:" + term] += 1
            if previous is not None:
                feats["b:" + previous + "_" + term] += 1
            previous = term
            padded = "#" + word + "#"
            for i in range(len(padded) - 2):
                feats["c:" + padded[i:i + 3]] += 1
        return feats

    def embed(self, texts: List[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for feature, count in self._features(text).items():
                h = zlib.crc32(feature.encode("utf-8"))
                sign = 1.0 if (h >> 31) & 1 else -1.0
                out[row, h % self._dim] += sign * _WEIGHTS[feature[0]] * (1.0 + math.log(count))
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out


class OllamaEmbedder:
    """Semantic embeddings from a model served by the local Ollama daemon."""

    is_remote = True  # network round-trip: callers move it off the event loop

    def __init__(self, model: str, *, host: Optional[str] = None, batch_size: int = 32):
        self.model = model
        self.name = f"ollama:{model}"
        self._host = host
        self._batch_size = batch_size
        self._client = None
        self._dim: Optional[int] = None

    def _get_client(self):
        if self._client is None:
            import ollama  # lazy: keeps the memory package importable without Ollama

            self._client = ollama.Client(host=self._host) if self._host else ollama.Client()
        return self._client

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.embed(["dimension probe"])
        return self._dim  # type: ignore[return-value]

    def embed(self, texts: List[str]) -> np.ndarray:
        client = self._get_client()
        chunks = []
        for start in range(0, len(texts), self._batch_size):
            response = client.embed(model=self.model, input=texts[start:start + self._batch_size])
            chunks.append(np.asarray(response["embeddings"], dtype=np.float32))
        if not chunks:
            return np.zeros((0, self._dim or 0), dtype=np.float32)
        out = np.concatenate(chunks, axis=0)
        self._dim = out.shape[1]
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        np.divide(out, norms, out=out, where=norms > 0)
        return out
