"""Provider abstraction for speech synthesis and recognition.

The pipeline talks to engines only through the two protocols below, so adding
another TTS or STT engine means writing one adapter class and registering it —
nothing else in the speech stack changes. Heavy libraries are imported inside
the adapters' methods, keeping this module importable on machines (and in
tests) without torch, Pocket TTS or NeMo installed.
"""

import importlib.util
import logging
import threading
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Protocol, Sequence, Set

import numpy as np

from jarvis_core.errors import JarvisError
from jarvis_speech.dsp import as_mono

logger = logging.getLogger(__name__)


class SpeechProviderError(JarvisError):
    code = "speech_provider_failed"


class SpeechSynthesisProvider(Protocol):
    name: str
    sample_rate: int
    capabilities: Set[str]  # e.g. {"streaming", "voice_clone", "native_rate"}

    def available(self) -> bool:
        """Cheap check that the engine can be used on this machine."""

    def load(self) -> None:
        """Load models. Idempotent; may be slow."""

    def synthesize_stream(self, text: str, plan: Any, *, voice: Optional[str] = None) -> Iterator[np.ndarray]:
        """Yield mono float32 audio at ``sample_rate`` as it is generated.

        ``plan`` is the chunk's ProsodyPlan; engines with native controls (see
        ``capabilities``) may honour it, others ignore it and the pipeline
        applies it as post-processing.
        """

    def close(self) -> None: ...


class PocketTTSProvider:
    """Adapter for Kyutai Pocket TTS (streaming, voice cloning from a reference sample)."""

    name = "pocket_tts"
    capabilities = {"streaming", "voice_clone"}

    def __init__(self, default_voice: Optional[str] = None):
        self.sample_rate = 24000  # replaced by the model's actual rate on load()
        self.default_voice = default_voice
        self._model = None
        self._voices: Dict[str, Any] = {}
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self._model is not None or importlib.util.find_spec("pocket_tts") is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            from pocket_tts import TTSModel

            logger.info("TTS Loading Pocket TTS model...")
            self._model = TTSModel.load_model()
            self.sample_rate = int(self._model.sample_rate)

    def voice_state(self, sample_path: str) -> Any:
        """Voice embedding for a reference sample; computed once per path."""
        self.load()
        with self._lock:
            if sample_path not in self._voices:
                logger.info("TTS Computing voice embeddings")
                self._voices[sample_path] = self._model.get_state_for_audio_prompt(sample_path)
                logger.info("TTS Finished voice state.")
            return self._voices[sample_path]

    def synthesize_stream(self, text: str, plan: Any = None, *, voice: Optional[str] = None) -> Iterator[np.ndarray]:
        sample = voice or self.default_voice
        if not sample:
            raise SpeechProviderError("pocket_tts: no reference voice sample configured")
        state = self.voice_state(sample)
        for chunk in self._model.generate_audio_stream(state, text):
            audio = chunk.detach().cpu().numpy().astype(np.float32, copy=False).flatten()
            if audio.size:
                yield audio

    def close(self) -> None:
        with self._lock:
            self._model = None
            self._voices.clear()


class _Breaker:
    __slots__ = ("failures", "open_until")

    def __init__(self):
        self.failures = 0
        self.open_until = 0.0


class ProviderRegistry:
    """Registered synthesis providers, with preference ordering, fallback and circuit breaking."""

    def __init__(self, *, failure_threshold: int = 3, cooldown_s: float = 30.0,
                 clock: Callable[[], float] = time.monotonic,
                 on_event: Optional[Callable[[str, dict], None]] = None):
        self._providers: Dict[str, SpeechSynthesisProvider] = {}
        self._breakers: Dict[str, _Breaker] = {}
        self._order: List[str] = []
        self._threshold = failure_threshold
        self._cooldown = cooldown_s
        self._clock = clock
        self._lock = threading.Lock()
        self.on_event = on_event

    def register(self, provider: SpeechSynthesisProvider, *, default: bool = False) -> None:
        with self._lock:
            self._providers[provider.name] = provider
            self._breakers.setdefault(provider.name, _Breaker())
            if provider.name in self._order:
                self._order.remove(provider.name)
            self._order.insert(0, provider.name) if default else self._order.append(provider.name)

    def unregister(self, name: str) -> None:
        with self._lock:
            provider = self._providers.pop(name, None)
            self._breakers.pop(name, None)
            if name in self._order:
                self._order.remove(name)
        if provider is not None:
            provider.close()

    def get(self, name: str) -> SpeechSynthesisProvider:
        return self._providers[name]

    def names(self) -> List[str]:
        return list(self._order)

    def candidates(self, preference: Sequence[str] = ()) -> List[SpeechSynthesisProvider]:
        """Usable providers, preferred ones first; circuit-open and unavailable ones are skipped."""
        with self._lock:
            ordered = [n for n in preference if n in self._providers]
            ordered += [n for n in self._order if n not in ordered]
            now = self._clock()
            usable = [self._providers[n] for n in ordered if self._breakers[n].open_until <= now]
        return [p for p in usable if _safe_available(p)]

    def describe(self) -> List[dict]:
        now = self._clock()
        with self._lock:
            return [
                {
                    "name": name,
                    "sample_rate": self._providers[name].sample_rate,
                    "capabilities": sorted(self._providers[name].capabilities),
                    "available": _safe_available(self._providers[name]),
                    "consecutive_failures": self._breakers[name].failures,
                    "circuit_open": self._breakers[name].open_until > now,
                }
                for name in self._order
            ]

    def synthesize(self, text: str, plan: Any, *, voice: Optional[str] = None,
                   preference: Sequence[str] = ()) -> "SynthesisStream":
        """Open a stream for ``text`` with automatic fallback (see :class:`SynthesisStream`)."""
        return SynthesisStream(self, text, plan, voice, list(preference))

    # -- breaker bookkeeping ---------------------------------------------
    def _succeeded(self, name: str) -> None:
        with self._lock:
            breaker = self._breakers.get(name)
            if breaker:
                breaker.failures = 0

    def _failed(self, name: str, error: str, next_name: Optional[str]) -> None:
        opened = False
        with self._lock:
            breaker = self._breakers.get(name)
            if breaker:
                breaker.failures += 1
                if breaker.failures >= self._threshold:
                    breaker.open_until = self._clock() + self._cooldown
                    breaker.failures = 0
                    opened = True
        logger.warning("TTS provider %s failed: %s", name, error)
        if self.on_event:
            self.on_event("speech.provider_fallback", {
                "provider": name, "error": error, "fallback": next_name, "circuit_opened": opened,
            })

    def close(self) -> None:
        for provider in list(self._providers.values()):
            try:
                provider.close()
            except Exception:
                logger.exception("closing TTS provider %s failed", provider.name)


def _safe_available(provider: SpeechSynthesisProvider) -> bool:
    try:
        return bool(provider.available())
    except Exception:
        return False


class SynthesisStream:
    """Iterator over one chunk's audio that falls back across providers.

    A provider that raises — or finishes without producing audio — *before its
    first block* is abandoned and the next candidate is tried for the same
    text. Once audio has been emitted the chunk is committed to that provider:
    a later failure ends the chunk early (and is recorded against the
    provider) because retrying would speak the beginning twice.
    """

    def __init__(self, registry: ProviderRegistry, text: str, plan: Any, voice: Optional[str], preference: List[str]):
        self._registry = registry
        self._text = text
        self._plan = plan
        self._voice = voice
        self._preference = preference
        self.provider: Optional[SpeechSynthesisProvider] = None
        self.attempts: List[str] = []
        self.truncated = False

    def __iter__(self) -> Iterator[np.ndarray]:
        candidates = self._registry.candidates(self._preference)
        if not candidates:
            raise SpeechProviderError("no speech synthesis provider is available")
        last_error = "no audio produced"
        for position, provider in enumerate(candidates):
            following = candidates[position + 1].name if position + 1 < len(candidates) else None
            self.attempts.append(provider.name)
            produced = False
            try:
                provider.load()
                for block in provider.synthesize_stream(self._text, self._plan, voice=self._voice):
                    audio = as_mono(block)
                    if not audio.size:
                        continue
                    if not produced:
                        produced = True
                        self.provider = provider
                    yield audio
            except GeneratorExit:
                raise
            except Exception as exc:
                last_error = f"{type(exc).__name__}: {exc}"
                self._registry._failed(provider.name, last_error, None if produced else following)
                if produced:
                    self.truncated = True
                    return
                continue
            if produced:
                self._registry._succeeded(provider.name)
                return
            last_error = "no audio produced"
            self._registry._failed(provider.name, last_error, following)
        raise SpeechProviderError(f"all speech providers failed ({', '.join(self.attempts)}): {last_error}")


# ---------------------------------------------------------------------------
# Recognition
# ---------------------------------------------------------------------------


class SpeechRecognitionProvider(Protocol):
    name: str
    sample_rate: int

    def available(self) -> bool: ...

    def load(self) -> None: ...

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe mono float32 audio at ``sample_rate``."""

    def close(self) -> None: ...


class ParakeetProvider:
    """Adapter for NVIDIA Parakeet via NeMo."""

    name = "parakeet"

    def __init__(self, model_name: str = "nvidia/parakeet-tdt-0.6b-v2", *, sample_rate: int = 16000,
                 device: Optional[str] = None):
        self.model_name = model_name
        self.sample_rate = sample_rate
        self.device = device
        self.model = None
        self._lock = threading.Lock()

    def available(self) -> bool:
        return self.model is not None or importlib.util.find_spec("nemo") is not None

    def load(self) -> None:
        with self._lock:
            if self.model is not None:
                return
            import torch
            import nemo.collections.asr as nemo_asr

            if self.device is None:
                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            # NeMo and Lhotse install their own very chatty handlers on import.
            for name in ("nemo_logger", "lhotse", "nemo.collections.common.data.lhotse"):
                noisy = logging.getLogger(name)
                for handler in list(noisy.handlers):
                    noisy.removeHandler(handler)
                noisy.propagate = False
                noisy.disabled = True

            model = nemo_asr.models.ASRModel.from_pretrained(model_name=self.model_name)
            model.eval()
            model.to(self.device)
            if self.device == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True
                try:
                    torch.set_float32_matmul_precision("high")
                except Exception:
                    pass
            self.model = model

    def transcribe(self, audio: np.ndarray) -> str:
        self.load()
        import torch

        # NeMo's transcribe is not re-entrant; partial and final passes share the model.
        with self._lock, torch.no_grad():
            out = self.model.transcribe(audio=audio, batch_size=1, num_workers=0, verbose=False, timestamps=False)
        first = out[0]
        return (first.text if hasattr(first, "text") else str(first)).strip()

    def close(self) -> None:
        with self._lock:
            self.model = None


class RecognitionRegistry:
    """Registered recognition providers; the first available one in preference order is used."""

    def __init__(self):
        self._providers: Dict[str, SpeechRecognitionProvider] = {}

    def register(self, provider: SpeechRecognitionProvider) -> None:
        self._providers[provider.name] = provider

    def names(self) -> List[str]:
        return list(self._providers)

    def select(self, preference: Sequence[str] = ()) -> SpeechRecognitionProvider:
        ordered = [n for n in preference if n in self._providers]
        ordered += [n for n in self._providers if n not in ordered]
        for name in ordered:
            if _safe_available(self._providers[name]):
                return self._providers[name]
        raise SpeechProviderError("no speech recognition provider is available")
