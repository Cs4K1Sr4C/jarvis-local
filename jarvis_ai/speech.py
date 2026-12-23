"""Local speech: ASR and TTS through registered local models, and voice interaction profiles.

The existing speech pipeline (chunking, prosody, playback, barge-in) is kept:
this module adds engines to its registries. Recognition and synthesis go
through the inference gateway, so they are routed, scheduled on the GPU,
policy-checked and audited like every other model call.

Two in-process adapters are provided for the most common local engines:
faster-whisper (CTranslate2 Whisper) and Piper. Servers that speak the
OpenAI audio API (speaches, faster-whisper-server, openedai-speech, Riva
front-ends) need no adapter: register them as a runtime.
"""

import asyncio
import io
import re
import shutil
import subprocess
import wave
from typing import Any, Callable, Iterator, List, Optional, Set

import numpy as np

from jarvis_ai.contracts import ModelManifest, ModelRuntime, ModelUnavailable, RuntimeFailure, RuntimeHealth, USABLE
from jarvis_core.errors import NotFound, SchemaValidationError

SAMPLE_RATE = 16000


# -- audio helpers -----------------------------------------------------------

def wav_bytes(audio: np.ndarray, sample_rate: int) -> bytes:
    pcm = (np.clip(np.asarray(audio, dtype=np.float32).reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(sample_rate)
        out.writeframes(pcm.tobytes())
    return buffer.getvalue()


def wav_array(data: bytes) -> tuple:
    """(mono float32 samples, sample rate) from 16-bit PCM WAV bytes."""
    try:
        with wave.open(io.BytesIO(data), "rb") as src:
            if src.getsampwidth() != 2:
                raise RuntimeFailure("the speech engine returned audio that is not 16-bit PCM", retryable=False)
            samples = np.frombuffer(src.readframes(src.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
            if src.getnchannels() > 1:
                samples = samples.reshape(-1, src.getnchannels()).mean(axis=1)
            return samples, src.getframerate()
    except (wave.Error, EOFError) as exc:
        raise RuntimeFailure(f"the speech engine returned audio that is not WAV: {exc}", retryable=False) from None


def resample(audio: np.ndarray, source: int, target: int) -> np.ndarray:
    if source == target or audio.size == 0:
        return audio
    positions = np.linspace(0, audio.size - 1, int(round(audio.size * target / source)))
    return np.interp(positions, np.arange(audio.size), audio).astype(np.float32)


def noise_gate(audio: np.ndarray, sample_rate: int, *, frame_ms: float = 20.0, ratio: float = 2.5) -> np.ndarray:
    """Attenuate frames that are no louder than the recording's own noise floor."""
    frame = max(1, int(sample_rate * frame_ms / 1000.0))
    usable = audio[: audio.size - audio.size % frame]
    if usable.size < frame * 5:
        return audio
    frames = usable.reshape(-1, frame)
    energy = np.sqrt((frames ** 2).mean(axis=1))
    floor = np.percentile(energy, 10)
    gain = np.where(energy > floor * ratio, 1.0, 0.1).astype(np.float32)
    kernel = np.ones(3, dtype=np.float32) / 3.0  # soften the edges so words are not clipped
    gain = np.convolve(gain, kernel, mode="same")
    out = audio.copy()
    out[: usable.size] = (frames * gain[:, None]).reshape(-1)
    return out


# -- voice interaction profiles ----------------------------------------------

_FIELDS = {
    "language": (str, type(None)), "voice": (str, type(None)), "speed": (int, float), "barge_in": (bool,), "vad_sensitivity": (int, float),
    "noise_suppression": (bool,), "silence_ms": (int, float), "wake_word": (str, type(None)), "asr_model": (str, type(None)),
    "tts_model": (str, type(None)), "local_asr": (bool,), "local_tts": (bool,), "description": (str,),
}
DEFAULT_PROFILE = {"language": None, "voice": None, "speed": 1.0, "barge_in": False, "vad_sensitivity": 0.5, "noise_suppression": False,
                   "silence_ms": 600, "wake_word": None, "asr_model": None, "tts_model": None, "local_asr": False, "local_tts": False,
                   "description": "Defaults."}
_RANGES = {"speed": (0.5, 2.0), "vad_sensitivity": (0.0, 1.0), "silence_ms": (150, 5000)}


class InteractionProfiles:
    """How a conversation is conducted: language, voice, pace, interruption, endpointing — not which agent answers.

    Profiles name no agent and no engine internals; ``asr_model`` / ``tts_model``
    are optional registry ids, and otherwise the workload assignment decides.
    Tone, pitch and expressiveness stay in the existing voice profiles
    (``jarvis_speech.profiles``), which apply to every engine.
    """

    KEY = "voice_interaction"

    def __init__(self, settings, registry):
        self._settings, self._registry = settings, registry

    def _data(self) -> dict:
        data = self._settings.get(self.KEY) or {}
        return {"active": data.get("active", "default"), "profiles": dict({"default": dict(DEFAULT_PROFILE)}, **(data.get("profiles") or {}))}

    def list(self) -> dict:
        return self._data()

    def get(self, name: str) -> dict:
        profiles = self._data()["profiles"]
        if name not in profiles:
            raise NotFound(f"no voice interaction profile '{name}'")
        return dict(DEFAULT_PROFILE, **profiles[name], name=name)

    def active(self) -> dict:
        data = self._data()
        return self.get(data["active"] if data["active"] in data["profiles"] else "default")

    def save(self, name: str, values: dict, *, by: str) -> dict:
        if not re.fullmatch(r"[a-z0-9][a-z0-9_\-]{0,31}", name or ""):
            raise SchemaValidationError("profile names are lowercase letters, digits, '-' or '_'")
        profile = dict(DEFAULT_PROFILE, **self._data()["profiles"].get(name, {}))
        for key, value in values.items():
            if key not in _FIELDS or not isinstance(value, _FIELDS[key]) or (isinstance(value, bool) and bool not in _FIELDS[key]):
                raise SchemaValidationError(f"voice interaction profile: '{key}' is unknown or has the wrong type")
            if key in _RANGES and not _RANGES[key][0] <= value <= _RANGES[key][1]:
                raise SchemaValidationError(f"voice interaction profile: {key} must be within {_RANGES[key]}")
            profile[key] = value
        for key, category in (("asr_model", "asr"), ("tts_model", "tts")):
            if profile[key] and self._registry.get(profile[key]).category != category:
                raise SchemaValidationError(f"{profile[key]} is not a {category} model")
        data = self._data()
        data["profiles"][name] = profile
        self._settings.set(self.KEY, data, by=by, note=f"voice interaction profile {name}")
        return self.get(name)

    def activate(self, name: str, *, by: str) -> dict:
        data = self._data()
        if name not in data["profiles"]:
            raise NotFound(f"no voice interaction profile '{name}'")
        data["active"] = name
        self._settings.set(self.KEY, data, by=by, note=f"activated voice interaction profile {name}")
        return self.get(name)

    def delete(self, name: str, *, by: str) -> None:
        data = self._data()
        if name == "default" or name not in data["profiles"]:
            raise SchemaValidationError("the default profile cannot be deleted" if name == "default" else f"no profile '{name}'")
        del data["profiles"][name]
        data["active"] = "default" if data["active"] == name else data["active"]
        self._settings.set(self.KEY, data, by=by, note=f"deleted voice interaction profile {name}")

    @staticmethod
    def endpointing(profile: dict) -> dict:
        """Recorder settings: a more sensitive detector treats quieter audio as speech."""
        return {"silence_threshold": round(0.001 + (1.0 - float(profile["vad_sensitivity"])) * 0.018, 4),
                "min_silence_duration": float(profile["silence_ms"]) / 1000.0}

    @staticmethod
    def after_wake_word(profile: dict, text: str) -> Optional[str]:
        """The command following the wake word, or ``None`` when one is required and was not said (matched on the transcript)."""
        word = (profile.get("wake_word") or "").strip().lower()
        if not word:
            return text
        match = re.match(r"^\W*(?:hey |ok |okay )?" + re.escape(word) + r"\b[\s,.:!?-]*", text.strip(), re.I)
        return text.strip()[match.end():].strip() if match else None


class BargeInMonitor:
    """Decides, from microphone levels while the assistant is speaking, that the user has started to talk over it.

    Sustained speech is required (``hold_ms``), so a cough or a door does not
    cut the answer off. Without echo cancellation the assistant's own voice
    from loudspeakers can trigger it: use headphones, or leave ``barge_in`` off.
    """

    def __init__(self, *, threshold: float, chunk_s: float, hold_ms: float = 240.0):
        self._threshold, self._chunk_s, self._hold_s = threshold, chunk_s, hold_ms / 1000.0
        self.speech_s = 0.0
        self.triggered = False

    def feed(self, peak: float) -> bool:
        self.speech_s = self.speech_s + self._chunk_s if peak >= self._threshold else 0.0
        if not self.triggered and self.speech_s + 1e-9 >= self._hold_s:
            self.triggered = True
            return True
        return False


def watch_microphone(profile: dict, on_barge_in: Callable[[], None], stop, *, chunk_s: float = 0.03, stream_factory: Optional[Callable] = None):
    """Listen while the assistant speaks; call ``on_barge_in`` once if the user talks over it. Returns the worker thread."""
    import threading

    monitor = BargeInMonitor(threshold=InteractionProfiles.endpointing(profile)["silence_threshold"] * 3.0, chunk_s=chunk_s)

    def run() -> None:
        try:
            if stream_factory is None:
                import sounddevice as sd
                stream = sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype="float32", blocksize=int(SAMPLE_RATE * chunk_s))
            else:
                stream = stream_factory()
            with stream:
                while not stop.is_set():
                    block, _ = stream.read(int(SAMPLE_RATE * chunk_s))
                    if monitor.feed(float(np.abs(block).max()) if len(block) else 0.0):
                        on_barge_in()
                        return
        except Exception:  # no microphone, or it is busy: the answer simply cannot be interrupted by voice
            return

    thread = threading.Thread(target=run, daemon=True, name="barge-in")
    thread.start()
    return thread


# -- engines for the existing speech registries ---------------------------------

class LocalRecognitionProvider:
    """``SpeechRecognitionProvider`` backed by whichever local ASR model the gateway routes to."""

    name = "local-asr"
    sample_rate = SAMPLE_RATE

    def __init__(self, ai):
        self._ai = ai
        self.last: dict = {}

    def available(self) -> bool:
        return any(m.status in USABLE + ("idle", "executing", "loaded") for m in self._ai.registry.list(category="asr"))

    def load(self) -> None:
        return None  # loaded by the resource manager on first use, like every model

    def transcribe_detailed(self, audio: np.ndarray, *, timestamps: bool = False, language: Optional[str] = None) -> dict:
        profile = self._ai.voice.active()
        audio = np.asarray(audio, dtype=np.float32).reshape(-1)
        if profile["noise_suppression"]:
            audio = noise_gate(audio, self.sample_rate)
        self.last = self._ai.call_sync(self._ai.gateway.transcribe(
            wav_bytes(audio, self.sample_rate), language=language or profile["language"], timestamps=timestamps, model=profile["asr_model"]))
        return self.last

    def transcribe(self, audio: np.ndarray) -> str:
        heard = self.transcribe_detailed(audio)["text"].strip()
        command = InteractionProfiles.after_wake_word(self._ai.voice.active(), heard)
        return command if command is not None else ""

    def close(self) -> None:
        return None


class LocalSynthesisProvider:
    """``SpeechSynthesisProvider`` backed by whichever local TTS model the gateway routes to."""

    name = "local-tts"
    capabilities: Set[str] = set()

    def __init__(self, ai, *, sample_rate: int = 22050, block: int = 4096):
        self._ai, self.sample_rate, self._block = ai, sample_rate, block

    def available(self) -> bool:
        return any(m.status in USABLE + ("idle", "executing", "loaded") for m in self._ai.registry.list(category="tts"))

    def load(self) -> None:
        return None

    def synthesize_stream(self, text: str, plan: Any = None, *, voice: Optional[str] = None) -> Iterator[np.ndarray]:
        profile = self._ai.voice.active()
        result = self._ai.call_sync(self._ai.gateway.synthesize(
            text, voice=voice or profile["voice"], speed=float(profile["speed"]), language=profile["language"], model=profile["tts_model"]))
        samples, rate = wav_array(result["audio"])
        samples = resample(samples, rate, self.sample_rate)
        for start in range(0, samples.size, self._block):
            yield samples[start:start + self._block]

    def close(self) -> None:
        return None


# -- in-process runtime adapters -------------------------------------------------

class FasterWhisperProvider:
    """Whisper through CTranslate2 (the ``faster-whisper`` package), loaded in-process on the GPU."""

    name = backend = "faster-whisper"
    endpoint = None
    holds_models = False

    def __init__(self, *, factory: Optional[Callable] = None, device: str = "cuda", compute_type: str = "float16"):
        self._factory, self._device, self._compute = factory, device, compute_type
        self._models: dict = {}

    def _make(self, path: str, device: str, compute_type: str):
        if self._factory is not None:
            return self._factory(path, device, compute_type)
        try:
            from faster_whisper import WhisperModel
        except ImportError:
            raise RuntimeFailure("the faster-whisper package is not installed", retryable=False) from None
        return WhisperModel(path, device=device, compute_type=compute_type)

    async def initialize(self) -> None:
        return None

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        path = manifest.files.get("path")
        if not path:
            raise RuntimeFailure(f"{manifest.id} has no local files", retryable=False)
        chosen = manifest.runtime.get("device")
        device = chosen or self._device
        compute = manifest.runtime.get("quantization") or (self._compute if device == "cuda" else "int8")
        loop, note = asyncio.get_running_loop(), ""
        try:
            self._models[manifest.id] = await loop.run_in_executor(None, self._make, path, device, compute)
        except RuntimeFailure:
            raise
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            oom = "out of memory" in text.lower()
            # No usable CUDA (no GPU, or a driver older than the runtime): run on the CPU rather than not at all. Not when the
            # operator chose the device, and not on out-of-memory, which is the resource manager's business.
            if chosen or oom or device == "cpu" or not any(mark in text.lower() for mark in ("cuda", "cudnn", "cublas", "libcu")):
                raise RuntimeFailure(f"faster-whisper could not load {manifest.id}: {text}", oom=oom) from exc
            try:
                device, compute, note = "cpu", "int8", f" (CUDA is not usable: {str(exc)[:120]})"
                self._models[manifest.id] = await loop.run_in_executor(None, self._make, path, device, compute)
            except Exception as again:
                raise RuntimeFailure(f"faster-whisper could not load {manifest.id}: {type(again).__name__}: {again}") from again
        return ModelRuntime(manifest.id, manifest.name, detail=f"{device}/{compute}{note}")

    async def unload_model(self, manifest: ModelManifest) -> None:
        self._models.pop(manifest.id, None)

    async def is_resident(self, manifest: ModelManifest) -> bool:
        return manifest.id in self._models

    async def transcribe(self, manifest: ModelManifest, audio: bytes, *, language: Optional[str] = None, timestamps: bool = False) -> dict:
        model = self._models.get(manifest.id)
        if model is None:
            raise RuntimeFailure(f"{manifest.id} is not loaded")
        samples, rate = wav_array(audio)
        samples = resample(samples, rate, SAMPLE_RATE)

        def work() -> dict:
            segments, info = model.transcribe(samples, language=language[:2] if language else None)
            rows = [{"start": round(s.start, 2), "end": round(s.end, 2), "text": s.text.strip()} for s in segments]
            return {"text": " ".join(r["text"] for r in rows).strip(), "language": getattr(info, "language", language),
                    "language_probability": getattr(info, "language_probability", None), "segments": rows if timestamps else []}
        try:
            return await asyncio.get_running_loop().run_in_executor(None, work)
        except Exception as exc:
            text = f"{type(exc).__name__}: {exc}"
            raise RuntimeFailure(f"faster-whisper failed: {text}", oom="out of memory" in text.lower()) from exc

    async def health(self) -> RuntimeHealth:
        ok = self._factory is not None
        if not ok:
            import importlib.util
            ok = importlib.util.find_spec("faster_whisper") is not None
        return RuntimeHealth(ok, self.backend, detail="" if ok else "the faster-whisper package is not installed", models=tuple(self._models))

    async def dispose(self) -> None:
        self._models.clear()


class PiperProvider:
    """Piper voices through the ``piper`` command-line program: one short-lived process per sentence, text on stdin, PCM on stdout."""

    name = backend = "piper"
    endpoint = None
    holds_models = True  # nothing stays loaded between requests

    def __init__(self, *, binary: str = "piper", runner: Optional[Callable[[List[str], bytes], bytes]] = None, timeout_s: float = 60.0,
                 allowed: tuple = ("piper",)):
        self._binary, self._runner, self._timeout, self._allowed = binary, runner, timeout_s, allowed

    def _run(self, argv: List[str], text: bytes) -> bytes:
        if self._runner is not None:
            return self._runner(argv, text)
        done = subprocess.run(argv, input=text, capture_output=True, timeout=self._timeout, check=False)  # noqa: S603 (fixed argv, no shell)
        if done.returncode != 0:
            raise RuntimeFailure(f"piper exited with {done.returncode}: {done.stderr[-300:].decode('utf-8', 'replace')}")
        return done.stdout

    def _resolve(self) -> str:
        if "piper" not in self._allowed:
            raise RuntimeFailure("piper is not on the approved launcher list (ai.launchers)", retryable=False)
        binary = shutil.which(self._binary) if self._runner is None else self._binary
        if not binary:
            raise RuntimeFailure("the piper program is not installed", retryable=False)
        return binary

    async def initialize(self) -> None:
        return None

    async def load_model(self, manifest: ModelManifest) -> ModelRuntime:
        self._resolve()
        if not manifest.files.get("path"):
            raise RuntimeFailure(f"{manifest.id} has no local files", retryable=False)
        return ModelRuntime(manifest.id, manifest.name, detail="started per request")

    async def unload_model(self, manifest: ModelManifest) -> None:
        return None

    async def synthesize(self, manifest: ModelManifest, text: str, *, voice: Optional[str] = None, speed: float = 1.0, format: str = "wav") -> bytes:
        argv = [self._resolve(), "--model", manifest.files["path"], "--output-raw", "--length_scale", f"{1.0 / max(0.25, speed):.3f}"]
        if voice and voice.isdigit():
            argv += ["--speaker", voice]
        if manifest.runtime.get("device") == "cuda":
            argv.append("--cuda")
        pcm = await asyncio.get_running_loop().run_in_executor(None, self._run, argv, text.replace("\n", " ").encode() + b"\n")
        # Discovery records the voice's rate (from its .onnx.json) under defaultParameters; "low" voices are 16 kHz, not 22.05.
        rate = int(manifest.configuration.get("sampleRate") or (manifest.configuration.get("defaultParameters") or {}).get("sampleRate") or 22050)
        return wav_bytes(np.frombuffer(pcm[: len(pcm) - len(pcm) % 2], dtype="<i2").astype(np.float32) / 32768.0, rate)

    async def health(self) -> RuntimeHealth:
        try:
            return RuntimeHealth(True, self.backend, detail=self._resolve())
        except RuntimeFailure as exc:
            return RuntimeHealth(False, self.backend, detail=str(exc))

    async def dispose(self) -> None:
        return None


def describe_speech(ai) -> dict:
    """What the Speech Studio shows: engines, models by language, the active interaction profile and its recorder settings."""
    def rows(category):
        return [{"id": m.id, "name": m.name, "status": m.status, "languages": m.languages, "backend": m.backend} for m in ai.registry.list(category=category)]
    active = ai.voice.active()
    return {"asr": rows("asr"), "tts": rows("tts"), "profiles": ai.voice.list(), "active": active,
            "endpointing": InteractionProfiles.endpointing(active),
            "pipeline": ["microphone", "voice activity detection", "streaming ASR", "intent", "Pantheon routing", "LLM", "speech chunking", "TTS", "playback"]}


__all__ = ["BargeInMonitor", "watch_microphone", "DEFAULT_PROFILE", "FasterWhisperProvider", "InteractionProfiles", "LocalRecognitionProvider", "LocalSynthesisProvider",
           "ModelUnavailable", "PiperProvider", "describe_speech", "noise_gate", "resample", "wav_array", "wav_bytes"]
