"""The speech synthesis pipeline and its runtime manager.

:class:`SpeechSynthesisOrchestrator` is the pipeline: an ordered, reconfigurable
list of stages that takes one text chunk to audio —

    normalise → emotion → prosody → [synthesis] → rate/pitch → loudness → gain
    → emphasis → enhance → edge fade → pauses

Text stages enrich a :class:`SynthesisJob`; audio stages are streaming block
processors, so audio flows to the speaker while the provider is still
generating the rest of the chunk.

:class:`SpeechProcessingManager` is what the application talks to. It owns the
chunker, a bounded queue and a single worker thread, so the thread streaming
LLM tokens only ever does cheap text segmentation; analysis, synthesis and DSP
happen on the worker. It also implements barge-in (:meth:`interrupt`) and
reports what was actually played through sink markers.
"""

import contextvars
import logging
import queue
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Protocol, Tuple

import numpy as np

from jarvis_core.errors import JarvisError, NotFound
from jarvis_core.ids import new_id
from jarvis_core.tracing import Observability
from jarvis_speech import dsp
from jarvis_speech.chunking import SpeechChunk, SpeechChunker
from jarvis_speech.emotion import EmotionAnalysisEngine, EmotionEstimate
from jarvis_speech.profiles import VoiceProfile, VoiceProfileManager
from jarvis_speech.prosody import ProsodyPlan, ProsodyPlanner
from jarvis_speech.providers import ProviderRegistry

logger = logging.getLogger(__name__)


class AudioSink(Protocol):
    """Where finished audio goes (a sound device, a file, a test recorder)."""

    sample_rate: int
    block_size: int

    def write(self, block: np.ndarray) -> None:
        """Queue one mono float32 block for playback. Must not block for long."""

    def mark(self, callback: Callable[[], None]) -> None:
        """Invoke ``callback`` when playback reaches this point in the stream."""

    def end_of_utterance(self) -> None: ...

    def flush(self) -> None:
        """Discard audio (and markers) not yet played, without an audible click."""


@dataclass
class SynthesisJob:
    """Everything known about one chunk as it moves through the pipeline."""

    chunk: SpeechChunk
    profile: VoiceProfile
    text: str
    user_text: str = ""
    previous: Tuple[str, ...] = ()
    emotion: Optional[EmotionEstimate] = None
    plan: Optional[ProsodyPlan] = None
    provider: Optional[str] = None
    estimated_samples: int = 0


# ---------------------------------------------------------------------------
# Stages
# ---------------------------------------------------------------------------


class Stage:
    """Base class for pipeline stages. ``kind`` is ``text``, ``synthesis`` or ``audio``."""

    name = "stage"
    kind = "text"
    description = ""

    def __init__(self):
        self.enabled = True

    def describe(self) -> dict:
        return {"name": self.name, "kind": self.kind, "enabled": self.enabled, "description": self.description}


class TextStage(Stage):
    kind = "text"

    def run(self, job: SynthesisJob) -> None:
        raise NotImplementedError


class AudioStage(Stage):
    """Streaming processor: ``begin`` once per chunk, ``process`` per block, ``finish`` for the tail."""

    kind = "audio"

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        pass

    def process(self, block: np.ndarray) -> np.ndarray:
        return block

    def finish(self) -> np.ndarray:
        return dsp._EMPTY


class NormalizeStage(TextStage):
    name = "normalize"
    description = "Collapse whitespace; chunks with nothing speakable are skipped."

    def run(self, job: SynthesisJob) -> None:
        job.text = " ".join(job.text.split())


class EmotionStage(TextStage):
    name = "emotion"
    description = "Estimate tone, intent, style, urgency and emphasis (uncertain inference)."

    def __init__(self, engine: EmotionAnalysisEngine, obs: Observability):
        super().__init__()
        self.engine = engine
        self._obs = obs

    def run(self, job: SynthesisJob) -> None:
        job.emotion = self.engine.analyze(
            job.chunk.display_text, user_text=job.user_text, previous=job.previous,
            is_question=job.chunk.is_question, is_exclamation=job.chunk.is_exclamation,
        )
        self._obs.emit("speech.emotion", {
            "utterance_id": job.chunk.utterance_id, "index": job.chunk.index, **job.emotion.to_dict(),
        })


class ProsodyStage(TextStage):
    name = "prosody"
    description = "Weighted mapping of the estimate and voice profile to rate, pitch, gain and pauses."

    def __init__(self, planner: ProsodyPlanner):
        super().__init__()
        self.planner = planner

    def run(self, job: SynthesisJob) -> None:
        job.plan = self.planner.plan(job.chunk, job.emotion, job.profile)


class SynthesisStage(Stage):
    name = "synthesis"
    kind = "synthesis"
    description = "Streaming synthesis by the selected provider, with fallback."


class RatePitchStage(AudioStage):
    name = "rate_pitch"
    description = "Speaking rate (WSOLA) and pitch (resampling) as post-processing."

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        plan = job.plan
        self._shifter = dsp.ProsodyShifter(
            sample_rate, rate=plan.rate if plan else 1.0, pitch_semitones=plan.pitch_semitones if plan else 0.0
        )

    def process(self, block: np.ndarray) -> np.ndarray:
        return self._shifter.process(block)

    def finish(self) -> np.ndarray:
        return self._shifter.flush()


class LoudnessStage(AudioStage):
    name = "loudness"
    description = "Running loudness normalisation across chunks and sentences."

    def __init__(self, target_dbfs: float):
        super().__init__()
        self._target = target_dbfs
        self._normalizer: Optional[dsp.LoudnessNormalizer] = None
        self._rate = 0

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        # The estimate deliberately survives across chunks: that is what keeps
        # consecutive sentences at the same level.
        if self._normalizer is None or self._rate != sample_rate:
            self._normalizer = dsp.LoudnessNormalizer(sample_rate, target_dbfs=self._target)
            self._rate = sample_rate

    def process(self, block: np.ndarray) -> np.ndarray:
        return self._normalizer.process(block)


class GainStage(AudioStage):
    name = "gain"
    description = "Planned loudness offset with a soft limiter."

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        self._db = job.plan.gain_db if job.plan else 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        return dsp.apply_gain_db(block, self._db)


class EmphasisStage(AudioStage):
    name = "emphasis"
    description = "Local lift on stressed words (position estimated from text)."

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        spans = job.plan.emphasis if job.plan else ()
        self._envelope = dsp.EmphasisEnvelope(spans, job.estimated_samples, sample_rate) if spans else None

    def process(self, block: np.ndarray) -> np.ndarray:
        return self._envelope.process(block) if self._envelope else block


class EnhanceStage(AudioStage):
    name = "enhance"
    description = "The voice profile's enhancement filter chain."

    def __init__(self, filters: dsp.FilterRegistry):
        super().__init__()
        self.filters = filters
        self._key = None
        self._chain: List[dsp.AudioFilter] = []

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        key = (job.profile.name, job.profile.version, sample_rate)
        if key != self._key:  # keep filter state across chunks of the same voice
            self._chain = self.filters.build_chain(job.profile.filters, sample_rate)
            self._key = key

    def process(self, block: np.ndarray) -> np.ndarray:
        for audio_filter in self._chain:
            block = audio_filter.process(block)
        return block


class EdgeFadeStage(AudioStage):
    name = "edge_fade"
    description = "Short fades at chunk edges so joins never click."

    def __init__(self, fade_ms: float):
        super().__init__()
        self._fade_ms = fade_ms

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        self._fader = dsp.EdgeFader(sample_rate, self._fade_ms)

    def process(self, block: np.ndarray) -> np.ndarray:
        return self._fader.process(block)

    def finish(self) -> np.ndarray:
        return self._fader.flush()


class PauseStage(AudioStage):
    name = "pauses"
    description = "Planned silence before and after the chunk."

    def begin(self, job: SynthesisJob, sample_rate: int) -> None:
        plan = job.plan
        self._rate = sample_rate
        self._before = plan.pause_before_ms if plan else 0
        self._after = plan.pause_after_ms if plan else 0

    def process(self, block: np.ndarray) -> np.ndarray:
        if self._before and block.size:
            lead, self._before = dsp.silence(self._before, self._rate), 0
            return np.concatenate([lead, block])
        return block

    def finish(self) -> np.ndarray:
        return dsp.silence(self._after, self._rate)


PIPELINE_PRESETS: Dict[str, Tuple[str, ...]] = {
    # name → stages that are switched OFF
    "full": (),
    "low_latency": ("emotion", "rate_pitch", "emphasis", "enhance"),
    "raw": ("emotion", "prosody", "rate_pitch", "loudness", "gain", "emphasis", "enhance", "pauses"),
}


class SpeechSynthesisOrchestrator:
    """Runs one chunk through the configured stages and a provider."""

    def __init__(self, config, obs: Observability, *, providers: ProviderRegistry, profiles: VoiceProfileManager,
                 emotion: Optional[EmotionAnalysisEngine] = None, planner: Optional[ProsodyPlanner] = None,
                 filters: Optional[dsp.FilterRegistry] = None):
        self.config = config
        self.obs = obs
        self.providers = providers
        self.profiles = profiles
        self.emotion = emotion or EmotionAnalysisEngine()
        self.planner = planner or ProsodyPlanner(
            profiles, smoothing=config.transition_smoothing, enabled=config.prosody_enabled
        )
        self.filters = filters or dsp.FilterRegistry()
        self._lock = threading.Lock()
        self._stages: List[Stage] = [
            NormalizeStage(), EmotionStage(self.emotion, obs), ProsodyStage(self.planner), SynthesisStage(),
            RatePitchStage(), LoudnessStage(config.loudness_target_dbfs), GainStage(), EmphasisStage(),
            EnhanceStage(self.filters), EdgeFadeStage(config.edge_fade_ms), PauseStage(),
        ]
        self.preset = "full"
        self._seconds_per_char = 0.065  # refined from real output as chunks complete
        if not config.emotion_enabled:
            self.set_enabled("emotion", False)
        if not config.loudness_normalize:
            self.set_enabled("loudness", False)

    # -- configuration ----------------------------------------------------
    def describe(self) -> List[dict]:
        with self._lock:
            return [stage.describe() for stage in self._stages]

    def _index(self, name: str) -> int:
        for index, stage in enumerate(self._stages):
            if stage.name == name:
                return index
        raise NotFound(f"speech pipeline has no stage '{name}'")

    def get_stage(self, name: str) -> Stage:
        with self._lock:
            return self._stages[self._index(name)]

    def set_enabled(self, name: str, enabled: bool) -> None:
        with self._lock:
            stage = self._stages[self._index(name)]
            if stage.kind == "synthesis":
                raise JarvisError("the synthesis stage cannot be disabled")
            stage.enabled = enabled

    def add_stage(self, stage: Stage, *, before: Optional[str] = None, after: Optional[str] = None) -> None:
        """Insert a stage. Text stages must stay before synthesis and audio stages after it."""
        with self._lock:
            if any(s.name == stage.name for s in self._stages):
                raise JarvisError(f"speech pipeline already has a stage '{stage.name}'")
            synth = self._index("synthesis")
            if before:
                position = self._index(before)
            elif after:
                position = self._index(after) + 1
            else:
                position = synth if stage.kind == "text" else len(self._stages)
            if (stage.kind == "text" and position > synth) or (stage.kind == "audio" and position <= synth):
                raise JarvisError(f"a {stage.kind} stage cannot be placed at that position")
            self._stages.insert(position, stage)

    def remove_stage(self, name: str) -> Stage:
        with self._lock:
            index = self._index(name)
            if self._stages[index].kind == "synthesis":
                raise JarvisError("the synthesis stage cannot be removed")
            return self._stages.pop(index)

    def replace_stage(self, name: str, stage: Stage) -> None:
        with self._lock:
            index = self._index(name)
            if self._stages[index].kind != stage.kind:
                raise JarvisError(f"stage '{name}' can only be replaced by another {self._stages[index].kind} stage")
            self._stages[index] = stage

    def apply_preset(self, name: str) -> None:
        if name not in PIPELINE_PRESETS:
            raise NotFound(f"unknown speech pipeline preset '{name}' (known: {sorted(PIPELINE_PRESETS)})")
        off = PIPELINE_PRESETS[name]
        with self._lock:
            for stage in self._stages:
                if stage.kind != "synthesis":
                    stage.enabled = stage.name not in off
            self.preset = name

    # -- execution --------------------------------------------------------
    def run(self, job: SynthesisJob, emit: Callable[[np.ndarray], None], *, sink_rate: int,
            should_stop: Callable[[], bool] = lambda: False,
            on_first_audio: Optional[Callable[[], None]] = None) -> dict:
        """Synthesise ``job`` and pass finished audio (at ``sink_rate``) to ``emit``.

        Returns a summary; raises ``SpeechProviderError`` if no provider could speak the text.
        """
        with self._lock:
            stages = [s for s in self._stages if s.enabled]
        started = time.perf_counter()
        for stage in stages:
            if stage.kind == "text":
                stage.run(job)
        if not job.text:
            return {"skipped": True, "samples": 0}

        plan = job.plan
        audio_stages: List[AudioStage] = [s for s in stages if s.kind == "audio"]
        preference = job.profile.providers or self.config.providers
        stream = self.providers.synthesize(job.text, plan, voice=job.profile.voice_sample, preference=preference)
        self.obs.emit("speech.synth.start", {
            "utterance_id": job.chunk.utterance_id, "index": job.chunk.index, "chars": len(job.text),
            "plan": plan.to_dict() if plan else None,
        })

        resampler: Optional[dsp.Resampler] = None
        samples_in = samples_out = 0
        first_audio_ms: Optional[float] = None
        stopped = False

        def deliver(audio: np.ndarray) -> None:
            nonlocal samples_out
            if resampler is not None:
                audio = resampler.process(audio)
            if audio.size:
                samples_out += audio.size
                emit(audio)

        iterator = iter(stream)
        try:
            for block in iterator:
                if should_stop():
                    stopped = True
                    break
                if first_audio_ms is None:
                    first_audio_ms = (time.perf_counter() - started) * 1000.0
                    rate = stream.provider.sample_rate
                    job.provider = stream.provider.name
                    rate_factor = plan.rate if plan else 1.0
                    job.estimated_samples = int(len(job.text) * self._seconds_per_char * rate / rate_factor)
                    for stage in audio_stages:
                        stage.begin(job, rate)
                    if rate != sink_rate:
                        resampler = dsp.Resampler(rate / sink_rate)
                    self.obs.emit("speech.synth.first_audio", {
                        "utterance_id": job.chunk.utterance_id, "index": job.chunk.index,
                        "provider": job.provider, "latency_ms": round(first_audio_ms, 2),
                    })
                    if on_first_audio:
                        on_first_audio()
                samples_in += block.size
                for stage in audio_stages:
                    block = stage.process(block)
                deliver(block)
        finally:
            iterator.close()

        if not stopped and first_audio_ms is not None:
            for position, stage in enumerate(audio_stages):
                tail = stage.finish()
                for later in audio_stages[position + 1:]:
                    tail = later.process(tail)
                deliver(tail)
            rate = stream.provider.sample_rate
            if not stream.truncated and len(job.text) >= 8:
                measured = samples_in / rate / len(job.text)
                self._seconds_per_char += 0.3 * (measured - self._seconds_per_char)

        summary = {
            "skipped": False, "stopped": stopped, "provider": job.provider, "attempts": list(stream.attempts),
            "truncated": stream.truncated, "samples": samples_out,
            "audio_ms": round(samples_out * 1000.0 / sink_rate, 1),
            "first_audio_ms": None if first_audio_ms is None else round(first_audio_ms, 2),
            "synth_ms": round((time.perf_counter() - started) * 1000.0, 2),
        }
        self.obs.emit("speech.synth.end", {
            "utterance_id": job.chunk.utterance_id, "index": job.chunk.index, **summary,
        })
        return summary


# ---------------------------------------------------------------------------
# Manager
# ---------------------------------------------------------------------------


@dataclass
class _Utterance:
    id: str
    user_text: str
    profile: str
    context: contextvars.Context
    started: float
    first_text: Optional[float] = None
    first_audio: Optional[float] = None
    spoken: List[str] = field(default_factory=list)
    chunks: int = 0


class SpeechProcessingManager:
    def __init__(self, config, obs: Observability, *, providers: ProviderRegistry, profiles: VoiceProfileManager,
                 sink: AudioSink, shutdown_event: Optional[threading.Event] = None):
        self.config = config
        self.obs = obs
        self.providers = providers
        self.profiles = profiles
        self.sink = sink
        self.orchestrator = SpeechSynthesisOrchestrator(config, obs, providers=providers, profiles=profiles)
        if providers.on_event is None:
            providers.on_event = lambda event_type, data: obs.emit(event_type, data)
        self.chunker = SpeechChunker(
            min_chunk_chars=config.min_chunk_chars, max_chunk_chars=config.max_chunk_chars,
            first_chunk_max_chars=config.first_chunk_max_chars, max_chunk_tokens=config.max_chunk_tokens,
        )
        self._framer = dsp.BlockFramer(getattr(sink, "block_size", 256))
        self._queue: "queue.Queue" = queue.Queue(maxsize=max(1, config.queue_max_chunks))
        self._shutdown = shutdown_event or threading.Event()
        self._stopped = threading.Event()
        self._state = threading.Condition()  # guards the counters below
        self._sink_lock = threading.RLock()  # serialises sink writes against interrupt()
        self._generation = 0
        self._outstanding = 0
        self._pending: "OrderedDict[Tuple[str, int], SpeechChunk]" = OrderedDict()
        self._resume: List[SpeechChunk] = []
        self._utterance: Optional[_Utterance] = None
        self._feed_lock = threading.Lock()
        self._chunks_spoken = 0
        self._interrupts = 0
        self._errors = 0
        self._last_plan: Optional[dict] = None
        self._last_emotion: Optional[dict] = None
        self._last_provider: Optional[str] = None
        self._recent: deque = deque(maxlen=20)
        self._worker = threading.Thread(target=self._run, daemon=True, name="speech-synthesis")
        self._worker.start()

    # -- public API -------------------------------------------------------
    def begin_utterance(self, user_text: Optional[str] = None, *, profile: Optional[str] = None) -> str:
        """Start a new spoken reply. ``user_text`` is the request it answers (context for tone)."""
        name = profile or self.config.default_profile
        if not self.profiles.exists(name):
            raise NotFound(f"voice profile '{name}' does not exist")
        with self._feed_lock:
            utterance = _Utterance(
                id=new_id("utt"), user_text=user_text or "", profile=name,
                context=contextvars.copy_context(), started=time.perf_counter(),
            )
            self._utterance = utterance
            self.chunker.reset(utterance.id)
            with self._state:
                self._resume = []
        self.obs.emit("speech.utterance.start", {"utterance_id": utterance.id, "profile": name})
        self._enqueue(("begin", self._generation, utterance, None))
        return utterance.id

    def feed_text(self, delta: str) -> List[SpeechChunk]:
        """Add streamed reply text. Returns the chunks completed by it (already queued for speech).

        Blocks only if the synthesis queue is full (back-pressure), which with
        the default depth means the model is dozens of sentences ahead of the voice.
        """
        with self._feed_lock:
            if self._utterance is None:
                raise JarvisError("feed_text() called before begin_utterance()")
            utterance = self._utterance
            if utterance.first_text is None and delta.strip():
                utterance.first_text = time.perf_counter()
            chunks = self.chunker.feed(delta)
            self._submit(utterance, chunks)
        return chunks

    def end_utterance(self) -> List[SpeechChunk]:
        """Signal the end of the reply; flushes and queues whatever text is still buffered."""
        with self._feed_lock:
            utterance = self._utterance
            if utterance is None:
                return []
            chunks = self.chunker.flush()
            self._submit(utterance, chunks)
            self._utterance = None
        self._enqueue(("end", self._generation, utterance, None))
        return chunks

    def say(self, text: str, *, profile: Optional[str] = None, user_text: Optional[str] = None) -> List[SpeechChunk]:
        """Speak a complete piece of text as its own utterance."""
        self.begin_utterance(user_text, profile=profile)
        return self.feed_text(text) + self.end_utterance()

    def interrupt(self) -> List[SpeechChunk]:
        """Barge-in: stop speaking now. Returns the chunks that were not (fully) played."""
        with self._sink_lock:
            with self._state:
                self._generation += 1
                unspoken = list(self._pending.values())
                self._pending.clear()
                self._resume = unspoken
                self._interrupts += 1
                self._state.notify_all()
            self._drain_queue()
            self._framer.clear()
            self.sink.flush()
        with self._feed_lock:
            self._utterance = None
            self.chunker.reset()
        self.obs.emit("speech.interrupt", {
            "dropped_chunks": len(unspoken), "indices": [c.index for c in unspoken],
        })
        return unspoken

    def resume_point(self) -> List[SpeechChunk]:
        """Chunks not yet played: after an interrupt, what was cut off; otherwise what is still queued."""
        with self._state:
            return list(self._resume) if self._resume else list(self._pending.values())

    def wait_idle(self, timeout: Optional[float] = None, *, playback: bool = True) -> bool:
        """Wait until all queued text is synthesised and (with ``playback``) played."""
        with self._state:
            return self._state.wait_for(
                lambda: self._outstanding == 0 and not (playback and self._pending), timeout
            )

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the worker thread. Idempotent."""
        if self._stopped.is_set():
            return
        self._stopped.set()
        with self._state:
            self._generation += 1
            self._pending.clear()
            self._state.notify_all()
        self._drain_queue()
        if self._worker.is_alive() and threading.current_thread() is not self._worker:
            self._worker.join(timeout)
            if self._worker.is_alive():
                logger.warning("Shutdown: speech synthesis worker did not exit cleanly.")

    def stats(self) -> dict:
        with self._state:
            recent = list(self._recent)
            return {
                "queue_depth": self._queue.qsize(),
                "queue_capacity": self._queue.maxsize,
                "outstanding": self._outstanding,
                "awaiting_playback": len(self._pending),
                "chunks_spoken": self._chunks_spoken,
                "interrupts": self._interrupts,
                "errors": self._errors,
                "provider": self._last_provider,
                "last_plan": self._last_plan,
                "last_emotion": self._last_emotion,
                "pipeline_preset": self.orchestrator.preset,
                "utterances": recent,
                "time_to_first_audio_ms": recent[-1]["time_to_first_audio_ms"] if recent else None,
            }

    def describe_pipeline(self) -> dict:
        return {
            "preset": self.orchestrator.preset,
            "stages": self.orchestrator.describe(),
            "providers": self.providers.describe(),
            "analyzers": self.orchestrator.emotion.analyzers(),
            "filters": self.orchestrator.filters.names(),
            "profiles": [p.name for p in self.profiles.list()],
            "default_profile": self.config.default_profile,
            "sink": {"sample_rate": self.sink.sample_rate, "block_size": self._framer.block_size},
            "chunker": {
                "min_chunk_chars": self.chunker.min_chunk_chars,
                "max_chunk_chars": self.chunker.max_chunk_chars,
                "first_chunk_max_chars": self.chunker.first_chunk_max_chars,
            },
        }

    # -- queueing ---------------------------------------------------------
    def _submit(self, utterance: _Utterance, chunks: List[SpeechChunk]) -> None:
        for chunk in chunks:
            self.obs.emit("speech.chunk", {
                "utterance_id": utterance.id, "index": chunk.index, "text": chunk.display_text,
                "boundary": chunk.boundary, "est_tokens": chunk.est_tokens, "final": chunk.is_final,
            })
            generation = self._generation
            with self._state:
                self._pending[(utterance.id, chunk.index)] = chunk
            if not self._enqueue(("chunk", generation, utterance, chunk)):
                with self._state:
                    self._pending.pop((utterance.id, chunk.index), None)

    def _enqueue(self, item) -> bool:
        with self._state:
            self._outstanding += 1
        while not self._stopped.is_set() and not self._shutdown.is_set() and item[1] == self._generation:
            try:
                self._queue.put(item, timeout=0.05)
                return True
            except queue.Full:
                continue
        self._done()
        return False

    def _done(self) -> None:
        with self._state:
            self._outstanding -= 1
            self._state.notify_all()

    def _drain_queue(self) -> None:
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return
            self._done()

    # -- worker -----------------------------------------------------------
    def _run(self) -> None:
        while not self._stopped.is_set() and not self._shutdown.is_set():
            try:
                kind, generation, utterance, chunk = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                if generation != self._generation:
                    continue
                if kind == "begin":
                    self.orchestrator.planner.reset()
                elif kind == "chunk":
                    utterance.context.copy().run(self._synthesize, utterance, chunk, generation)
                else:
                    self._finish_utterance(utterance, generation)
            except Exception:
                logger.exception("speech worker failed on a %s item", kind)
            finally:
                self._done()

    def _synthesize(self, utterance: _Utterance, chunk: SpeechChunk, generation: int) -> None:
        key = (utterance.id, chunk.index)
        job = SynthesisJob(
            chunk=chunk, profile=self.profiles.get(utterance.profile), text=chunk.speech_text,
            user_text=utterance.user_text, previous=tuple(utterance.spoken[-3:]),
        )
        marked = False

        def mark_start() -> None:
            nonlocal marked
            if not marked:
                marked = True
                self.sink.mark(lambda: self._playback("start", utterance, chunk, generation))

        def emit(audio: np.ndarray) -> None:
            with self._sink_lock:
                if generation != self._generation:
                    return
                blocks = self._framer.push(audio)
                if not blocks:
                    return
                mark_start()
                if utterance.first_audio is None:
                    utterance.first_audio = time.perf_counter()
                for block in blocks:
                    self.sink.write(block)

        stale = lambda: generation != self._generation or self._stopped.is_set() or self._shutdown.is_set()
        with self.obs.span("speech.synthesize", "speech", utterance_id=utterance.id, index=chunk.index,
                           chars=len(chunk.speech_text)) as scope:
            try:
                summary = self.orchestrator.run(job, emit, sink_rate=self.sink.sample_rate, should_stop=stale)
                scope.set(**summary)
            except JarvisError as exc:
                scope.fail(str(exc))
                summary = None
                with self._state:
                    self._errors += 1
                self.obs.emit("speech.error", {"utterance_id": utterance.id, "index": chunk.index, "error": str(exc)})

        with self._state:
            if job.plan is not None:
                self._last_plan = job.plan.to_dict()
            if job.emotion is not None:
                self._last_emotion = job.emotion.to_dict()
            if job.provider:
                self._last_provider = job.provider
        if chunk.speech_text:
            utterance.spoken.append(chunk.display_text)
        utterance.chunks += 1

        with self._sink_lock:
            if generation != self._generation:
                return
            if summary is None:
                # Nothing was (reliably) played for this chunk; do not leave it pending forever.
                with self._state:
                    self._pending.pop(key, None)
                    self._state.notify_all()
                return
            mark_start()
            self.sink.mark(lambda: self._playback("end", utterance, chunk, generation))

    def _finish_utterance(self, utterance: _Utterance, generation: int) -> None:
        with self._sink_lock:
            if generation != self._generation:
                return
            for block in self._framer.flush():
                self.sink.write(block)
            self.sink.end_of_utterance()
        now = utterance.first_audio
        record = {
            "utterance_id": utterance.id,
            "chunks": utterance.chunks,
            "profile": utterance.profile,
            "time_to_first_audio_ms": None if now is None else round((now - utterance.started) * 1000.0, 2),
            "first_text_to_audio_ms": None if now is None or utterance.first_text is None
            else round((now - utterance.first_text) * 1000.0, 2),
        }
        with self._state:
            self._recent.append(record)
        utterance.context.copy().run(self.obs.emit, "speech.utterance.end", record)

    def _playback(self, edge: str, utterance: _Utterance, chunk: SpeechChunk, generation: int) -> None:
        """Runs on the sink's playback thread when a chunk starts or finishes playing."""
        if generation != self._generation:
            return
        if edge == "end":
            with self._state:
                if self._pending.pop((utterance.id, chunk.index), None) is not None:
                    self._chunks_spoken += 1
                self._state.notify_all()
        utterance.context.copy().run(self.obs.emit, f"speech.chunk.playback_{edge}", {
            "utterance_id": utterance.id, "index": chunk.index, "text": chunk.display_text,
        })
