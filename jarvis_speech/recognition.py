"""Hardware-independent pieces of speech capture: endpointing and partial transcripts.

Both classes are pure logic over numbers and strings so they can be tested
without a microphone or an ASR model; ``jarvis_stt`` wires them to
sounddevice and Parakeet.
"""

import logging
import threading
import time
from typing import Callable, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


class SilenceEndpointer:
    """Decides when a silence-terminated recording is complete.

    Recording ends when the speaker has started talking and then stayed quiet
    for ``min_silence_s``. Two caps bound the wait: ``max_initial_silence_s``
    if nobody speaks at all, and ``max_utterance_s`` as a hard limit. Earlier
    the recorder used a single 3-second cap on the *whole* recording, which cut
    any longer sentence off mid-word.
    """

    def __init__(self, *, chunk_s: float, silence_threshold: float, min_silence_s: float,
                 max_initial_silence_s: float, max_utterance_s: float):
        self._chunk_s = chunk_s
        self._threshold = silence_threshold
        self._min_silence_s = min_silence_s
        self._max_initial_s = max_initial_silence_s
        self._max_utterance_s = max_utterance_s
        self.elapsed_s = 0.0
        self.silence_s = 0.0
        self.speech_started = False
        self.reason: Optional[str] = None

    def feed(self, peak: float) -> bool:
        """Account for one audio chunk with the given peak amplitude; True when recording should stop."""
        self.elapsed_s += self._chunk_s
        if peak >= self._threshold:
            self.speech_started = True
            self.silence_s = 0.0
        else:
            self.silence_s += self._chunk_s
        eps = self._chunk_s * 1e-3
        if self.speech_started and self.silence_s + eps >= self._min_silence_s:
            self.reason = "silence"
        elif not self.speech_started and self.elapsed_s + eps >= self._max_initial_s:
            self.reason = "no_speech"
        elif self.elapsed_s + eps >= self._max_utterance_s:
            self.reason = "max_duration"
        return self.reason is not None


class HypothesisStabilizer:
    """Turns a sequence of changing ASR hypotheses into a growing stable prefix.

    Re-transcribing a growing audio buffer makes the tail of each hypothesis
    flicker while earlier words settle. A word is committed once
    ``agreement`` consecutive hypotheses agree on it (and on everything before
    it); committed text never shrinks or changes.
    """

    def __init__(self, agreement: int = 2):
        self._agreement = max(2, agreement)
        self._recent: List[List[str]] = []
        self._stable: List[str] = []

    @property
    def stable_text(self) -> str:
        return " ".join(self._stable)

    def update(self, hypothesis: str) -> str:
        words = hypothesis.split()
        self._recent = (self._recent + [words])[-self._agreement:]
        if len(self._recent) == self._agreement:
            agreed = 0
            for column in zip(*self._recent):
                if any(_norm(w) != _norm(column[0]) for w in column):
                    break
                agreed += 1
            if agreed > len(self._stable) and all(
                _norm(a) == _norm(b) for a, b in zip(self._stable, words)
            ):
                self._stable = words[:agreed]
        return self.stable_text

    def reset(self) -> None:
        self._recent, self._stable = [], []


def _norm(word: str) -> str:
    return word.lower().strip(".,!?;:\"'")


class StreamingTranscriber:
    """Produces partial transcripts while audio is still being recorded.

    ``transcribe_fn(audio) -> str`` is called on the growing buffer no more
    often than every ``interval_s`` and only when at least ``min_new_audio_s``
    of new audio has arrived; results go through a :class:`HypothesisStabilizer`
    and ``on_partial`` is invoked whenever the stable prefix grows.

    Drive it either synchronously with :meth:`poll` or in the background with
    :meth:`start` / :meth:`stop` (one worker thread, never more than one
    transcription in flight).
    """

    def __init__(self, transcribe_fn: Callable[[np.ndarray], str], *, sample_rate: int,
                 on_partial: Optional[Callable[[str], None]] = None, interval_s: float = 0.7,
                 min_audio_s: float = 0.8, min_new_audio_s: float = 0.4, agreement: int = 2,
                 clock: Callable[[], float] = time.monotonic):
        self._transcribe = transcribe_fn
        self._sample_rate = sample_rate
        self._on_partial = on_partial
        self._interval_s = interval_s
        self._min_samples = int(min_audio_s * sample_rate)
        self._min_new = int(min_new_audio_s * sample_rate)
        self._clock = clock
        self._stabilizer = HypothesisStabilizer(agreement)
        self._last_run: Optional[float] = None
        self._last_size = 0
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self.passes = 0
        self.last_hypothesis = ""

    @property
    def stable_text(self) -> str:
        return self._stabilizer.stable_text

    def poll(self, audio: np.ndarray) -> Optional[str]:
        """Transcribe ``audio`` if a pass is due; return the stable prefix if it grew."""
        now = self._clock()
        if audio.size < self._min_samples or audio.size - self._last_size < self._min_new:
            return None
        if self._last_run is not None and now - self._last_run < self._interval_s:
            return None
        self._last_run = now
        self._last_size = audio.size
        before = self._stabilizer.stable_text
        self.last_hypothesis = self._transcribe(audio).strip()
        self.passes += 1
        stable = self._stabilizer.update(self.last_hypothesis)
        if stable != before:
            if self._on_partial:
                self._on_partial(stable)
            return stable
        return None

    def start(self, audio_source: Callable[[], np.ndarray], *, poll_s: float = 0.05) -> None:
        """Poll ``audio_source()`` (the buffer recorded so far) on a worker thread."""
        if self._thread is not None:
            return
        self._stop.clear()

        def run() -> None:
            while not self._stop.wait(poll_s):
                try:
                    self.poll(audio_source())
                except Exception:
                    # Partials are best-effort; the final pass is what matters.
                    logger.exception("partial transcription failed; partials disabled for this utterance")
                    self._stop.set()

        self._thread = threading.Thread(target=run, daemon=True, name="stt-partials")
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout)
