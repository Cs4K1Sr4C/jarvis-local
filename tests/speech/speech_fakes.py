"""Deterministic stand-ins for hardware and models (a TTS engine and a sound device)."""

import threading
import time
from typing import Callable, Iterator, List, Optional

import numpy as np


class ToneProvider:
    """Fake TTS: a sine whose length is proportional to the text length."""

    capabilities = {"streaming"}

    def __init__(self, name="tone", *, sample_rate=24000, freq=220.0, seconds_per_char=0.01, amplitude=0.3,
                 delay_s=0.0, fail_times=0, fail_after_blocks: Optional[int] = None, empty=False, is_available=True):
        self.name = name
        self.sample_rate = sample_rate
        self.freq = freq
        self.seconds_per_char = seconds_per_char
        self.amplitude = amplitude
        self.delay_s = delay_s
        self.fail_times = fail_times
        self.fail_after_blocks = fail_after_blocks
        self.empty = empty
        self.is_available = is_available
        self.calls: List[str] = []
        self.loaded = 0

    def available(self) -> bool:
        return self.is_available

    def load(self) -> None:
        self.loaded += 1

    def synthesize_stream(self, text, plan=None, *, voice=None) -> Iterator[np.ndarray]:
        self.calls.append(text)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise RuntimeError(f"{self.name} exploded")
        if self.empty:
            return
        total = int(len(text) * self.seconds_per_char * self.sample_rate)
        t = np.arange(total) / self.sample_rate
        audio = (self.amplitude * np.sin(2 * np.pi * self.freq * t)).astype(np.float32)
        for count, start in enumerate(range(0, total, 1920)):
            if self.fail_after_blocks is not None and count >= self.fail_after_blocks:
                raise RuntimeError(f"{self.name} died mid-stream")
            if self.delay_s:
                time.sleep(self.delay_s)
            yield audio[start:start + 1920]

    def close(self) -> None:
        pass


class RecordingSink:
    """Fake sound device: records blocks and runs markers in stream order.

    With ``auto_play=False`` nothing is "played" until :meth:`play` is called,
    which lets tests observe audio that is queued but not yet heard.
    """

    def __init__(self, sample_rate=24000, block_size=256, auto_play=True):
        self.sample_rate = sample_rate
        self.block_size = block_size
        self.auto_play = auto_play
        self._lock = threading.Lock()
        self._queued: list = []
        self.played: List[np.ndarray] = []
        self.utterances_ended = 0
        self.flushes = 0

    def write(self, block: np.ndarray) -> None:
        assert block.dtype == np.float32 and block.shape == (self.block_size,)
        with self._lock:
            self._queued.append(block)
        if self.auto_play:
            self.play()

    def mark(self, callback: Callable[[], None]) -> None:
        with self._lock:
            self._queued.append(callback)
        if self.auto_play:
            self.play()

    def end_of_utterance(self) -> None:
        self.utterances_ended += 1

    def flush(self) -> None:
        with self._lock:
            self._queued.clear()
            self.flushes += 1

    def play(self, limit: Optional[int] = None) -> None:
        while limit is None or limit > 0:
            with self._lock:
                if not self._queued:
                    return
                item = self._queued.pop(0)
            if callable(item):
                item()
            else:
                self.played.append(item)
                if limit is not None:
                    limit -= 1

    @property
    def queued_blocks(self) -> int:
        with self._lock:
            return sum(1 for item in self._queued if not callable(item))

    def audio(self) -> np.ndarray:
        return np.concatenate(self.played) if self.played else np.zeros(0, dtype=np.float32)
