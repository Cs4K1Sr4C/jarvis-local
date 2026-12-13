"""Streaming audio post-processing (numpy only).

Pocket TTS — like most small neural TTS models — exposes no prosody controls:
it takes text and a voice and returns audio. Everything the prosody planner
asks for is therefore applied here as *post-processing* of the synthesised
waveform:

* speaking rate → pitch-preserving time-scale modification (WSOLA);
* pitch → WSOLA followed by resampling (duration-preserving);
* loudness → gain with a soft limiter, plus cross-chunk loudness normalisation;
* pauses, fades and emphasis → silence, raised-cosine ramps, local gain.

This shapes pace, register and energy. It cannot re-voice a sentence: true
intonation contours (which syllable rises) remain the model's own.

All processors are stateful block processors (``process(block)`` /
``flush()``) so audio keeps streaming to the speaker while it is being
generated; none of them needs the whole utterance.
"""

import math
from typing import Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

FLOAT = np.float32
_EMPTY = np.zeros(0, dtype=FLOAT)


def as_mono(audio) -> np.ndarray:
    """Coerce any array-like to a contiguous mono float32 vector."""
    return np.ascontiguousarray(np.asarray(audio, dtype=FLOAT).reshape(-1))


def db_to_gain(db: float) -> float:
    return float(10.0 ** (db / 20.0))


def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) if audio.size else 0.0


def silence(duration_ms: float, sample_rate: int) -> np.ndarray:
    return np.zeros(max(0, int(round(sample_rate * duration_ms / 1000.0))), dtype=FLOAT)


def soft_limit(audio: np.ndarray, threshold: float = 0.85) -> np.ndarray:
    """Limit peaks smoothly: linear below ``threshold``, tanh-compressed above, never reaching 1.0.

    Hard clipping adds harsh harmonics; this keeps loud passages clean when
    gain or normalisation pushes them over full scale.
    """
    magnitude = np.abs(audio)
    if not magnitude.size or float(magnitude.max()) <= threshold:
        return audio
    headroom = 1.0 - threshold
    over = magnitude > threshold
    out = audio.astype(FLOAT, copy=True)
    out[over] = np.sign(audio[over]) * (threshold + headroom * np.tanh((magnitude[over] - threshold) / headroom))
    return np.minimum(np.maximum(out, -0.999), 0.999)


def apply_gain_db(audio: np.ndarray, db: float, *, limit: bool = True) -> np.ndarray:
    out = audio * FLOAT(db_to_gain(db)) if db else audio
    return soft_limit(out) if limit else out


def _ramp(n: int) -> np.ndarray:
    """Raised-cosine ramp from 0 to 1 over ``n`` samples."""
    return (0.5 - 0.5 * np.cos(np.pi * (np.arange(n, dtype=np.float64) + 0.5) / n)).astype(FLOAT)


def fade_in(audio: np.ndarray, duration_ms: float, sample_rate: int) -> np.ndarray:
    n = min(audio.size, int(sample_rate * duration_ms / 1000.0))
    if n <= 0:
        return audio
    out = audio.astype(FLOAT, copy=True)
    out[:n] *= _ramp(n)
    return out


def fade_out(audio: np.ndarray, duration_ms: float, sample_rate: int) -> np.ndarray:
    n = min(audio.size, int(sample_rate * duration_ms / 1000.0))
    if n <= 0:
        return audio
    out = audio.astype(FLOAT, copy=True)
    out[-n:] *= _ramp(n)[::-1]
    return out


def crossfade(a: np.ndarray, b: np.ndarray, overlap: int) -> np.ndarray:
    """Join ``a`` and ``b`` with an equal-gain raised-cosine crossfade of ``overlap`` samples."""
    overlap = min(overlap, a.size, b.size)
    if overlap <= 0:
        return np.concatenate([a, b])
    ramp = _ramp(overlap)
    mixed = a[-overlap:] * ramp[::-1] + b[:overlap] * ramp
    return np.concatenate([a[:-overlap], mixed.astype(FLOAT), b[overlap:]])


# ---------------------------------------------------------------------------
# Resampling, time-stretch, pitch
# ---------------------------------------------------------------------------


class Resampler:
    """Streaming linear-interpolation resampler.

    ``ratio`` is input samples consumed per output sample (>1 shortens and
    raises pitch). Linear interpolation is adequate for the small ratios used
    here (pitch shifts of a few semitones, 22.05↔24 kHz conversion); it is not
    a mastering-grade converter.
    """

    def __init__(self, ratio: float):
        self.ratio = float(ratio)
        self._pos = 0.0  # read position relative to the start of the pending buffer
        self._pending = _EMPTY

    def process(self, block: np.ndarray) -> np.ndarray:
        if abs(self.ratio - 1.0) < 1e-6:
            return block
        data = np.concatenate([self._pending, block]) if self._pending.size else block
        if data.size < 2:
            self._pending = data
            return _EMPTY
        count = int(math.floor((data.size - 1 - self._pos) / self.ratio)) + 1
        if count <= 0:
            self._pending = data
            return _EMPTY
        positions = self._pos + self.ratio * np.arange(count, dtype=np.float64)
        base = np.floor(positions).astype(np.int64)
        base = np.minimum(base, data.size - 2)
        frac = (positions - base).astype(FLOAT)
        out = data[base] * (1.0 - frac) + data[base + 1] * frac
        next_pos = self._pos + self.ratio * count
        keep_from = min(int(math.floor(next_pos)), data.size - 1)
        self._pending = data[keep_from:]
        self._pos = next_pos - keep_from
        return out.astype(FLOAT)

    def flush(self) -> np.ndarray:
        self._pending = _EMPTY
        self._pos = 0.0
        return _EMPTY


class TimeStretcher:
    """Streaming WSOLA time-scale modification: changes duration, keeps pitch.

    ``rate`` > 1 speaks faster (shorter output). Output frames are taken every
    ``rate × hop`` input samples, but each frame's exact position is nudged
    within a small tolerance to where it best continues the previous frame's
    waveform — that alignment is what avoids the phasiness of naive
    overlap-add and keeps the pitch where it was.
    """

    def __init__(self, rate: float, sample_rate: int, *, frame_ms: float = 30.0, tolerance_ms: float = 8.0):
        self.rate = float(rate)
        self._bypass = abs(self.rate - 1.0) < 0.01
        self._n = max(64, int(sample_rate * frame_ms / 1000.0) // 2 * 2)
        self._hs = self._n // 2
        self._tol = max(8, int(sample_rate * tolerance_ms / 1000.0))
        self._window = np.hanning(self._n + 1)[: self._n].astype(FLOAT)  # periodic: 50% overlap sums to 1
        self._buf = _EMPTY
        self._base = 0  # absolute input index of _buf[0]
        self._frame = 0
        self._prev = 0  # absolute start of the previously chosen frame
        self._tail = np.zeros(self._hs, dtype=FLOAT)
        self._total_in = 0
        self._total_out = 0

    def process(self, block: np.ndarray) -> np.ndarray:
        if self._bypass:
            return block
        self._total_in += block.size
        self._buf = np.concatenate([self._buf, block]) if self._buf.size else block.astype(FLOAT, copy=True)
        return self._run(final=False)

    def flush(self) -> np.ndarray:
        """Emit the remaining audio; total output length is ``round(input / rate)``."""
        if self._bypass:
            return _EMPTY
        out = self._run(final=True)
        expected = int(round(self._total_in / self.rate))
        missing = expected - self._total_out
        if missing > 0:
            tail = self._tail[:missing]
            out = np.concatenate([out, tail, np.zeros(missing - tail.size, dtype=FLOAT)])
        else:
            out = out[: max(0, out.size + missing)]
        self._buf, self._base, self._frame, self._prev, self._total_in = _EMPTY, 0, 0, 0, 0
        self._total_out = 0
        self._tail = np.zeros(self._hs, dtype=FLOAT)
        return out

    def _run(self, final: bool) -> np.ndarray:
        n, hs, tol = self._n, self._hs, self._tol
        outputs: List[np.ndarray] = []
        while True:
            ideal = int(round(self._frame * hs * self.rate))
            if final and ideal >= self._total_in:
                break
            natural = self._prev + hs
            lo = max(0, ideal - tol) if self._frame else 0
            hi = ideal + tol if self._frame else 0
            needed = max(hi, natural) + n
            available = self._base + self._buf.size
            if needed > available:
                if not final:
                    break
                self._buf = np.concatenate([self._buf, np.zeros(needed - available, dtype=FLOAT)])
            if self._frame == 0:
                start = 0
            else:
                template = self._buf[natural - self._base: natural - self._base + n]
                region = self._buf[lo - self._base: hi - self._base + n]
                start = lo + int(np.argmax(np.correlate(region, template, mode="valid")))
            frame = self._buf[start - self._base: start - self._base + n] * self._window
            if self._frame == 0:
                # No preceding frame to overlap with: undo the fade-in half of the window.
                frame = frame.copy()
                frame[:hs] = self._buf[:hs]
            outputs.append(self._tail + frame[:hs])
            self._tail = frame[hs:].copy()
            self._prev = start
            self._frame += 1
            # Drop input that neither the next search nor the next template can reach.
            next_lo = max(0, int(round(self._frame * hs * self.rate)) - tol)
            drop = min(next_lo, self._prev + hs) - self._base
            if drop > 0:
                self._buf = self._buf[drop:]
                self._base += drop
        if not outputs:
            return _EMPTY
        out = np.concatenate(outputs).astype(FLOAT, copy=False)
        self._total_out += out.size
        return out


class ProsodyShifter:
    """Rate and pitch change in one streaming unit.

    Pitch is shifted by resampling (factor ``f = 2^(semitones/12)``), which
    also shortens the audio by ``f``; the time-stretcher runs first at
    ``rate / f`` so the combined duration change is exactly ``1 / rate``.
    """

    def __init__(self, sample_rate: int, *, rate: float = 1.0, pitch_semitones: float = 0.0):
        factor = 2.0 ** (pitch_semitones / 12.0)
        self.rate = rate
        self.pitch_semitones = pitch_semitones
        self._stretch = TimeStretcher(rate / factor, sample_rate)
        self._resample = Resampler(factor)

    @property
    def active(self) -> bool:
        return abs(self.rate - 1.0) >= 0.01 or abs(self.pitch_semitones) >= 0.05

    def process(self, block: np.ndarray) -> np.ndarray:
        if not self.active:
            return block
        return self._resample.process(self._stretch.process(block))

    def flush(self) -> np.ndarray:
        if not self.active:
            return _EMPTY
        out = self._resample.process(self._stretch.flush())
        self._resample.flush()
        return out


def time_stretch(audio: np.ndarray, rate: float, sample_rate: int) -> np.ndarray:
    """One-shot pitch-preserving speed change (``rate`` > 1 is faster)."""
    stretcher = TimeStretcher(rate, sample_rate)
    return np.concatenate([stretcher.process(as_mono(audio)), stretcher.flush()])


def pitch_shift(audio: np.ndarray, semitones: float, sample_rate: int) -> np.ndarray:
    """One-shot duration-preserving pitch shift."""
    shifter = ProsodyShifter(sample_rate, pitch_semitones=semitones)
    return np.concatenate([shifter.process(as_mono(audio)), shifter.flush()])


# ---------------------------------------------------------------------------
# Loudness, emphasis, edges, framing
# ---------------------------------------------------------------------------


class LoudnessNormalizer:
    """Keeps speech at a steady loudness across blocks, chunks and sentences.

    A running estimate of the signal's mean-square level (updated only by
    blocks loud enough to be speech, so pauses do not inflate the gain) drives
    a gain toward ``target_dbfs``. The gain is slew-limited and ramped within
    each block, so corrections are inaudible as "pumping", and a soft limiter
    catches whatever the gain pushes past full scale.

    This replaces the previous per-sentence peak scaling, which could only
    attenuate and reset on every sentence, letting quiet sentences stay quiet.
    """

    def __init__(self, sample_rate: int, *, target_dbfs: float = -20.0, max_gain_db: float = 12.0,
                 gate_dbfs: float = -50.0, time_constant_s: float = 1.5, slew_db_per_s: float = 30.0):
        self._sr = sample_rate
        self._target = db_to_gain(target_dbfs)
        self._max = db_to_gain(max_gain_db)
        self._gate = db_to_gain(gate_dbfs)
        self._tau = time_constant_s
        self._slew = slew_db_per_s
        self._mean_square: Optional[float] = None
        self._gain = 1.0

    @property
    def gain_db(self) -> float:
        return 20.0 * math.log10(self._gain)

    def reset(self) -> None:
        self._mean_square = None
        self._gain = 1.0

    def process(self, block: np.ndarray) -> np.ndarray:
        if not block.size:
            return block
        level = rms(block)
        if level > self._gate:
            ms = level * level
            if self._mean_square is None:
                self._mean_square = ms
                # First speech seen: jump to the right gain instead of fading up into it.
                self._gain = self._desired()
            else:
                alpha = 1.0 - math.exp(-block.size / (self._sr * self._tau))
                self._mean_square += alpha * (ms - self._mean_square)
        if self._mean_square is None:
            return block
        desired = self._desired()
        max_step = db_to_gain(self._slew * block.size / self._sr)
        new_gain = min(max(desired, self._gain / max_step), self._gain * max_step)
        ramp = np.linspace(self._gain, new_gain, block.size, endpoint=False, dtype=FLOAT)
        self._gain = new_gain
        return soft_limit(block * ramp)

    def _desired(self) -> float:
        return min(self._max, max(1.0 / self._max, self._target / math.sqrt(self._mean_square)))


class EmphasisEnvelope:
    """Local loudness lift over emphasised words.

    ``spans`` are ``(start_fraction, end_fraction, strength)`` over the chunk.
    The chunk's audio length is not known while it is still streaming, so the
    caller supplies an *estimate*; a word's position is assumed proportional to
    its character offset. This is an approximation — good enough to lean on
    the right part of a sentence, not sample-accurate word alignment.
    """

    def __init__(self, spans: Sequence[Tuple[float, float, float]], estimated_samples: int, sample_rate: int,
                 *, max_boost_db: float = 2.5, edge_ms: float = 40.0):
        self._spans = [
            (int(a * estimated_samples), max(int(b * estimated_samples), int(a * estimated_samples) + 1),
             db_to_gain(max_boost_db * s) - 1.0)
            for a, b, s in spans if s > 0
        ]
        self._edge = max(1, int(sample_rate * edge_ms / 1000.0))
        self._pos = 0

    def process(self, block: np.ndarray) -> np.ndarray:
        if not self._spans or not block.size:
            self._pos += block.size
            return block
        t = np.arange(self._pos, self._pos + block.size, dtype=np.float64)
        self._pos += block.size
        envelope = np.ones(block.size, dtype=np.float64)
        for start, end, boost in self._spans:
            if end + self._edge < t[0] or start - self._edge > t[-1]:
                continue
            rise = np.clip((t - (start - self._edge)) / self._edge, 0.0, 1.0)
            fall = np.clip(((end + self._edge) - t) / self._edge, 0.0, 1.0)
            shape = np.minimum(rise, fall)
            envelope += boost * (0.5 - 0.5 * np.cos(np.pi * shape))
        return (block * envelope).astype(FLOAT)


class EdgeFader:
    """Fades a stream in at its start and out at its end so chunk joins never click.

    The fade-out needs the last few milliseconds, which are only known at
    ``flush()``; the fader therefore delays the signal by the fade length.
    """

    def __init__(self, sample_rate: int, fade_ms: float = 5.0):
        self._n = max(1, int(sample_rate * fade_ms / 1000.0))
        self._ramp = _ramp(self._n)
        self._seen = 0
        self._held = _EMPTY

    def process(self, block: np.ndarray) -> np.ndarray:
        if not block.size:
            return block
        block = block.astype(FLOAT, copy=True)
        if self._seen < self._n:
            k = min(self._n - self._seen, block.size)
            block[:k] *= self._ramp[self._seen: self._seen + k]
        self._seen += block.size
        data = np.concatenate([self._held, block]) if self._held.size else block
        if data.size <= self._n:
            self._held = data
            return _EMPTY
        self._held = data[-self._n:]
        return data[: -self._n]

    def flush(self) -> np.ndarray:
        tail = self._held.astype(FLOAT, copy=True)
        if tail.size:
            tail *= self._ramp[::-1][-tail.size:]
        self._held = _EMPTY
        self._seen = 0
        return tail


class BlockFramer:
    """Re-frames arbitrary-length audio into fixed-size blocks for the audio device."""

    def __init__(self, block_size: int):
        self.block_size = int(block_size)
        self._pending = _EMPTY

    def push(self, audio: np.ndarray) -> List[np.ndarray]:
        if not audio.size:
            return []
        data = np.concatenate([self._pending, audio]) if self._pending.size else audio
        full = (data.size // self.block_size) * self.block_size
        self._pending = data[full:].astype(FLOAT, copy=True)
        return [data[i: i + self.block_size].astype(FLOAT, copy=False) for i in range(0, full, self.block_size)]

    def flush(self) -> List[np.ndarray]:
        """Return the final partial block zero-padded to full size (if any)."""
        if not self._pending.size:
            return []
        block = np.zeros(self.block_size, dtype=FLOAT)
        block[: self._pending.size] = self._pending
        self._pending = _EMPTY
        return [block]

    def clear(self) -> None:
        self._pending = _EMPTY


# ---------------------------------------------------------------------------
# Enhancement filters
# ---------------------------------------------------------------------------


class AudioFilter(Protocol):
    """A streaming enhancement filter. Implementations keep state between blocks."""

    name: str

    def process(self, block: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None: ...


class _MovingAverage:
    """Streaming boxcar average over the last ``length`` samples (causal)."""

    def __init__(self, length: int):
        self.length = max(1, int(length))
        self.reset()

    def reset(self) -> None:
        self._history = np.zeros(self.length, dtype=np.float64)

    def process(self, block: np.ndarray) -> np.ndarray:
        data = np.concatenate([self._history, block.astype(np.float64)])
        sums = np.cumsum(data)
        averaged = (sums[self.length:] - sums[: -self.length]) / self.length
        self._history = data[-self.length:]
        return averaged


class HighPassFilter:
    """Removes DC offset and sub-speech rumble by subtracting a moving average."""

    name = "highpass"

    def __init__(self, sample_rate: int, cutoff_hz: float = 70.0):
        self._average = _MovingAverage(int(0.443 * sample_rate / max(1.0, cutoff_hz)))

    def process(self, block: np.ndarray) -> np.ndarray:
        if not block.size:
            return block
        return (block - self._average.process(block)).astype(FLOAT)

    def reset(self) -> None:
        self._average.reset()


class PresenceFilter:
    """Gentle high-shelf lift for clarity: adds back a scaled copy of the high band."""

    name = "presence"

    def __init__(self, sample_rate: int, gain_db: float = 2.0, corner_hz: float = 2500.0):
        self._average = _MovingAverage(int(0.443 * sample_rate / max(1.0, corner_hz)))
        self._amount = db_to_gain(gain_db) - 1.0

    def process(self, block: np.ndarray) -> np.ndarray:
        if not block.size:
            return block
        high = block - self._average.process(block)
        return soft_limit((block + self._amount * high).astype(FLOAT))

    def reset(self) -> None:
        self._average.reset()


class FilterRegistry:
    """Named filter factories; profiles reference filters by name with parameters."""

    def __init__(self):
        self._factories: Dict[str, Callable[..., AudioFilter]] = {}
        self.register("highpass", HighPassFilter)
        self.register("presence", PresenceFilter)

    def register(self, name: str, factory: Callable[..., AudioFilter]) -> None:
        """``factory(sample_rate, **params)`` must return an :class:`AudioFilter`."""
        self._factories[name] = factory

    def names(self) -> List[str]:
        return sorted(self._factories)

    def build_chain(self, specs: Sequence[Mapping], sample_rate: int) -> List[AudioFilter]:
        chain = []
        for spec in specs:
            params = {k: v for k, v in spec.items() if k != "name"}
            factory = self._factories.get(spec["name"])
            if factory is None:
                raise KeyError(f"unknown audio filter '{spec['name']}' (known: {self.names()})")
            chain.append(factory(sample_rate, **params))
        return chain
