import numpy as np
import pytest

from jarvis_speech import dsp

SR = 24000


def sine(freq=220.0, seconds=2.0, amplitude=0.3, sr=SR):
    t = np.arange(int(sr * seconds)) / sr
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def dominant_frequency(audio, sr=SR):
    core = audio[2000:-2000]
    spectrum = np.abs(np.fft.rfft(core * np.hanning(core.size)))
    return float(np.argmax(spectrum) * sr / core.size)


def max_step(audio):
    return float(np.max(np.abs(np.diff(audio)))) if audio.size > 1 else 0.0


@pytest.mark.parametrize("rate", [0.8, 0.9, 1.15, 1.3])
def test_time_stretch_changes_duration_not_pitch(rate):
    source = sine()
    out = dsp.time_stretch(source, rate, SR)
    assert out.dtype == np.float32
    assert out.size == pytest.approx(source.size / rate, abs=2)
    assert dominant_frequency(out) == pytest.approx(220.0, abs=2.0)
    assert dsp.rms(out) == pytest.approx(dsp.rms(source), rel=0.03)
    # No clicks: the waveform is as smooth as the source sine.
    assert max_step(out) <= max_step(source) * 1.3


def test_time_stretch_identity_and_streaming_equivalence():
    source = sine(seconds=1.0)
    assert np.array_equal(dsp.time_stretch(source, 1.0, SR), source)
    stretcher = dsp.TimeStretcher(1.2, SR)
    pieces = [stretcher.process(source[i:i + 317]) for i in range(0, source.size, 317)] + [stretcher.flush()]
    assert np.allclose(np.concatenate(pieces), dsp.time_stretch(source, 1.2, SR))
    # A flushed stretcher is reusable for the next chunk.
    again = np.concatenate([stretcher.process(source), stretcher.flush()])
    assert again.size == pytest.approx(source.size / 1.2, abs=2)


def test_time_stretch_handles_very_short_input():
    short = sine(seconds=0.004)
    out = dsp.time_stretch(short, 1.25, SR)
    assert out.size == round(short.size / 1.25)
    assert dsp.time_stretch(np.zeros(0, dtype=np.float32), 1.25, SR).size == 0


@pytest.mark.parametrize("semitones", [-3.0, -1.0, 2.0, 3.0])
def test_pitch_shift_changes_pitch_not_duration(semitones):
    source = sine()
    out = dsp.pitch_shift(source, semitones, SR)
    assert out.size == pytest.approx(source.size, rel=0.002)
    assert dominant_frequency(out) == pytest.approx(220.0 * 2 ** (semitones / 12), rel=0.01)


def test_combined_rate_and_pitch():
    source = sine()
    shifter = dsp.ProsodyShifter(SR, rate=1.2, pitch_semitones=2.0)
    assert shifter.active
    out = np.concatenate([shifter.process(source), shifter.flush()])
    assert out.size == pytest.approx(source.size / 1.2, rel=0.002)
    assert dominant_frequency(out) == pytest.approx(220.0 * 2 ** (2 / 12), rel=0.01)
    idle = dsp.ProsodyShifter(SR)
    assert not idle.active and idle.process(source) is source and idle.flush().size == 0


def test_resampler_rate_conversion_streams_seamlessly():
    source = sine(sr=22050, seconds=1.0)
    resampler = dsp.Resampler(22050 / SR)
    out = np.concatenate([resampler.process(source[i:i + 500]) for i in range(0, source.size, 500)])
    assert out.size == pytest.approx(SR, abs=3)
    assert dominant_frequency(out) == pytest.approx(220.0, abs=2.0)
    assert max_step(out) < 0.03


def test_gain_and_soft_limiter_never_clip():
    source = sine(amplitude=0.5)
    assert dsp.rms(dsp.apply_gain_db(source, -6.0)) == pytest.approx(dsp.rms(source) * 10 ** (-6 / 20), rel=1e-3)
    assert dsp.apply_gain_db(source, 0.0) is source
    loud = dsp.apply_gain_db(source, 12.0)
    assert float(np.max(np.abs(loud))) < 1.0
    assert float(np.max(np.abs(loud))) > 0.85
    quiet = sine(amplitude=0.2)
    assert np.array_equal(dsp.soft_limit(quiet), quiet)  # untouched below the knee
    assert float(np.max(np.abs(dsp.soft_limit(np.array([5.0, -7.0], dtype=np.float32))))) < 1.0


def test_silence_fades_and_crossfade():
    assert dsp.silence(250, SR).size == 6000 and not dsp.silence(250, SR).any()
    assert dsp.silence(0, SR).size == 0
    dc = np.full(2400, 0.5, dtype=np.float32)
    faded = dsp.fade_out(dsp.fade_in(dc, 10, SR), 10, SR)
    assert abs(faded[0]) < 0.01 and abs(faded[-1]) < 0.01 and faded[1200] == pytest.approx(0.5)
    assert max_step(faded) < 0.01 and np.all(np.diff(faded[:240]) >= 0)
    joined = dsp.crossfade(dc, -dc, 480)
    assert joined.size == 2 * dc.size - 480 and max_step(joined) < 0.01


def test_edge_fader_removes_clicks_at_chunk_joins():
    def chunk(freq):
        fader = dsp.EdgeFader(SR, 5.0)
        tone = sine(freq, seconds=0.2, amplitude=0.6)[37:]  # start mid-cycle: a guaranteed click if unfaded
        pieces = [fader.process(tone[i:i + 256]) for i in range(0, tone.size, 256)] + [fader.flush()]
        return tone, np.concatenate(pieces)

    (raw_a, a), (raw_b, b) = chunk(300.0), chunk(170.0)
    assert a.size == raw_a.size
    raw_join = np.concatenate([raw_a, raw_b])
    joined = np.concatenate([a, b])
    assert abs(float(raw_join[raw_a.size] - raw_join[raw_a.size - 1])) > 0.2  # the click we are preventing
    assert max_step(joined) < 0.06
    assert abs(float(a[0])) < 0.01 and abs(float(a[-1])) < 0.01
    assert np.array_equal(a[1000:2000], raw_a[1000:2000])  # interior untouched


def test_loudness_normalizer_levels_quiet_and_loud_sentences():
    target = dsp.db_to_gain(-20.0)
    normalizer = dsp.LoudnessNormalizer(SR, target_dbfs=-20.0)

    def run(audio):
        return np.concatenate([normalizer.process(audio[i:i + 256]) for i in range(0, audio.size, 256)])

    quiet = run(sine(amplitude=0.05, seconds=3.0))
    loud = run(sine(amplitude=0.6, seconds=3.0))
    assert dsp.rms(quiet[SR:]) == pytest.approx(target, rel=0.12)
    assert dsp.rms(loud[2 * SR:]) == pytest.approx(target, rel=0.15)
    # The old peak scaling left these 21 dB apart; now they land within ~2 dB.
    assert abs(20 * np.log10(dsp.rms(quiet[SR:]) / dsp.rms(loud[2 * SR:]))) < 2.0
    assert max_step(loud) < 0.2 and float(np.max(np.abs(loud))) < 1.0


def test_loudness_normalizer_ignores_silence_and_caps_gain():
    normalizer = dsp.LoudnessNormalizer(SR, target_dbfs=-20.0, max_gain_db=12.0)
    silent = np.zeros(2400, dtype=np.float32)
    assert np.array_equal(normalizer.process(silent), silent) and normalizer.gain_db == 0.0
    whisper = sine(amplitude=0.001, seconds=1.0)
    for i in range(0, whisper.size, 256):
        normalizer.process(whisper[i:i + 256])
    assert normalizer.gain_db <= 12.0 + 1e-6
    before = normalizer.gain_db
    for _ in range(50):
        normalizer.process(np.zeros(256, dtype=np.float32))
    assert normalizer.gain_db == pytest.approx(before)  # pauses do not pump the gain up
    normalizer.reset()
    assert normalizer.gain_db == 0.0


def test_emphasis_envelope_lifts_only_the_marked_span():
    audio = np.full(SR, 0.2, dtype=np.float32)
    envelope = dsp.EmphasisEnvelope([(0.4, 0.6, 1.0)], SR, SR, max_boost_db=2.5)
    out = np.concatenate([envelope.process(audio[i:i + 256]) for i in range(0, SR, 256)])
    assert out[int(0.5 * SR)] == pytest.approx(0.2 * dsp.db_to_gain(2.5), rel=1e-3)
    assert out[int(0.1 * SR)] == pytest.approx(0.2) and out[int(0.9 * SR)] == pytest.approx(0.2)
    assert max_step(out) < 1e-3
    passthrough = dsp.EmphasisEnvelope([], SR, SR)
    assert passthrough.process(audio) is audio


def test_block_framer_preserves_every_sample():
    rng = np.random.default_rng(0)
    audio = rng.uniform(-1, 1, 5000).astype(np.float32)
    framer = dsp.BlockFramer(256)
    blocks, position = [], 0
    for size in (1, 100, 255, 256, 257, 1000, 3131):
        blocks += framer.push(audio[position:position + size])
        position += size
    assert position == audio.size and all(b.shape == (256,) and b.dtype == np.float32 for b in blocks)
    blocks += framer.flush()
    joined = np.concatenate(blocks)
    assert np.array_equal(joined[:5000], audio) and not joined[5000:].any() and joined.size % 256 == 0
    assert framer.flush() == []
    framer.push(audio[:100])
    framer.clear()
    assert framer.flush() == []


def test_filters_and_registry():
    highpass = dsp.HighPassFilter(SR, cutoff_hz=70.0)
    offset = sine(1000.0) + 0.2
    out = np.concatenate([highpass.process(offset[i:i + 256]) for i in range(0, offset.size, 256)])
    assert abs(float(out[SR:].mean())) < 1e-3
    assert dsp.rms(out[SR:]) == pytest.approx(dsp.rms(sine(1000.0)), rel=0.05)

    presence = dsp.PresenceFilter(SR, gain_db=3.0)
    high = dsp.rms(presence.process(sine(6000.0, amplitude=0.1))[2000:]) / dsp.rms(sine(6000.0, amplitude=0.1))
    presence.reset()
    low = dsp.rms(presence.process(sine(150.0, amplitude=0.1))[2000:]) / dsp.rms(sine(150.0, amplitude=0.1))
    assert high > 1.2 and low < 1.05

    registry = dsp.FilterRegistry()
    assert registry.names() == ["highpass", "presence"]
    chain = registry.build_chain([{"name": "highpass", "cutoff_hz": 90.0}, {"name": "presence"}], SR)
    assert [f.name for f in chain] == ["highpass", "presence"]
    with pytest.raises(KeyError):
        registry.build_chain([{"name": "reverb"}], SR)

    class Invert:
        name = "invert"

        def __init__(self, sample_rate):
            pass

        def process(self, block):
            return -block

        def reset(self):
            pass

    registry.register("invert", Invert)
    assert np.array_equal(registry.build_chain([{"name": "invert"}], SR)[0].process(offset), -offset)
