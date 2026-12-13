"""JarvisTTS / JarvisSTT composition, with the sound device and models replaced by fakes."""

import sys
import threading
import time
import types

import numpy as np
import pytest

from jarvis_core.tracing import Observability
from tests.speech.speech_fakes import ToneProvider


class FakeSoundDevice(types.ModuleType):
    """Minimal stand-in for the ``sounddevice`` module."""

    class CallbackStop(Exception):
        pass

    def __init__(self):
        super().__init__("sounddevice")
        self.written = []
        self.output_config = None
        self.microphone = np.zeros(0, dtype=np.float32)
        fake = self

        class OutputStream:
            def __init__(self, **config):
                fake.output_config = config

            def __enter__(self):
                return self

            def __exit__(self, *exc):
                return False

            def write(self, block):
                fake.written.append(np.array(block, copy=True))

        class InputStream:
            """Feeds ``fake.microphone`` to the callback faster than real time."""

            def __init__(self, *, samplerate, blocksize, callback, **_):
                self._blocksize, self._callback = blocksize, callback
                self._thread = threading.Thread(target=self._pump, daemon=True)
                self._closed = threading.Event()

            def _pump(self):
                audio = fake.microphone
                for start in range(0, audio.size - self._blocksize + 1, self._blocksize):
                    if self._closed.is_set():
                        return
                    try:
                        self._callback(audio[start:start + self._blocksize].reshape(-1, 1), self._blocksize, None, None)
                    except fake.CallbackStop:
                        return
                    time.sleep(0.001)

            def __enter__(self):
                self._thread.start()
                return self

            def __exit__(self, *exc):
                self._closed.set()
                self._thread.join()
                return False

        self.OutputStream = OutputStream
        self.InputStream = InputStream

    @staticmethod
    def sleep(ms):
        time.sleep(ms / 1000.0 / 50.0)

    def played(self):
        return np.concatenate(self.written) if self.written else np.zeros(0, dtype=np.float32)


@pytest.fixture
def sd(monkeypatch):
    fake = FakeSoundDevice()
    monkeypatch.setitem(sys.modules, "sounddevice", fake)
    return fake


def wait_for(condition, timeout=5.0):
    deadline = time.time() + timeout
    while not condition() and time.time() < deadline:
        time.sleep(0.005)
    return condition()


def test_modules_import_without_audio_or_model_libraries():
    for missing in ("torch", "pocket_tts", "nemo", "keyboard", "websockets"):
        assert missing not in sys.modules
    import jarvis_stt.jarvis_stt as stt
    import jarvis_tts.jarvis_tts as tts
    assert tts.JarvisTTS and stt.JarvisSTT and stt.JarvisSTTConfig().buffer_duration == 3.0


def test_jarvis_tts_speaks_through_the_pipeline(sd):
    from jarvis_tts.jarvis_tts import JarvisTTS

    before = threading.active_count()
    provider = ToneProvider(sample_rate=22050, seconds_per_char=0.02)
    obs = Observability()
    tts = JarvisTTS(speaker_sample="unused.wav", provider=provider, obs=obs, block_size=256)
    try:
        assert tts.SAMPLE_RATE == 22050 and tts.sink.sample_rate == 22050 and tts.BLOCK_SIZE == 256
        assert provider.loaded >= 1 and tts.pipeline.sink is tts.sink
        tts.speak("Sir, the Tesseract is showing signs of activity.")
        # speak() returns once the audio is queued, as it always has.
        assert tts.pipeline.stats()["outstanding"] == 0
        assert provider.calls == ["Sir, the Tesseract is showing signs of activity."]
        assert tts.pipeline.wait_idle(5)
        assert wait_for(lambda: not tts.is_playing)
        played = sd.played()
        assert sd.output_config["samplerate"] == 22050 and sd.output_config["blocksize"] == 256
        assert played.size % 256 == 0 and played.size > 0.8 * 22050 and played.dtype == np.float32
        assert tts.latest_block is None and tts.audio_queue.empty()

        # Streaming path used by the conversation loop.
        tts.pipeline.begin_utterance("status?")
        shown = []
        for token in "All systems nominal, sir. Shall I run diagnostics? ".split(" "):
            shown += tts.pipeline.feed_text(token + " ")
        shown += tts.pipeline.end_utterance()
        assert [c.display_text for c in shown] == ["All systems nominal, sir.", "Shall I run diagnostics?"]
        assert tts.pipeline.wait_idle(5)
    finally:
        tts.stop()
        tts.stop()  # idempotent
    assert wait_for(lambda: threading.active_count() == before)
    assert obs.bus.subscriber_count == 0
    tts.speak("ignored after stop")
    assert len(provider.calls) == 3


def test_jarvis_tts_normalize_flag_and_interrupt(sd):
    from jarvis_tts.jarvis_tts import JarvisTTS

    tts = JarvisTTS(provider=ToneProvider(seconds_per_char=0.05, delay_s=0.002), normalize=False)
    try:
        stages = {s["name"]: s["enabled"] for s in tts.pipeline.orchestrator.describe()}
        assert stages["loudness"] is False and stages["gain"] is True
        tts.pipeline.say("A long first sentence that takes a while to play. And a second one that never plays.")
        assert wait_for(lambda: len(sd.written) > 5)
        tts.pipeline.interrupt()
        assert tts.pipeline.wait_idle(2)
        assert wait_for(lambda: tts.audio_queue.empty() and not tts.is_playing)
        settled = len(sd.written)
        time.sleep(0.1)
        assert len(sd.written) == settled
        # The last thing played is a block faded to silence, not an abrupt cut.
        assert abs(float(sd.written[-1][-1])) < 1e-3
    finally:
        tts.stop()


def test_playback_sink_flush_fades_the_next_block(sd):
    from jarvis_tts.jarvis_tts import PlaybackSink

    stop = threading.Event()
    sink = PlaybackSink(24000, 256, stop_event=stop)
    try:
        gate, fired = threading.Event(), []
        sink.mark(gate.wait)  # hold the player so the queue stays full
        for _ in range(5):
            sink.write(np.full(256, 0.5, dtype=np.float32))
        sink.mark(lambda: fired.append("stale marker"))
        sink.flush()
        gate.set()
        assert wait_for(lambda: len(sd.written) == 1 and sink.audio_queue.empty())
        tail = sd.written[0]
        assert tail[0] == pytest.approx(0.5, abs=0.01) and abs(tail[-1]) < 0.01 and np.all(np.diff(tail) <= 0)
        assert fired == []
    finally:
        sink.stop()
        sink.stop()


class FakeRecognizer:
    name = "fake"
    sample_rate = 16000
    device = "cpu"

    def __init__(self):
        self.calls = []
        self.model = object()

    def available(self):
        return True

    def load(self):
        pass

    def transcribe(self, audio):
        self.calls.append(audio.size)
        words = "open the pod bay doors please".split()
        loud = int(np.count_nonzero(np.abs(audio) > 0.01))
        return " ".join(words[: loud // 4000])

    def close(self):
        pass


def speech_then_silence(speech_s, silence_s=1.0, lead_s=0.2, sr=16000):
    lead = np.zeros(int(lead_s * sr), dtype=np.float32)
    speech = np.full(int(speech_s * sr), 0.3, dtype=np.float32)
    return np.concatenate([lead, speech, np.zeros(int(silence_s * sr), dtype=np.float32)])


def test_jarvis_stt_records_past_three_seconds_until_silence(sd):
    from jarvis_stt.jarvis_stt import JarvisSTT

    recognizer = FakeRecognizer()
    stt = JarvisSTT(provider=recognizer)
    assert stt.asr_model is recognizer.model and stt.device == "cpu"
    sd.microphone = speech_then_silence(5.0)
    audio = stt.record_until_silence()
    # Lead-in + 5 s of speech + 0.6 s of trailing silence; the old cap stopped at 3 s.
    assert audio.size == pytest.approx((0.2 + 5.0 + 0.6) * 16000, abs=1600)
    sd.microphone = speech_then_silence(5.0)
    assert stt.transcribe_user_audio(push_to_talk=False) == "open the pod bay doors please"
    assert len(recognizer.calls) == 1


def test_jarvis_stt_returns_nothing_when_nobody_speaks(sd):
    from jarvis_stt.jarvis_stt import JarvisSTT

    recognizer = FakeRecognizer()
    stt = JarvisSTT(provider=recognizer, buffer_duration=1.0)
    sd.microphone = np.zeros(16000 * 4, dtype=np.float32)
    assert stt.transcribe_user_audio(push_to_talk=False) == "" and recognizer.calls == []
    stt = JarvisSTT(provider=recognizer, max_utterance_duration=2.0)
    sd.microphone = speech_then_silence(10.0)
    assert stt.record_until_silence().size == pytest.approx(2.0 * 16000, abs=1600)


def test_jarvis_stt_streams_partials_then_returns_the_final_text(sd):
    from jarvis_stt.jarvis_stt import JarvisSTT

    recognizer = FakeRecognizer()
    stt = JarvisSTT(provider=recognizer)
    sd.microphone = speech_then_silence(1.5)
    partials = []
    before = threading.active_count()

    # Slow the fake microphone to real time so the background passes have audio to work on.
    sd.sleep = lambda ms: time.sleep(ms / 1000.0)
    original = sd.InputStream._pump

    def realtime_pump(self):
        audio = sd.microphone
        for start in range(0, audio.size - self._blocksize + 1, self._blocksize):
            if self._closed.is_set():
                return
            try:
                self._callback(audio[start:start + self._blocksize].reshape(-1, 1), self._blocksize, None, None)
            except sd.CallbackStop:
                return
            time.sleep(self._blocksize / 16000 / 4)

    sd.InputStream._pump = realtime_pump
    try:
        from jarvis_speech import recognition
        text = None

        class Fast(recognition.StreamingTranscriber):
            def __init__(self, fn, **kwargs):
                super().__init__(fn, **{**kwargs, "interval_s": 0.05, "min_audio_s": 0.3, "min_new_audio_s": 0.1})

        import jarvis_stt.jarvis_stt as module
        module.StreamingTranscriber, saved = Fast, module.StreamingTranscriber
        try:
            text = stt.transcribe_user_audio(push_to_talk=False, on_partial=partials.append)
        finally:
            module.StreamingTranscriber = saved
    finally:
        sd.InputStream._pump = original
    assert text == "open the pod bay doors please"
    assert partials and all(text.startswith(p) for p in partials)
    assert all(b.startswith(a) for a, b in zip(partials, partials[1:]))
    assert threading.active_count() == before


def test_stt_stop_aborts_recording(sd):
    from jarvis_stt.jarvis_stt import JarvisSTT

    event = threading.Event()
    stt = JarvisSTT(provider=FakeRecognizer(), shutdown_event=event)
    stt.stop()
    assert event.is_set() and stt.transcribe_user_audio(push_to_talk=False) == ""
