import threading
import time

import numpy as np

from jarvis_speech.recognition import HypothesisStabilizer, SilenceEndpointer, StreamingTranscriber


def endpointer(**overrides):
    options = dict(chunk_s=0.05, silence_threshold=0.01, min_silence_s=0.6, max_initial_silence_s=3.0,
                   max_utterance_s=30.0)
    options.update(overrides)
    return SilenceEndpointer(**options)


def feed(ep, peaks):
    for count, peak in enumerate(peaks, 1):
        if ep.feed(peak):
            return count
    return None


def test_endpointer_stops_after_trailing_silence_only_once_speech_started():
    ep = endpointer()
    # 1 s of initial silence must not end the recording (previously 0.6 s did).
    assert feed(ep, [0.0] * 20) is None and not ep.speech_started
    assert feed(ep, [0.3] * 40) is None
    assert feed(ep, [0.0] * 11) is None
    assert ep.feed(0.0) and ep.reason == "silence"


def test_endpointer_does_not_cut_long_utterances():
    ep = endpointer()
    # 10 s of continuous speech with short pauses: the old 3 s cap would have cut this at 60 chunks.
    pattern = ([0.2] * 30 + [0.0] * 6) * 6
    assert feed(ep, pattern) is None and ep.elapsed_s > 10
    assert feed(ep, [0.0] * 12) is not None and ep.reason == "silence"


def test_endpointer_caps():
    ep = endpointer(max_initial_silence_s=1.0)
    assert feed(ep, [0.0] * 100) == 20 and ep.reason == "no_speech"
    ep = endpointer(max_utterance_s=2.0)
    assert feed(ep, [0.5] * 100) == 40 and ep.reason == "max_duration"


def test_stabilizer_commits_only_agreed_prefix_and_never_retracts():
    stab = HypothesisStabilizer()
    assert stab.update("turn of") == ""
    assert stab.update("turn off the") == "turn"
    assert stab.update("turn off the lights") == "turn off the"
    assert stab.update("turn off the light in") == "turn off the"
    assert stab.update("turn off the light in the") == "turn off the light in"
    # A later hypothesis that contradicts committed words cannot shrink or rewrite them.
    assert stab.update("burn all the light in the lab") == "turn off the light in"
    assert stab.update("Turn off, the light in the lab") == "turn off the light in"
    assert stab.update("Turn off, the light in the lab") == "Turn off, the light in the lab"
    stab.reset()
    assert stab.stable_text == ""


def test_stabilizer_agreement_of_three():
    stab = HypothesisStabilizer(agreement=3)
    assert stab.update("open the") == "" and stab.update("open the pod") == ""
    assert stab.update("open the pod bay") == "open the"


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_streaming_transcriber_schedules_and_reports_partials():
    clock, partials, seen = Clock(), [], []
    words = "open the pod bay doors please hal".split()

    def transcribe(audio):
        seen.append(audio.size)
        return " ".join(words[: audio.size // 8000])  # one word per half second of audio

    st = StreamingTranscriber(transcribe, sample_rate=16000, on_partial=partials.append, interval_s=0.7,
                              min_audio_s=0.8, min_new_audio_s=0.4, clock=clock)
    audio = np.zeros(16000 * 4, dtype=np.float32)
    assert st.poll(audio[:8000]) is None and seen == []  # not enough audio yet
    assert st.poll(audio[:16000]) is None and seen == [16000]  # first hypothesis: nothing agreed yet
    clock.now = 0.3
    assert st.poll(audio[:32000]) is None and len(seen) == 1  # too soon after the last pass
    clock.now = 0.8
    assert st.poll(audio[:32000]) == "open the"
    clock.now = 1.6
    assert st.poll(audio[:34000]) is None and len(seen) == 2  # too little new audio
    assert st.poll(audio[:48000]) == "open the pod bay"
    clock.now = 2.4
    assert st.poll(audio) == "open the pod bay doors please"
    assert partials == ["open the", "open the pod bay", "open the pod bay doors please"]
    assert st.passes == 4 and st.stable_text == partials[-1] and st.last_hypothesis.endswith("hal")


def test_streaming_transcriber_background_thread_runs_one_pass_at_a_time():
    buffer, lock, active, overlaps, partials = [], threading.Lock(), [0], [0], []

    def transcribe(audio):
        active[0] += 1
        overlaps[0] = max(overlaps[0], active[0])
        time.sleep(0.01)
        active[0] -= 1
        return "word " * (audio.size // 1600)

    def source():
        with lock:
            return np.concatenate(buffer) if buffer else np.zeros(0, dtype=np.float32)

    st = StreamingTranscriber(transcribe, sample_rate=16000, on_partial=partials.append, interval_s=0.02,
                              min_audio_s=0.1, min_new_audio_s=0.05)
    before = threading.active_count()
    st.start(source, poll_s=0.005)
    st.start(source)  # second start is a no-op
    assert threading.active_count() == before + 1
    for _ in range(30):
        with lock:
            buffer.append(np.zeros(1600, dtype=np.float32))
        time.sleep(0.01)
    st.stop()
    assert threading.active_count() == before
    assert st.passes >= 3 and overlaps[0] == 1 and partials
    assert all(b.startswith(a) for a, b in zip(partials, partials[1:]))  # partials only ever grow


def test_streaming_transcriber_survives_a_failing_model():
    def broken(audio):
        raise RuntimeError("model crashed")

    st = StreamingTranscriber(broken, sample_rate=16000, interval_s=0.0, min_audio_s=0.0, min_new_audio_s=0.0)
    st.start(lambda: np.zeros(16000, dtype=np.float32), poll_s=0.005)
    time.sleep(0.05)
    st.stop()
    assert st.stable_text == ""
