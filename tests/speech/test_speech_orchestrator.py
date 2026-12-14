import threading
import time

import numpy as np
import pytest

from jarvis_core.config import SpeechConfig
from jarvis_core.errors import JarvisError, NotFound
from jarvis_core.tracing import Observability
from jarvis_speech import dsp
from jarvis_speech.orchestrator import AudioStage, SpeechProcessingManager, TextStage
from jarvis_speech.profiles import VoiceProfileManager
from jarvis_speech.providers import ProviderRegistry
from tests.speech.speech_fakes import RecordingSink, ToneProvider

REPLY = ("Certainly, sir. The reactor is failing because the core is unstable! "
         "I recommend that we evacuate immediately. Shall I sound the alarm?")


class Rig:
    def __init__(self, *providers, config=None, sink=None, profiles=None):
        self.obs = Observability()
        self.registry = ProviderRegistry(failure_threshold=3)
        for provider in providers or (ToneProvider(),):
            self.registry.register(provider)
        self.sink = sink or RecordingSink()
        self.profiles = profiles or VoiceProfileManager()
        self.manager = SpeechProcessingManager(config or SpeechConfig(), self.obs, providers=self.registry,
                                               profiles=self.profiles, sink=self.sink)

    def events(self, prefix="speech"):
        return self.obs.bus.history(types=[prefix])

    def types(self, prefix="speech"):
        return [e.type for e in self.events(prefix)]

    def speak(self, text=REPLY, step=4, **begin):
        self.manager.begin_utterance(**begin)
        chunks = []
        for i in range(0, len(text), step):
            chunks += self.manager.feed_text(text[i:i + step])
        return chunks + self.manager.end_utterance()


@pytest.fixture
def rig():
    rigs = []

    def build(*args, **kwargs):
        rigs.append(Rig(*args, **kwargs))
        return rigs[-1]

    yield build
    for r in rigs:
        r.manager.stop()


def test_end_to_end_streaming_reply(rig):
    r = rig()
    chunks = r.speak(user_text="what is happening?!")
    assert [c.display_text for c in chunks] == [
        "Certainly, sir.", "The reactor is failing because the core is unstable!",
        "I recommend that we evacuate immediately.", "Shall I sound the alarm?",
    ]
    assert r.manager.wait_idle(10)
    audio = r.sink.audio()
    assert audio.size % 256 == 0 and audio.size > 0.8 * 24000 and float(np.max(np.abs(audio))) < 1.0
    assert r.sink.utterances_ended == 1

    # Chunks are synthesised and played strictly in order.
    for kind in ("speech.synth.start", "speech.chunk.playback_start", "speech.chunk.playback_end"):
        assert [e.data["index"] for e in r.events(kind)] == [0, 1, 2, 3]
    types = r.types()
    assert types.index("speech.utterance.start") < types.index("speech.chunk") < types.index("speech.emotion")
    assert types[-1] == "speech.utterance.end" and types.count("speech.synth.first_audio") == 4

    stats = r.manager.stats()
    assert stats["chunks_spoken"] == 4 and stats["outstanding"] == 0 and stats["awaiting_playback"] == 0
    assert stats["provider"] == "tone" and stats["errors"] == 0
    assert stats["time_to_first_audio_ms"] > 0 and stats["utterances"][-1]["first_text_to_audio_ms"] > 0
    assert stats["last_plan"]["contour"] == "rising" and stats["last_emotion"]["cues"]["question"]
    import json
    json.dumps(stats), json.dumps(r.manager.describe_pipeline())


def test_synthesis_spans_join_the_callers_trace(rig):
    r = rig()
    with r.obs.span("turn", "agent", agent_id="jarvis") as turn:
        r.speak("One sentence for the trace. And a second one to follow.")
    assert r.manager.wait_idle(10)
    spans = [s for s in r.obs.traces.get_trace(turn.span.trace_id) if s["kind"] == "speech"]
    assert len(spans) == 2 and all(s["parent_id"] == turn.span.span_id for s in spans)
    assert all(s["agent_id"] == "jarvis" and s["status"] == "ok" and s["attrs"]["provider"] == "tone" for s in spans)
    assert {e.trace_id for e in r.events("speech.chunk.playback_end")} == {turn.span.trace_id}


def test_prosody_reaches_the_audio(rig):
    def duration(text, user_text=None):
        r = rig(ToneProvider(seconds_per_char=0.03))
        r.manager.orchestrator.set_enabled("pauses", False)
        r.manager.say(text, user_text=user_text)
        assert r.manager.wait_idle(10)
        return r.sink.audio().size, r.manager.stats()["last_plan"]["rate"]

    text = "Evacuate the building immediately, it is critical!"
    urgent_samples, urgent_rate = duration(text, user_text="HURRY! emergency! now!")
    calm_samples, calm_rate = duration("x" * len(text))
    assert urgent_rate > 1.1 and calm_rate == pytest.approx(1.0, abs=0.02)
    # Same text length → the faster plan really produces proportionally less audio.
    assert urgent_samples / calm_samples == pytest.approx(calm_rate / urgent_rate, rel=0.05)


def test_loudness_is_evened_out_unless_pipeline_is_raw(rig):
    r = rig(ToneProvider(amplitude=0.06, seconds_per_char=0.04))
    r.manager.say("A fairly quiet sentence from a quiet engine today.")
    assert r.manager.wait_idle(10)
    assert dsp.rms(r.sink.audio()[12000:24000]) == pytest.approx(dsp.db_to_gain(-20.0), rel=0.25)

    raw = rig(ToneProvider(amplitude=0.06, seconds_per_char=0.04))
    raw.manager.orchestrator.apply_preset("raw")
    raw.manager.say("A fairly quiet sentence from a quiet engine today.")
    assert raw.manager.wait_idle(10)
    assert dsp.rms(raw.sink.audio()[12000:24000]) == pytest.approx(0.06 / np.sqrt(2), rel=0.05)
    assert raw.manager.stats()["last_plan"] is None and raw.manager.stats()["pipeline_preset"] == "raw"


def test_chunk_joins_have_no_clicks(rig):
    r = rig(ToneProvider(freq=310.0, amplitude=0.5))
    r.speak("First sentence goes here. Second sentence follows it. Third one ends the reply.")
    assert r.manager.wait_idle(10)
    audio = r.sink.audio()
    # A 310 Hz tone at this level never steps more than ~0.05 between samples; a click would.
    assert float(np.max(np.abs(np.diff(audio)))) < 0.08


def test_provider_sample_rate_is_converted_to_the_sink_rate(rig):
    r = rig(ToneProvider(sample_rate=16000, seconds_per_char=0.05))
    r.manager.orchestrator.apply_preset("raw")
    text = "Twenty characters ok"
    r.manager.say(text)
    assert r.manager.wait_idle(10)
    assert r.sink.audio().size == pytest.approx(len(text) * 0.05 * 24000, abs=256)


def test_interrupt_drops_queued_audio_and_leaves_no_stale_blocks(rig):
    sink = RecordingSink(auto_play=False)
    r = rig(ToneProvider(seconds_per_char=0.02, delay_s=0.01), sink=sink)
    chunks = r.speak()
    deadline = time.time() + 5
    while sink.queued_blocks < 20 and time.time() < deadline:
        time.sleep(0.005)
    sink.play(limit=10)  # the listener has heard a little of the first sentence
    unspoken = r.manager.interrupt()

    assert [c.index for c in unspoken] == [c.index for c in chunks]  # nothing finished playing
    assert r.manager.resume_point() == unspoken
    assert sink.flushes == 1 and sink.queued_blocks == 0
    assert r.manager.wait_idle(2)
    time.sleep(0.15)  # the worker was mid-synthesis: give it time to (wrongly) write more
    assert sink.queued_blocks == 0 and len(sink.played) == 10
    interrupt_event = r.events("speech.interrupt")[-1]
    assert interrupt_event.data["dropped_chunks"] == len(chunks)
    assert r.manager.stats()["interrupts"] == 1 and r.manager.stats()["chunks_spoken"] == 0
    assert "speech.chunk.playback_end" not in r.types()

    # Continuation: the cut-off text can be re-queued, and plays normally.
    sink.auto_play = True
    r.manager.say(" ".join(c.display_text for c in r.manager.resume_point()))
    assert r.manager.wait_idle(10)
    assert r.manager.stats()["chunks_spoken"] == len(chunks) and r.manager.resume_point() == []


def test_interrupt_mid_playback_reports_only_what_was_not_heard(rig):
    sink = RecordingSink(auto_play=False)
    r = rig(sink=sink)
    chunks = r.speak("First sentence goes here. Second sentence follows it. Third one ends the reply.")
    assert r.manager.wait_idle(5, playback=False)
    assert not r.manager.wait_idle(0.05)  # synthesised, but nothing has been played yet
    while "speech.chunk.playback_end" not in r.types():
        sink.play(limit=1)
    assert [c.index for c in r.manager.interrupt()] == [1, 2]
    assert len(chunks) == 3


def test_failing_chunk_does_not_stall_the_utterance(rig):
    r = rig(ToneProvider(fail_times=1))
    r.speak("First sentence goes here. Second sentence follows it.")
    assert r.manager.wait_idle(10)
    stats = r.manager.stats()
    assert stats["errors"] == 1 and stats["chunks_spoken"] == 1
    assert [e.data["index"] for e in r.events("speech.error")] == [0]
    assert [e.data["index"] for e in r.events("speech.chunk.playback_end")] == [1]
    assert r.types().count("speech.provider_fallback") == 1


def test_fallback_provider_is_used_and_reported(rig):
    r = rig(ToneProvider("primary", fail_times=10), ToneProvider("backup"))
    r.speak("First sentence goes here. Second sentence follows it. Third one ends the reply. And a fourth.")
    assert r.manager.wait_idle(10)
    assert r.manager.stats()["provider"] == "backup" and r.manager.stats()["chunks_spoken"] == 4
    fallbacks = r.events("speech.provider_fallback")
    assert len(fallbacks) == 3 and fallbacks[-1].data["circuit_opened"]  # then the breaker stops retrying it
    assert len(r.registry.get("primary").calls) == 3


def test_profile_selection_and_unknown_profile(rig):
    profiles = VoiceProfileManager()
    profiles.clone("jarvis", "backup_voice", providers=["second"])
    r = rig(ToneProvider("first"), ToneProvider("second"), profiles=profiles)
    r.manager.say("Use the default voice for this one.")
    r.manager.say("Use the other voice for this one.", profile="backup_voice")
    assert r.manager.wait_idle(10)
    assert len(r.registry.get("first").calls) == 1 and len(r.registry.get("second").calls) == 1
    with pytest.raises(NotFound):
        r.manager.begin_utterance(profile="nope")
    with pytest.raises(JarvisError):
        rig().manager.feed_text("no utterance started")


def test_markup_only_chunks_are_skipped_but_still_reported(rig):
    provider = ToneProvider()
    r = rig(provider)
    r.speak("Here is the code you asked for:\n```python\nprint('hello. world')\n```\nThat should do it, sir.")
    assert r.manager.wait_idle(10)
    assert provider.calls == ["Here is the code you asked for:", "That should do it, sir."]
    played = [e.data["index"] for e in r.events("speech.chunk.playback_end")]
    emitted = [e for e in r.events("speech.chunk") if e.type == "speech.chunk"]
    assert played == [0, 1, 2] and len(emitted) == 3


def test_pipeline_is_reconfigurable(rig):
    r = rig()
    orch = r.manager.orchestrator
    names = [s["name"] for s in orch.describe()]
    assert names == ["normalize", "emotion", "prosody", "synthesis", "rate_pitch", "loudness", "gain",
                     "emphasis", "enhance", "edge_fade", "pauses"]

    class Shout(TextStage):
        name = "shout"

        def run(self, job):
            job.text = job.text.upper()

    class Mute(AudioStage):
        name = "mute"

        def process(self, block):
            return block * 0

    orch.add_stage(Shout())
    orch.add_stage(Mute(), after="gain")
    names = [s["name"] for s in orch.describe()]
    assert names.index("shout") == names.index("synthesis") - 1 and names.index("mute") == names.index("gain") + 1
    r.manager.say("Quietly now, please.")
    assert r.manager.wait_idle(10)
    assert r.registry.get("tone").calls == ["QUIETLY NOW, PLEASE."] and not r.sink.audio().any()

    assert orch.remove_stage("mute").name == "mute"
    orch.replace_stage("shout", type("Whisper", (TextStage,), {"name": "whisper", "run": lambda self, job: None})())
    assert "whisper" in [s["name"] for s in orch.describe()]
    for bad in (lambda: orch.add_stage(Shout(), after="gain"), lambda: orch.add_stage(Mute(), before="emotion"),
                lambda: orch.remove_stage("synthesis"), lambda: orch.set_enabled("synthesis", False),
                lambda: orch.replace_stage("gain", Shout()), lambda: orch.add_stage(orch.get_stage("gain"))):
        with pytest.raises(JarvisError):
            bad()
    with pytest.raises(NotFound):
        orch.apply_preset("nope")
    orch.apply_preset("low_latency")
    enabled = {s["name"]: s["enabled"] for s in orch.describe()}
    assert not enabled["emotion"] and not enabled["rate_pitch"] and enabled["loudness"] and enabled["synthesis"]
    r.manager.say("Still speaks in low latency mode.")
    assert r.manager.wait_idle(10) and r.sink.audio().any()
    assert r.types().count("speech.emotion") == 1  # only the first say() ran the emotion stage


def test_config_switches_disable_stages(rig):
    r = rig(config=SpeechConfig(emotion_enabled=False, prosody_enabled=False, loudness_normalize=False))
    enabled = {s["name"]: s["enabled"] for s in r.manager.orchestrator.describe()}
    assert not enabled["emotion"] and not enabled["loudness"]
    r.manager.say("Danger! Evacuate immediately!", user_text="HURRY!")
    assert r.manager.wait_idle(10)
    assert r.manager.stats()["last_plan"]["rate"] == 1.0 and r.manager.stats()["last_emotion"] is None


def test_backpressure_bounds_the_queue_without_losing_chunks(rig):
    r = rig(ToneProvider(delay_s=0.002), config=SpeechConfig(queue_max_chunks=2))
    text = " ".join(f"Sentence number {i} is right here." for i in range(12))
    chunks = r.speak(text, step=50)
    assert len(chunks) == 12 and r.manager.stats()["queue_capacity"] == 2
    assert r.manager.wait_idle(20)
    assert [e.data["index"] for e in r.events("speech.chunk.playback_end")] == list(range(12))


def test_stop_joins_the_worker_and_is_idempotent():
    before = threading.active_count()
    r = Rig(ToneProvider(delay_s=0.01, seconds_per_char=0.05))
    assert threading.active_count() == before + 1
    r.speak()
    r.manager.stop()
    r.manager.stop()
    assert threading.active_count() == before
    assert r.manager.wait_idle(1, playback=False)
    r.manager.say("Ignored after stop, without hanging.")
    assert r.manager.wait_idle(1) and r.manager.stats()["awaiting_playback"] == 0
    assert r.obs.bus.subscriber_count == 0


def test_shutdown_event_stops_the_worker():
    event = threading.Event()
    obs, registry, sink = Observability(), ProviderRegistry(), RecordingSink()
    registry.register(ToneProvider())
    before = threading.active_count()
    manager = SpeechProcessingManager(SpeechConfig(), obs, providers=registry, profiles=VoiceProfileManager(),
                                      sink=sink, shutdown_event=event)
    event.set()
    deadline = time.time() + 2
    while threading.active_count() > before and time.time() < deadline:
        time.sleep(0.01)
    assert threading.active_count() == before
    manager.stop()
