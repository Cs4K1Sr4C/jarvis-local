import numpy as np
import pytest

from jarvis_speech.providers import (
    ParakeetProvider,
    PocketTTSProvider,
    ProviderRegistry,
    RecognitionRegistry,
    SpeechProviderError,
)
from tests.speech.speech_fakes import ToneProvider


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def collect(registry, text="hello there", **kwargs):
    stream = registry.synthesize(text, None, **kwargs)
    audio = [block for block in stream]
    return stream, (np.concatenate(audio) if audio else np.zeros(0, dtype=np.float32))


def make(*providers, **options):
    events = []
    registry = ProviderRegistry(on_event=lambda kind, data: events.append((kind, data)), **options)
    for provider in providers:
        registry.register(provider)
    return registry, events


def test_selection_follows_preference_then_registration_order():
    a, b, c = ToneProvider("a"), ToneProvider("b"), ToneProvider("c")
    registry, _ = make(a, b, c)
    assert [p.name for p in registry.candidates()] == ["a", "b", "c"]
    assert [p.name for p in registry.candidates(["c", "missing", "a"])] == ["c", "a", "b"]
    stream, audio = collect(registry, preference=["b"])
    assert stream.provider is b and stream.attempts == ["b"] and audio.size > 0 and b.loaded == 1
    registry.register(ToneProvider("d"), default=True)
    assert registry.names()[0] == "d"
    registry.unregister("d")
    assert "d" not in registry.names()


def test_unavailable_providers_are_skipped():
    offline, online = ToneProvider("offline", is_available=False), ToneProvider("online")
    registry, events = make(offline, online)
    stream, _ = collect(registry)
    assert stream.provider is online and offline.calls == [] and events == []


def test_fallback_on_error_and_on_empty_output():
    broken, silent, good = ToneProvider("broken", fail_times=1), ToneProvider("silent", empty=True), ToneProvider("good")
    registry, events = make(broken, silent, good)
    stream, audio = collect(registry, "speak this")
    assert stream.attempts == ["broken", "silent", "good"] and stream.provider is good and audio.size > 0
    assert good.calls == ["speak this"]
    assert [(kind, data["provider"], data["fallback"]) for kind, data in events] == [
        ("speech.provider_fallback", "broken", "silent"),
        ("speech.provider_fallback", "silent", "good"),
    ]
    assert "exploded" in events[0][1]["error"]


def test_all_providers_failing_raises():
    registry, events = make(ToneProvider("a", fail_times=5), ToneProvider("b", empty=True))
    with pytest.raises(SpeechProviderError, match="a, b"):
        collect(registry)
    assert len(events) == 2 and events[-1][1]["fallback"] is None
    with pytest.raises(SpeechProviderError, match="no speech synthesis provider"):
        collect(make()[0])


def test_mid_stream_failure_truncates_instead_of_repeating_audio():
    flaky, backup = ToneProvider("flaky", seconds_per_char=0.05, fail_after_blocks=2), ToneProvider("backup")
    registry, events = make(flaky, backup)
    stream, audio = collect(registry, "a sentence long enough for several blocks")
    assert stream.truncated and stream.provider is flaky and audio.size == 2 * 1920
    assert backup.calls == []  # retrying elsewhere would say the beginning twice
    assert events[0][1]["provider"] == "flaky" and events[0][1]["fallback"] is None


def test_circuit_breaker_opens_and_recovers():
    clock = Clock()
    bad, good = ToneProvider("bad", fail_times=3), ToneProvider("good")
    registry, events = make(bad, good, failure_threshold=3, cooldown_s=30.0, clock=clock)
    for _ in range(3):
        assert collect(registry)[0].provider is good
    assert len(bad.calls) == 3 and events[-1][1]["circuit_opened"] is True
    state = {d["name"]: d for d in registry.describe()}
    assert state["bad"]["circuit_open"] and not state["good"]["circuit_open"]

    collect(registry)
    assert len(bad.calls) == 3  # skipped while the circuit is open
    clock.now = 31.0
    stream, _ = collect(registry)  # cool-down over: tried again, and it has recovered
    assert stream.provider is bad and len(bad.calls) == 4
    assert not {d["name"]: d for d in registry.describe()}["bad"]["circuit_open"]


def test_success_resets_the_failure_count():
    clock = Clock()
    flappy, good = ToneProvider("flappy", fail_times=2), ToneProvider("good")
    registry, _ = make(flappy, good, failure_threshold=3, clock=clock)
    collect(registry), collect(registry)
    assert collect(registry)[0].provider is flappy  # third call succeeds
    flappy.fail_times = 2
    collect(registry), collect(registry)
    assert not {d["name"]: d for d in registry.describe()}["flappy"]["circuit_open"]


def test_model_adapters_degrade_cleanly_without_their_libraries():
    pocket = PocketTTSProvider(default_voice=None)
    assert pocket.name == "pocket_tts" and pocket.sample_rate == 24000 and "streaming" in pocket.capabilities
    assert pocket.available() is False  # pocket_tts is not installed in the test environment
    registry, _ = make(pocket, ToneProvider("tone"))
    assert collect(registry)[0].provider.name == "tone"

    parakeet = ParakeetProvider()
    assert parakeet.available() is False and parakeet.sample_rate == 16000
    recognisers = RecognitionRegistry()
    recognisers.register(parakeet)
    with pytest.raises(SpeechProviderError):
        recognisers.select()

    class Echo:
        name = "echo"
        sample_rate = 16000

        def available(self):
            return True

        def load(self):
            pass

        def transcribe(self, audio):
            return f"{audio.size} samples"

        def close(self):
            pass

    recognisers.register(Echo())
    assert recognisers.select(["parakeet", "echo"]).transcribe(np.zeros(3)) == "3 samples"
    assert recognisers.names() == ["parakeet", "echo"]
