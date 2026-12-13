"""The voice loop's turn handler: model text streamed into display and speech together."""

import asyncio

import jarvis
from jarvis_agents.runtime import JarvisRuntime
from jarvis_core.config import build_config
from jarvis_core.db import Database
from jarvis_speech.orchestrator import SpeechProcessingManager
from jarvis_speech.profiles import VoiceProfileManager
from jarvis_speech.providers import ProviderRegistry
from tests.conftest import run
from tests.speech.speech_fakes import RecordingSink, ToneProvider
from tests.support import ScriptedLLM

REPLY = "Good evening, sir. The reactor is at 3.5 percent... rising. Shall I alert Dr. Banner"


def build(tmp_path, turns, *, delay=0.0, provider=None, sink=None):
    runtime = JarvisRuntime(build_config({"home": str(tmp_path)}), llm=ScriptedLLM(turns, delay=delay),
                            db=Database(":memory:"))
    registry = ProviderRegistry()
    provider = provider or ToneProvider()
    registry.register(provider)
    sink = sink or RecordingSink()
    pipeline = SpeechProcessingManager(runtime.config.speech, runtime.obs, providers=registry,
                                       profiles=VoiceProfileManager(runtime.db), sink=sink)
    runtime.services["speech"] = pipeline
    return runtime, pipeline, provider, sink


def test_reply_is_displayed_and_spoken_from_the_same_stream(tmp_path):
    runtime, pipeline, provider, sink = build(tmp_path, [REPLY])
    shown = []
    jarvis.shutdown_event.clear()

    async def scenario():
        await jarvis.reply(runtime, "status report", shown.append, pipeline)
        pipeline.wait_idle(3)

    try:
        run(scenario())
    finally:
        pipeline.stop()
    assert " ".join(shown) == REPLY, "every word reaches the display, including the unterminated tail"
    assert len(shown) >= 3
    assert " ".join(provider.calls).replace("  ", " ").startswith("Good evening, sir.")
    assert len(provider.calls) == len(shown) and sink.audio().size > 0 and sink.utterances_ended == 1
    # Speech shares the runtime's event bus: the dashboard and traces see it.
    types = {e.type for e in runtime.obs.bus.history(types=["speech"])}
    assert {"speech.utterance.start", "speech.utterance.end"} <= types


def test_text_only_output_uses_the_same_chunker(tmp_path):
    runtime, pipeline, provider, _ = build(tmp_path, [REPLY])
    shown = []
    jarvis.shutdown_event.clear()
    try:
        run(jarvis.reply(runtime, "status report", shown.append, None))
    finally:
        pipeline.stop()
    assert " ".join(shown) == REPLY and provider.calls == []


def test_interrupting_a_reply_stops_the_turn_and_the_voice(tmp_path, monkeypatch):
    long_reply = " ".join(f"This is sentence number {i} of a long answer." for i in range(40))
    sink = RecordingSink(auto_play=False)
    runtime, pipeline, provider, sink = build(tmp_path, [long_reply], sink=sink,
                                              provider=ToneProvider(delay_s=0.02))
    monkeypatch.setattr(jarvis, "get_runtime", lambda: runtime)
    shown = []
    jarvis.shutdown_event.clear()

    async def scenario():
        turn = asyncio.ensure_future(jarvis.reply(runtime, "talk at length", shown.append, pipeline))
        while len(shown) < 2:
            await asyncio.sleep(0.005)
        assert jarvis.interrupt_reply() is True
        await asyncio.wait_for(turn, 3)

    try:
        run(scenario())
    finally:
        pipeline.stop()
    assert len(shown) < 40, "the model was stopped mid-answer"
    assert sink.flushes >= 1 and sink.queued_blocks == 0, "queued audio was discarded"
    assert len(provider.calls) < 40
    assert runtime.tasks.list()[0]["status"] == "cancelled"
