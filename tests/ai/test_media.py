"""Video timelines (scenes, sound track, alignment) and audio understanding."""

import asyncio
import json
import shutil
import subprocess

import numpy as np
import pytest

from jarvis_ai.multimodal import VideoTools, audio_profile, segment
from jarvis_ai.speech import wav_bytes
from jarvis_core.errors import SchemaValidationError
from tests.ai.fake_server import FakeServer
from tests.ai.helpers import OPERATOR, make_ai, write
from tests.support import RoutedLLM

RATE = 16000


def recording():
    """One second of silence, one of a 440 Hz tone, one of silence, half a second of tone."""
    t = np.arange(RATE) / RATE
    tone = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    quiet = np.zeros(RATE, dtype=np.float32)
    return wav_bytes(np.concatenate([quiet, tone, quiet, tone[: RATE // 2]]), RATE)


def test_scenes_are_built_from_cuts():
    assert segment(30.0, [10.0, 20.0], max_scenes=12) == [{"index": 0, "start": 0.0, "end": 10.0}, {"index": 1, "start": 10.0, "end": 20.0},
                                                         {"index": 2, "start": 20.0, "end": 30.0}]
    assert [s["end"] for s in segment(30.0, [10.0, 10.2, 29.8], max_scenes=12)] == [10.0, 30.0]  # flicker and a cut at the very end are ignored
    assert [(s["start"], s["end"]) for s in segment(30.0, [10.0, 12.0, 20.0], max_scenes=2)] == [(0.0, 20.0), (20.0, 30.0)]  # shortest merged first
    assert len(segment(60.0, [], max_scenes=12)) == 4 and len(segment(8.0, [], max_scenes=12)) == 1  # a long single shot is still sampled


def test_audio_is_measured_without_a_model_and_labelled_only_from_the_given_labels(tmp_path):
    profile = audio_profile(recording())
    assert profile["duration_s"] == 3.5 and profile["sample_rate"] == RATE and profile["clipped"] is False
    assert [(round(a["start"]), round(a["end"], 1)) for a in profile["active"]] == [(1, 2.0), (3, 3.5)]
    assert 0.5 < profile["silence_ratio"] < 0.6 and profile["rms_dbfs"] == pytest.approx(-14.6, abs=0.1) and profile["peak_dbfs"] == pytest.approx(-8.0, abs=0.1)
    replies = ["An alarm tone, twice.", "alarm.", "It is probably a doorbell or an alarm", "a kettle"]

    async def go():
        server = FakeServer({"qwen-audio": lambda body: replies.pop(0)})
        rt, ai, _ = make_ai(tmp_path)
        await rt.start()
        ai.add_runtime("local", "vllm", server.endpoint, by=OPERATOR)
        await ai.sync_runtime("local", by=OPERATOR)
        assert ai.registry.get("local/qwen-audio").category == "audio"
        mm = ai.multimodal
        assert (await mm.analyze_audio(recording(), task="profile")) == {"task": "profile", "profile": profile}
        told = await mm.analyze_audio(recording())
        assert told["text"] == "An alarm tone, twice." and told["model"] == "local/qwen-audio" and told["trust"] == "untrusted"
        part = server.chats("qwen-audio")[0]["messages"][0]["content"][1]
        assert part["type"] == "input_audio" and part["input_audio"]["format"] == "wav" and len(part["input_audio"]["data"]) > 1000
        labels = ["speech", "music", "alarm"]
        assert (await mm.analyze_audio(recording(), task="classify", labels=labels))["label"] == "alarm"
        assert (await mm.analyze_audio(recording(), task="classify", labels=["doorbell", "alarm"]))["label"] is None  # two labels named: no decision
        assert (await mm.analyze_audio(recording(), task="classify", labels=labels))["label"] is None  # "a kettle" was not offered
        for bad in (dict(audio=b""), dict(audio=recording(), task="classify", labels=["one"]), dict(audio=recording(), task="smell")):
            with pytest.raises(SchemaValidationError):
                await mm.analyze_audio(**bad)
        await rt.close()
        server.close()

    asyncio.run(go())


class Clip:
    """Stands in for ffmpeg: a 30-second film with two cuts and a sound track."""

    def __init__(self, audio=True):
        self.has_audio, self.frames = audio, []

    def probe(self, path):
        return {"duration": 30.0, "video": True, "audio": self.has_audio}

    def cuts(self, path, threshold):
        return [10.0, 20.0]

    def frame(self, path, at):
        self.frames.append(at)
        return b"PNG:%d" % at

    def audio(self, path):
        sound = np.zeros(30 * RATE, dtype=np.float32)
        for start, end in ((12.4, 14.0), (26.0, 27.5)):
            t = np.arange(int((end - start) * RATE)) / RATE
            sound[int(start * RATE):int(start * RATE) + t.size] = 0.3 * np.sin(2 * np.pi * 300 * t)
        return wav_bytes(sound, RATE)


def test_a_video_becomes_a_timeline_with_speech_placed_in_its_scene(tmp_path):
    async def go():
        import itertools

        seen = itertools.cycle(["A harbour at dawn.", "A crane lifts a container.", "The ship leaves."])
        server = FakeServer({"llava-vision": lambda body: next(seen), "whisper-large": None})
        # Like Whisper, the first segment is reported from 0.0 although nothing is audible until 12.4 s.
        server.transcript = {"text": "lift it now. cast off.", "language": "en",
                             "segments": [{"start": 0.0, "end": 14.0, "text": " lift it now."}, {"start": 26.0, "end": 27.5, "text": " cast off.", "speaker": "B"}]}
        notes = []
        rt, ai, _ = make_ai(tmp_path, llm=RoutedLLM(lambda messages, tools: notes.append(messages[-1]["content"]) or "A ship is loaded at dawn and sails."))
        await rt.start()
        ai.add_runtime("local", "vllm", server.endpoint, by=OPERATOR)
        await ai.sync_runtime("local", by=OPERATOR)
        clip = write(tmp_path / "harbour.mp4", b"stand-in")
        mm = ai.multimodal
        mm._video = tools = Clip()
        film = await mm.analyze_video_timeline(str(clip))
        assert tools.frames == [5.0, 15.0, 25.0]  # the middle of each scene
        assert [s["visual"] for s in film["scenes"]] == ["A harbour at dawn.", "A crane lifts a container.", "The ship leaves."]
        assert [[x["text"] for x in s["speech"]] for s in film["scenes"]] == [[], ["lift it now."], ["cast off."]]
        assert film["scenes"][1]["speech"][0]["start"] == pytest.approx(12.4, abs=0.05) and film["scenes"][2]["speech"][0]["speaker"] == "B"
        assert film["speech"]["model"] == "local/whisper-large" and film["speech"]["language"] == "en"
        assert film["temporal"] == {"duration": 30.0, "scenes": 3, "cuts_detected": 2, "cuts_per_minute": 4.0, "mean_scene_s": 10.0, "longest_scene": 0}
        assert film["summary"] == "A ship is loaded at dawn and sails." and "said: lift it now." in notes[0] and film["trust"] == "untrusted"
        mm._video = Clip(audio=False)
        silent = await mm.analyze_video_timeline(str(clip), summarize=False)
        assert silent["speech"]["skipped"] == "the file has no sound track" and silent["summary"] is None
        ai.registry.quarantine("local/whisper-large", "test", by=OPERATOR)
        mm._video = Clip()
        deaf = await mm.analyze_video_timeline(str(clip), summarize=False)
        assert deaf["speech"]["skipped"].startswith("no local speech model") and deaf["scenes"][1]["visual"]  # the picture half still works
        with pytest.raises(SchemaValidationError):
            await mm.analyze_video_timeline(str(tmp_path / "missing.mp4"))
        await rt.close()
        server.close()

    asyncio.run(go())


@pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")), reason="needs the ffmpeg and ffprobe programs")
def test_ffmpeg_finds_real_cuts_frames_and_the_sound_track(tmp_path):
    clip = str(tmp_path / "three.mp4")
    made = subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=160x120:d=2:r=10", "-f", "lavfi", "-i",
                           "color=c=blue:s=160x120:d=2:r=10", "-f", "lavfi", "-i", "testsrc=s=160x120:d=2:r=10", "-f", "lavfi", "-i",
                           "sine=frequency=440:duration=6", "-filter_complex", "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]", "-map", "[v]",
                           "-map", "3:a", "-c:v", "mpeg4", "-c:a", "aac", "-shortest", clip], capture_output=True, check=False)
    if made.returncode:
        pytest.skip("this ffmpeg build cannot write the test clip: " + made.stderr.decode()[-200:])
    tools = VideoTools()
    info = tools.probe(clip)
    assert info["video"] and info["audio"] and info["duration"] == pytest.approx(6.0, abs=0.3)
    cuts = tools.cuts(clip, 0.3)
    assert len(cuts) == 2 and cuts[0] == pytest.approx(2.0, abs=0.15) and cuts[1] == pytest.approx(4.0, abs=0.15)
    assert [(s["start"], s["end"]) for s in segment(info["duration"], cuts, max_scenes=12)][1] == (cuts[0].__round__(2), cuts[1].__round__(2))
    assert tools.frame(clip, 1.0)[:8] == b"\x89PNG\r\n\x1a\n"
    sound = audio_profile(tools.audio(clip))
    assert sound["sample_rate"] == 16000 and sound["duration_s"] == pytest.approx(6.0, abs=0.3) and sound["silence_ratio"] < 0.1
    silent = str(tmp_path / "silent.mp4")
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=c=red:s=160x120:d=1:r=10", "-c:v", "mpeg4", silent], capture_output=True, check=True)
    assert tools.probe(silent)["audio"] is False and tools.audio(silent) is None
    with pytest.raises(SchemaValidationError):
        tools.probe(str(write(tmp_path / "junk.mp4", b"not a video")))
