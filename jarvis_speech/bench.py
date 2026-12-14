"""Micro-benchmarks for the speech pipeline: ``python -m jarvis_speech.bench``.

Everything here runs the real chunker, analysers and DSP. What is *simulated*
is stated in the output: there is no LLM or TTS model in the loop, so the
token stream is a fixed-rate schedule and the provider is a tone generator
with a configurable first-audio latency.
"""

import argparse
import threading
import time

import numpy as np

from jarvis_core.config import SpeechConfig
from jarvis_core.tracing import Observability
from jarvis_speech import dsp
from jarvis_speech.chunking import SpeechChunker, handle_sentence_endings
from jarvis_speech.orchestrator import SpeechProcessingManager
from jarvis_speech.profiles import VoiceProfileManager
from jarvis_speech.providers import ProviderRegistry

LONG_REPLY = (
    "Sir, the reactor output has been climbing steadily over the last several minutes, and although the "
    "containment field is holding for now, I would strongly recommend reducing power before the coolant "
    "temperature exceeds the safe threshold. Shall I begin the shutdown sequence?"
)
SHORT_REPLY = "Certainly, sir. The suit is fully charged and ready. Shall I open the bay doors?"
PROSE = (
    "The arc reactor converts the output of the palladium core, which means the suit draws power directly. "
    "Dr. Banner measured 3.14 gigajoules at 10:30 a.m. on Monday, e.g. during the test. Is that acceptable? "
    "Well... it depends! First, open the panel; then, press the red button, and wait for the light. "
)


def tokens_of(text: str, chars_per_token: int = 4):
    return [text[i:i + chars_per_token] for i in range(0, len(text), chars_per_token)]


def first_chunk_position(text: str, splitter: str) -> int:
    """Number of characters that must have streamed in before the first chunk is released."""
    received = ""
    chunker = SpeechChunker()
    for token in tokens_of(text):
        received += token
        if splitter == "legacy":
            sentence, _ = handle_sentence_endings(received)
            if sentence:
                return len(received)
        elif chunker.feed(token):
            return len(received)
    return len(text)


def bench_chunker(repeat: int = 400) -> float:
    text = PROSE * repeat
    chunker = SpeechChunker()
    started = time.perf_counter()
    count = 0
    for token in tokens_of(text):
        count += len(chunker.feed(token))
    count += len(chunker.flush())
    return len(text) / (time.perf_counter() - started)


def speech_like(seconds: float, sr: int) -> np.ndarray:
    t = np.arange(int(seconds * sr)) / sr
    voiced = sum(np.sin(2 * np.pi * f * t) / k for k, f in enumerate((140, 280, 420, 560, 2400), 1))
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 3.0 * t)
    return (0.2 * voiced * envelope).astype(np.float32)


def realtime_factor(make_processor, audio: np.ndarray, sr: int, block: int = 1920) -> float:
    processor = make_processor()
    started = time.perf_counter()
    for i in range(0, audio.size, block):
        processor.process(audio[i:i + block])
    processor.flush()
    return (audio.size / sr) / (time.perf_counter() - started)


class _Tone:
    name = "tone"
    capabilities = {"streaming"}
    sample_rate = 24000

    def __init__(self, first_audio_s: float):
        self.first_audio_s = first_audio_s

    def available(self):
        return True

    def load(self):
        pass

    def synthesize_stream(self, text, plan=None, *, voice=None):
        time.sleep(self.first_audio_s)
        total = int(len(text) * 0.06 * self.sample_rate)
        t = np.arange(total) / self.sample_rate
        audio = (0.2 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
        for start in range(0, total, 1920):
            yield audio[start:start + 1920]

    def close(self):
        pass


class _NullSink:
    sample_rate = 24000
    block_size = 256

    def __init__(self):
        self.first_write = None
        self.done = threading.Event()

    def write(self, block):
        if self.first_write is None:
            self.first_write = time.perf_counter()

    def mark(self, callback):
        callback()

    def end_of_utterance(self):
        self.done.set()

    def flush(self):
        pass


def pipeline_overhead_ms(text: str, runs: int = 20) -> float:
    """Median time from handing text to the pipeline until its first audio block
    reaches the sink, with a zero-latency provider — i.e. the cost this pipeline adds."""
    samples = []
    for _ in range(runs):
        registry = ProviderRegistry()
        registry.register(_Tone(0.0))
        sink = _NullSink()
        manager = SpeechProcessingManager(SpeechConfig(), Observability(), providers=registry,
                                          profiles=VoiceProfileManager(), sink=sink)
        started = time.perf_counter()
        manager.say(text)
        sink.done.wait(10)
        manager.stop()
        samples.append((sink.first_write - started) * 1000.0)
    return float(np.median(samples))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tokens-per-s", type=float, default=20.9,
                        help="simulated LLM speed (default: llama3.2:3b from benchmarks/llm/RESULTS.md)")
    parser.add_argument("--ttft-ms", type=float, default=244.0, help="simulated LLM time to first token")
    parser.add_argument("--tts-first-audio-ms", type=float, default=873.0,
                        help="simulated TTS time to first audio (default: README latency evaluation)")
    args = parser.parse_args()
    chars_per_s = args.tokens_per_s * 4

    print("## Measured (real code, this machine)\n")
    print("| Metric | Value |")
    print("| --- | --- |")
    print(f"| Chunker throughput (4-char deltas) | {bench_chunker():,.0f} chars/s |")
    sr = 24000
    audio = speech_like(20.0, sr)
    cases = [
        ("Time-stretch ×1.15 (WSOLA)", lambda: dsp.TimeStretcher(1.15, sr)),
        ("Time-stretch ×0.90 (WSOLA)", lambda: dsp.TimeStretcher(0.90, sr)),
        ("Pitch +2 st (WSOLA + resample)", lambda: dsp.ProsodyShifter(sr, pitch_semitones=2.0)),
        ("Rate ×1.15 and pitch −1 st", lambda: dsp.ProsodyShifter(sr, rate=1.15, pitch_semitones=-1.0)),
    ]
    for label, factory in cases:
        print(f"| {label}, 24 kHz | {realtime_factor(factory, audio, sr):,.0f}× real time |")
    print(f"| Pipeline overhead to first audio block (analysis + DSP, zero-latency provider) "
          f"| {pipeline_overhead_ms(SHORT_REPLY):.1f} ms |")

    print("\n## Time to first speakable chunk and first audio\n")
    print(f"Simulated: token stream at {args.tokens_per_s:g} tokens/s (4 chars/token) after a "
          f"{args.ttft_ms:g} ms first-token delay; TTS first-audio latency {args.tts_first_audio_ms:g} ms. "
          "Chunk positions are computed by the real splitters.\n")
    print("| Reply | Splitter | Chars needed | First chunk at | First audio at |")
    print("| --- | --- | --- | --- | --- |")
    for text in (LONG_REPLY, SHORT_REPLY):
        label = f"first sentence of {text.index('.') + 1} chars"
        for name, key in (("legacy `handle_sentence_endings`", "legacy"), ("adaptive `SpeechChunker`", "adaptive")):
            needed = first_chunk_position(text, key)
            first_chunk = args.ttft_ms + 1000.0 * needed / chars_per_s
            print(f"| {label} | {name} | {needed} | {first_chunk:,.0f} ms | "
                  f"{first_chunk + args.tts_first_audio_ms:,.0f} ms |")


if __name__ == "__main__":
    main()
