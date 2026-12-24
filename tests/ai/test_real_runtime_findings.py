"""Regressions for what the first run against real runtimes found (benchmarks/agentic/validate_local_ai.py)."""

import asyncio
import json

import numpy as np
import pytest

from jarvis_ai.contracts import ModelUnavailable
from jarvis_ai.rag import GatewayEmbedder
from jarvis_ai.speech import FasterWhisperProvider, PiperProvider, wav_array, wav_bytes
from tests.ai.fake_server import FakeServer
from tests.ai.helpers import OPERATOR, make_ai, model, write


class Whisper:
    def transcribe(self, samples, language=None):
        return iter([type("S", (), {"start": 0.0, "end": 1.0, "text": " guten morgen "})()]), type("I", (), {"language": "de"})()


def test_whisper_runs_on_the_cpu_when_cuda_is_not_usable_but_not_when_the_device_was_chosen(tmp_path):
    async def go():
        rt, ai, _ = make_ai(tmp_path)
        await rt.start()
        tried = []

        def factory(path, device, compute):
            tried.append((device, compute))
            if device == "cuda":
                raise RuntimeError("CUDA failed with error CUDA driver version is insufficient for CUDA runtime version")
            return Whisper()

        ai.gateway.add_provider(FasterWhisperProvider(factory=factory))
        weights = write(tmp_path / "models" / "whisper" / "model.bin", b"w" * 64)
        files = {"path": str(weights.parent), "kind": "directory"}
        ai.registry.register(model("whisper", category="asr", format="ctranslate2", runtime={"backend": "faster-whisper"}, files=files), by=OPERATOR)
        audio = wav_bytes(np.zeros(8000, dtype=np.float32), 16000)
        assert (await ai.gateway.transcribe(audio, model="whisper"))["text"] == "guten morgen"
        assert tried == [("cuda", "float16"), ("cpu", "int8")]
        ai.registry.register(model("whisper-gpu", category="asr", format="ctranslate2", runtime={"backend": "faster-whisper", "device": "cuda"},
                                   files=files), by=OPERATOR)
        with pytest.raises(ModelUnavailable, match="driver version"):  # the operator asked for the GPU: say why it failed, do not move it
            await ai.gateway.transcribe(audio, model="whisper-gpu")
        assert ai.registry.get("whisper-gpu").status == "failed"
        await rt.close()

    asyncio.run(go())


def test_a_piper_voice_is_played_at_the_rate_its_own_file_declares(tmp_path):
    async def go():
        rt, ai, _ = make_ai(tmp_path, scan_on_start=True)
        write(tmp_path / "models" / "en_US-lessac-low.onnx", b"o" * 512)
        write(tmp_path / "models" / "en_US-lessac-low.onnx.json", json.dumps(
            {"audio": {"sample_rate": 16000, "quality": "low"}, "language": {"code": "en_US"}, "num_speakers": 1}).encode())
        await rt.start()
        ai.gateway.add_provider(PiperProvider(binary="piper", runner=lambda argv, text: (np.ones(16000, dtype="<i2") * 900).tobytes()))
        voice = next(m for m in ai.registry.list(category="tts"))
        samples, rate = wav_array((await ai.gateway.synthesize("One second of speech.", model=voice.id))["audio"])
        assert rate == 16000 and samples.size / rate == 1.0  # it used to be labelled 22050 Hz: faster and higher than the voice
        await rt.close()

    asyncio.run(go())


def test_the_embedding_model_can_be_switched_without_a_restart(tmp_path):
    async def go():
        server = FakeServer({"bge-embed": None})
        rt, ai, _ = make_ai(tmp_path)
        await rt.start()
        embedder = rt.memory.embedder
        assert isinstance(embedder, GatewayEmbedder) and embedder.name.startswith("hashing") and embedder.is_remote is False
        await ai.rag.ingest("Crane three is serviced every second Tuesday.", source="a.txt", by=OPERATOR)
        ai.add_runtime("local", "vllm", server.endpoint, by=OPERATOR)
        await ai.sync_runtime("local", by=OPERATOR)
        assert embedder.name.startswith("hashing")  # a model that merely exists is not used until it is assigned
        ai.assignments.set_workload("embedding", {"model": "local/bge-embed"}, by=OPERATOR)
        assert (await ai.rag.reindex(by=OPERATOR))["embedder"] == "local-ai:local/bge-embed" and embedder.is_remote is True
        hits = (await ai.rag.retrieve("crane service", by=OPERATOR, rerank=False))["passages"]
        assert hits[0]["source"] == "a.txt" and embedder.dim == 3  # the stored document was re-embedded by the new model on first search
        assert [b for p, b in server.requests if p == "/v1/embeddings"]
        await rt.close()
        server.close()

    asyncio.run(go())
