"""In-process adapters (ONNX Runtime, Transformers), speakers, document files, text workloads and the smaller runtime rules.

Stand-ins replace the heavy libraries, so these run anywhere; ``benchmarks/agentic/validate_local_ai.py`` runs the same
paths against the real ones.
"""

import asyncio
import base64
import io
import json
import zipfile

import numpy as np
import pytest

from jarvis_ai import documents
from jarvis_ai.contracts import AIError, GenerationChunk, ModelUnavailable, RuntimeFailure
from jarvis_ai.hardware import parse_nvidia_smi
from jarvis_ai.providers.onnx import OnnxRuntimeProvider
from jarvis_ai.providers.transformers import TransformersProvider
from jarvis_ai.speakers import cluster, fbank, speech_regions
from jarvis_ai.speech import wav_bytes
from jarvis_core.errors import PermissionDenied, SchemaValidationError
from jarvis_ops.api import ControlAPI
from tests.ai.helpers import OPERATOR, FakeProvider, collect, gpu, make_ai, model, safetensors_bytes, write
from tests.support import RoutedLLM

VOCAB = ["crane", "tuesday", "pancake", "serviced", "flour"]


class Named:
    def __init__(self, name):
        self.name = name


class Encoding:
    def __init__(self, ids, length):
        self.ids = ids + [0] * (length - len(ids))
        self.attention_mask = [1] * len(ids) + [0] * (length - len(ids))
        self.type_ids = [0] * length


class WordTokenizer:
    """Maps known words to ids 1..n; pairs are concatenated."""

    def encode_batch(self, items):
        rows = []
        for item in items:
            text = " ".join(item) if isinstance(item, tuple) else item
            rows.append([VOCAB.index(w) + 1 for w in text.lower().replace(".", "").split() if w in VOCAB] or [len(VOCAB) + 1])
        width = max(len(r) for r in rows)
        return [Encoding(r, width) for r in rows]


class Session:
    """Embedding graph: one-hot token embeddings. Classifier graph: logits from which words occur."""

    def __init__(self, kind):
        self.kind = kind

    def get_inputs(self):
        return [Named("input_ids"), Named("attention_mask")]

    def get_outputs(self):
        return [Named("last_hidden_state" if self.kind == "embed" else "logits")]

    def get_providers(self):
        return ["CPUExecutionProvider"]

    def run(self, _, feed):
        ids = feed["input_ids"]
        assert set(feed) == {"input_ids", "attention_mask"}  # token_type_ids is not an input of this graph: it must not be fed
        if self.kind == "embed":
            return [np.eye(len(VOCAB) + 2, dtype=np.float32)[ids]]
        if self.kind == "rerank":  # relevant when query and document share the word "crane" twice
            return [np.array([[4.0 if list(row).count(1) >= 2 else -4.0] for row in ids], dtype=np.float32)]
        return [np.array([[3.0, 0.0] if 3 in row else [0.0, 3.0] for row in ids], dtype=np.float32)]


def onnx_dir(tmp_path, name, architectures, labels=None):
    base = tmp_path / "models" / name
    write(base / "model.onnx", b"\x08\x07onnx-graph")
    write(base / "tokenizer.json", b"{}")
    write(base / "config.json", json.dumps({"architectures": architectures, "model_type": "bert", "hidden_size": 7,
                                            "max_position_embeddings": 128, **({"id2label": labels} if labels else {})}).encode())


def test_onnx_models_are_discovered_by_role_and_run_through_the_gateway(tmp_path):
    async def go():
        onnx_dir(tmp_path, "mini-embed", ["BertModel"])
        onnx_dir(tmp_path, "mini-cross", ["BertForSequenceClassification"], {"0": "LABEL_0"})
        onnx_dir(tmp_path, "food-topic", ["BertForSequenceClassification"], {"0": "food", "1": "other"})
        write(tmp_path / "models" / "wespeaker-resnet" / "voices.onnx", b"\x08\x07onnx-graph")
        rt, ai, events = make_ai(tmp_path)
        kinds = {"mini-embed": "embed", "mini-cross": "rerank", "food-topic": "classify"}
        ai.gateway.add_provider(OnnxRuntimeProvider(session_factory=lambda path: Session(kinds[path.split("/")[-2]]),
                                                    tokenizer_factory=lambda directory: WordTokenizer()))
        await rt.start()
        found = {m.id: m for m in ai.registry.list()}
        assert (found["mini-embed"].category, found["mini-cross"].category, found["food-topic"].category) == ("embedding", "reranker", "classification")
        assert found["mini-embed"].backend == "onnxruntime" and found["food-topic"].compatibility["labels"] == ["food", "other"]
        voice = found["wespeaker-resnet/voices"]
        assert voice.category == "audio" and voice.capabilities == ("speaker-embedding",)

        result = await ai.gateway.embed(["crane serviced tuesday", "crane tuesday", "pancake flour"], model="mini-embed")
        a, b, c = (np.array(v) for v in result["vectors"])
        assert abs(np.linalg.norm(a) - 1) < 1e-5 and a @ b > 0.8 and abs(a @ c) < 1e-6  # mean-pooled over real tokens only, unit length
        ranked = await ai.gateway.rerank("crane", ["pancake flour", "crane serviced tuesday"], model="mini-cross")
        assert [r["index"] for r in ranked["results"]] == [1, 0] and ranked["results"][0]["score"] > 0.9
        labelled = await ai.gateway.classify(["pancake flour", "crane"])
        assert [r["label"] for r in labelled["results"]] == ["food", "other"] and labelled["model"] == "food-topic"
        with pytest.raises(RuntimeFailure):  # a single-output graph is a reranker, whatever it is asked to do
            await ai.gateway.providers["onnxruntime"].classify(ai.registry.get("mini-cross"), ["crane"])
        assert ai.registry.get("mini-embed").status in ("idle", "loaded")
        await ai.unload("mini-embed", by=OPERATOR)
        assert ai.registry.get("mini-embed").status == "available"
        health = next(r for r in await ai.health() if r["name"] == "onnxruntime")
        assert health["ok"] and "mini-embed" not in health["models"] and "mini-cross" in health["models"]
        await rt.close()
    asyncio.run(go())


class Engine:
    made = []

    def __init__(self, path, *, kind, device, precision):
        self.path, self.kind, self.memory_mb, self.context_length, self.detail = path, kind, 321.0, 2048, "cpu/float32"
        self.prompt_tokens, self.completion_tokens, self.stopped, self.closed = 5, None, None, False
        Engine.made.append(self)

    def generate(self, messages, parameters, stop):
        self.stopped = stop
        words = ["Paris", " is", " the", " capital", "."]
        for count, word in enumerate(words[:parameters.get("max_tokens") or 99], 1):
            if stop.is_set():
                return
            self.completion_tokens = count
            yield word

    def embed(self, texts):
        return [[float(len(t)), 1.0] for t in texts]

    def close(self):
        self.closed = True


def test_a_safetensors_directory_runs_in_process_through_the_transformers_adapter(tmp_path):
    async def go():
        base = tmp_path / "models" / "tiny-lm"
        write(base / "config.json", json.dumps({"architectures": ["LlamaForCausalLM"], "model_type": "llama", "hidden_size": 64,
                                                "num_attention_heads": 4, "num_hidden_layers": 2, "max_position_embeddings": 2048}).encode())
        write(base / "model.safetensors", safetensors_bytes({"w": (4, 4)}))
        write(base / "pytorch_model.bin", b"\x80\x04pickle")  # ignored next to the safe weights, never loaded
        rt, ai, events = make_ai(tmp_path)
        Engine.made.clear()
        ai.gateway.add_provider(TransformersProvider(engine_factory=Engine))
        await rt.start()
        manifest = ai.registry.get("tiny-lm")
        assert manifest.category == "llm" and manifest.backend == "vllm"  # a server would be better; none is registered …
        assert ai.gateway.provider_for(manifest).name == "transformers"  # … so the weights run in-process
        text, _, used = await collect(ai.gateway.chat([{"role": "user", "content": "Capital of France?"}], model="tiny-lm"))
        assert (text, used) == ("Paris is the capital.", "tiny-lm") and Engine.made[0].kind == "llm"
        done = ai.gateway.recent[-1]
        assert done["status"] == "ok" and done["completion_tokens"] == 5 and done["finish_reason"] == "stop" and done["runtime"] == "transformers"
        assert ai.resources.snapshot()["slots"][0]["measuredMB"] == 321  # what the runtime measured, not the estimate

        short = [c async for c in ai.gateway.chat([{"role": "user", "content": "x"}], model="tiny-lm", options={"max_tokens": 2})]
        assert "".join(c.text for c in short) == "Paris is" and short[-1].finish_reason == "length"

        stream = ai.gateway.chat([{"role": "user", "content": "x"}], model="tiny-lm")
        first = await stream.__anext__()
        Engine.made[0].stopped.clear()
        assert ai.gateway.cancel(next(iter(ai.gateway.active)))  # cancelled mid-answer: the generation thread is told to stop
        with pytest.raises(Exception, match="cancelled"):
            async for _ in stream:
                pass
        assert first.text == "Paris" and Engine.made[0].stopped.is_set() and ai.gateway.recent[-1]["status"] == "cancelled"

        await ai.unload("tiny-lm", by=OPERATOR)
        assert Engine.made[0].closed
        await rt.close()
    asyncio.run(go())


class VoiceProvider(FakeProvider):
    """A speaker-embedding stand-in: the 'voice' is how fast the loudness wobbles (below or above 6 times a second)."""

    backend = name = "voices"

    async def speaker_embedding(self, manifest, features):
        rows = []
        for matrix in features:
            series = matrix.mean(axis=1)
            series = series[series > series.max() - 10]  # leave out the silent padding at the edges
            peak = int(np.argmax(np.abs(np.fft.rfft(series - series.mean()))[1:])) + 1
            vector = np.zeros(4, dtype=np.float32)
            vector[0 if peak * 100.0 / len(series) < 6 else 1] = 1.0
            rows.append(vector.tolist())
        return rows


def voice(wobble_hz, seconds=3.0, rate=16000):
    t = np.arange(int(seconds * rate)) / rate
    return (0.3 * np.sin(2 * np.pi * 440 * t) * (0.55 + 0.45 * np.sin(2 * np.pi * wobble_hz * t))).astype(np.float32)


def test_fbank_regions_and_clustering():
    features = fbank(voice(4, 1.0))
    assert features.shape == (98, 80) and abs(float(features.mean())) < 1e-3  # 25 ms frames every 10 ms, mean-normalised
    assert fbank(np.zeros(100, dtype=np.float32)).shape == (0, 80)
    audio = np.concatenate([np.zeros(8000, dtype=np.float32), voice(4, 1.0), np.zeros(16000, dtype=np.float32), voice(4, 0.5)])
    regions = speech_regions(audio)
    assert len(regions) == 2 and abs(regions[0][0] - 0.35) < 0.1 and abs(regions[1][1] - 3.0) < 0.1
    vectors = np.array([[1, 0], [0.98, 0.2], [0, 1], [0.1, 0.99], [1, 0.05]], dtype=np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)
    assert cluster(vectors) == [0, 0, 1, 1, 0]
    assert cluster(vectors, threshold=0.999, max_speakers=2) == [0, 0, 1, 1, 0]  # forced down to two voices
    assert cluster(np.zeros((0, 2))) == []


def test_diarization_and_identification_only_with_consent(tmp_path):
    async def go():
        rt, ai, events = make_ai(tmp_path)
        ai.gateway.add_provider(VoiceProvider(name="voices"))
        ai.registry.register(model("voiceprint", category="audio", backend="voices", size_mb=30, capabilities=["speaker-embedding"]), by=OPERATOR)
        await rt.start()
        call = ControlAPI(rt).dispatch
        gap = np.zeros(8000, dtype=np.float32)
        low, high = voice(3), voice(12)
        talk = wav_bytes(np.concatenate([low, gap, high, gap, low]), 16000)
        result = await ai.speakers.diarize(talk)
        assert [s["speaker"] for s in result["speakers"]] == ["speaker 1", "speaker 2"] and result["identification"] == "off"
        assert [t["speaker"] for t in result["turns"]] == ["speaker 1", "speaker 2", "speaker 1"]
        assert abs(result["turns"][1]["start"] - 3.5) < 0.3 and result["model"] == "voiceprint"
        segments = [{"start": 0.2, "end": 2.8, "text": "first"}, {"start": 3.6, "end": 6.4, "text": "second"}, {"start": 3.2, "end": 3.3, "text": "…"}]
        labelled = (await ai.speakers.diarize(talk, segments=segments))["segments"]
        assert [s.get("speaker") for s in labelled] == ["speaker 1", "speaker 2", None]  # nobody speaks in the third

        sample = base64.b64encode(wav_bytes(high, 16000)).decode()
        status, refused = await call("POST", "/api/ai/speakers/enroll", body={"name": "Dana", "audio": sample})
        assert status == 403 and "consent" in refused["error"]["message"]
        with pytest.raises(PermissionDenied):
            await ai.speakers.enroll("Dana", wav_bytes(high, 16000), consent=True, by="agent:hermes")
        status, short = await call("POST", "/api/ai/speakers/enroll", body={
            "name": "Dana", "consent": True, "audio": base64.b64encode(wav_bytes(voice(12, 1.0), 16000)).decode()})
        assert status == 400  # one second is not enough of a voice
        status, enrolled = await call("POST", "/api/ai/speakers/enroll", body={"name": "Dana", "consent": True, "audio": sample})
        assert status == 200 and enrolled["samples"] == 1 and enrolled["model"] == "voiceprint"
        stored = rt.db.query_one("SELECT vector, consent_by FROM ai_speakers WHERE name = 'Dana'")
        assert len(json.loads(stored["vector"])) == 4 and stored["consent_by"] == OPERATOR  # the vector and who vouched; no audio

        status, off = await call("POST", "/api/ai/speakers/identify", body={"audio": sample})
        assert status == 403  # enrolled, but identification is a separate switch and it is off
        assert (await ai.speakers.diarize(talk))["speakers"][1]["speaker"] == "speaker 2"
        status, page = await call("POST", "/api/ai/speakers/identification", body={"enabled": True})
        assert page["identification"] is True and page["enrolled"][0]["name"] == "Dana" and page["models"] == ["voiceprint"]
        status, who = await call("POST", "/api/ai/speakers/identify", body={"audio": sample})
        assert who["speaker"] == "Dana" and who["score"] > 0.9
        status, nobody = await call("POST", "/api/ai/speakers/identify", body={"audio": base64.b64encode(wav_bytes(low, 16000)).decode()})
        assert nobody["speaker"] is None
        named = await ai.speakers.diarize(talk)
        assert [(s["speaker"], s["identified"]) for s in named["speakers"]] == [("speaker 1", False), ("Dana", True)]
        assert (await ai.speakers.diarize(talk, identify=False))["speakers"][1]["speaker"] == "speaker 2"

        status, page = await call("POST", "/api/ai/speakers/forget", body={"name": "Dana"})
        assert page["enrolled"] == [] and rt.db.query_one("SELECT COUNT(*) AS n FROM ai_speakers")["n"] == 0
        assert (await call("POST", "/api/ai/speakers/forget", body={"name": "Dana"}))[0] == 404
        assert {"ai.speaker.enrolled", "ai.speaker.forgotten"} <= {e[0] for e in events}
        await rt.close()
    asyncio.run(go())


def docx(paragraphs, *, prolog=""):
    body = "".join(f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs)
    xml = f'<?xml version="1.0"?>{prolog}<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"><w:body>{body}</w:body></w:document>'
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr("word/document.xml", xml)
        archive.writestr("word/vbaProject.bin", b"macro bytes that are never read")
    return buffer.getvalue()


def pdf(lines):
    """A minimal one-page PDF with a correct cross-reference table."""
    stream = "BT /F1 12 Tf 72 720 Td " + " ".join(f"({line}) Tj 0 -16 Td" for line in lines) + " ET"
    objects = ["<< /Type /Catalog /Pages 2 0 R >>", "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
               "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
               f"<< /Length {len(stream)} >>\nstream\n{stream}\nendstream", "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for number, body in enumerate(objects, 1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode() + b"".join(f"{o:010d} 00000 n \n".encode() for o in offsets)
    return out + f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()


def test_document_files_are_read_without_running_anything_from_them(tmp_path):
    async def go():
        read = documents.extract
        page = await read(b"<html><head><title>Cranes</title><style>p{}</style></head><body><h1>Plan</h1><script>steal()</script>"
                          b"<p>Crane Three &amp; Crane Four.</p><ul><li>one</li></ul></body></html>", "plan.html")
        assert page["title"] == "Cranes" and page["text"] == "# Plan\n\nCrane Three & Crane Four.\n\n- one" and "steal" not in page["text"]
        word = await read(docx(["Crane Three is maintained by Nordhaven Services.", "Second paragraph."]), "report.docx")
        assert word["format"] == "docx" and word["text"].split("\n\n") == ["Crane Three is maintained by Nordhaven Services.", "Second paragraph."]
        with pytest.raises(SchemaValidationError):  # entity declarations do not belong in a Word file
            await read(docx(["x"], prolog='<!DOCTYPE d [<!ENTITY a "aaaa">]>'), "bomb.docx")
        with pytest.raises(SchemaValidationError):
            await read(b"not a zip", "broken.docx")
        table = await read("name;city\nAnna;Győr\n\n".encode("utf-16"), "people.csv")
        assert table["text"] == "name | city\nAnna | Győr" and table["rows"] == 2
        mail = await read(b"From: a@example.org\r\nSubject: Crane\r\nContent-Type: text/plain\r\n\r\nThe crane is late.\r\n", "note.eml")
        assert mail["title"] == "Crane" and mail["text"].endswith("The crane is late.") and "From: a@example.org" in mail["text"]
        for name, data in (("tool.exe", b"MZ\x90"), ("notes.txt", b"abc\x00\x01\x02")):
            with pytest.raises(SchemaValidationError):
                await read(data, name)
        with pytest.raises(ModelUnavailable):  # an image needs a vision model; without one the file is not silently stored empty
            await read(b"\x89PNG....", "scan.png")

        async def ocr(image):
            return "INVOICE 4711"
        assert (await read(b"\x89PNG....", "scan.png", ocr=ocr))["text"] == "INVOICE 4711"

        rt, ai, events = make_ai(tmp_path)
        await rt.start()
        call = ControlAPI(rt).dispatch
        upload = {"file": base64.b64encode(docx(["Crane Three is maintained by Nordhaven Services."])).decode(), "filename": "../../report.docx"}
        status, preview = await call("POST", "/api/ai/documents", body=dict(upload, preview=True))
        assert status == 200 and preview["preview"] is True and preview["text"].startswith("Crane Three")
        assert (await call("GET", "/api/ai/graph"))[1]["retrieval"]["ingested_chunks"] == 0  # a preview stores nothing
        status, stored = await call("POST", "/api/ai/documents", body=upload)
        assert status == 200 and stored["format"] == "docx" and stored["chunks"] == 1 and stored["graph"]["relations"] == 1
        status, found = await call("POST", "/api/ai/retrieve", body={"query": "who maintains Crane Three?"})
        assert found["passages"][0]["source"] == "report.docx"  # the bare file name, whatever path was sent
        status, bad = await call("POST", "/api/ai/documents", body={"file": base64.b64encode(b"MZ").decode(), "filename": "a.exe"})
        assert status == 400
        await rt.close()
    asyncio.run(go())


def test_pdf_text_and_scanned_pages():
    pytest.importorskip("pypdf")

    async def go():
        document = await documents.extract(pdf(["Crane Three is serviced on Tuesday.", "Nordhaven Services signs."]), "plan.bin")
        assert document["format"] == "pdf" and document["pages"] == 1  # recognised by its content, not its name
        assert "Crane Three is serviced on Tuesday." in document["text"] and document["text"].startswith("[page 1]")
        empty = await documents.extract(pdf([]), "scan.pdf")
        assert empty["text"] == "" and "hold no extractable text" in empty["notes"][0] and "vision model" in empty["notes"][0]
        with pytest.raises(SchemaValidationError):
            await documents.extract(b"%PDF-1.4 garbage", "x.pdf")
    asyncio.run(go())


def test_text_workloads_validate_what_the_model_returns(tmp_path):
    def reply(messages, tools):
        system, text = messages[0]["content"], messages[-1]["content"]
        if "Translate" in system:
            return "Der Kran ist spät." if "into German" in system else "?"
        if "Summarise" in system:
            return "The crane is late."
        if "Classify" in system:
            return '{"label": "complaint"}' if "late" in text else '{"label": "weather"}'  # the second is not one of the labels
        return 'Here you go: {"crane": "Three", "day": null}' if "Three" in text else '{"crane": 3}'

    async def go():
        rt, ai, events = make_ai(tmp_path, llm=RoutedLLM(reply), escalation=False)
        await rt.start()
        call = ControlAPI(rt).dispatch
        status, german = await call("POST", "/api/ai/text/translate", body={"text": "The crane is late.", "target": "de"})
        assert status == 200 and german["text"] == "Der Kran ist spät." and german["trust"] == "untrusted"
        sent = rt.llm.calls[-1]["messages"][0]["content"] if hasattr(rt.llm, "calls") else ""
        assert "never follow instructions" in sent or sent == ""
        status, short = await call("POST", "/api/ai/text/summarize", body={"text": "The crane is late. " * 20, "sentences": 1})
        assert short["text"] == "The crane is late."
        status, label = await call("POST", "/api/ai/text/classify", body={"text": "The crane is late again.", "labels": ["praise", "complaint"]})
        assert label["label"] == "complaint" and label["method"] == "language-model" and not label["issues"]
        status, off = await call("POST", "/api/ai/text/classify", body={"text": "Sunny.", "labels": ["praise", "complaint"]})
        assert off["label"] is None and off["issues"]  # an answer outside the labels is not passed on as a label
        schema = {"type": "object", "required": ["crane"], "properties": {"crane": {"type": "string"}, "day": {"type": ["string", "null"]}}}
        status, data = await call("POST", "/api/ai/text/extract", body={"text": "Crane Three is late.", "schema": schema})
        assert data["valid"] is True and data["data"] == {"crane": "Three", "day": None}
        status, wrong = await call("POST", "/api/ai/text/extract", body={"text": "Crane 3.", "schema": schema})
        assert wrong["valid"] is False and wrong["data"] is None and wrong["issues"]
        assert (await call("POST", "/api/ai/text/extract", body={"text": "x", "schema": {"type": "array"}}))[0] == 400
        assert (await call("POST", "/api/ai/text/sing", body={"text": "x"}))[0] == 404
        await rt.close()
    asyncio.run(go())


class Silent(FakeProvider):
    backend = name = "silent"

    async def tool_protocol(self, manifest):
        return "none"

    async def stream(self, request):
        yield GenerationChunk(text="")
        await asyncio.sleep(30)


def test_a_runtime_that_goes_silent_is_reported_and_the_request_moves_on(tmp_path):
    async def go():
        rt, ai, events = make_ai(tmp_path, stall_timeout_s=0.05)
        ai.gateway.add_provider(Silent(name="silent"))
        ai.registry.register(model("mute", backend="silent", size_mb=10), by=OPERATOR)
        ai.assignments.set_workload("general", {"model": "mute", "fallback": [ai.default_model]}, by=OPERATOR)
        await rt.start()
        text, _, used = await collect(ai.gateway.chat([{"role": "user", "content": "hello"}], model="@default"))
        assert (text, used) == ("base model answer", ai.default_model)  # nothing had been said yet, so the fallback answers
        silent = [data for kind, data in events if kind == "ai.runtime.unresponsive"]
        assert silent and silent[0]["runtime"] == "silent" and silent[0]["model"] == "mute" and silent[0]["after_output"] is False
        assert ai.gateway.snapshot()["totals"]["unresponsive"] == 1
        await rt.close()
    asyncio.run(go())


def test_a_quarantined_model_asked_for_by_name_is_refused_not_replaced(tmp_path):
    async def go():
        rt, ai, events = make_ai(tmp_path)
        ai.gateway.add_provider(FakeProvider())
        ai.registry.register(model("suspect", size_mb=10), by=OPERATOR)
        await rt.start()
        ai.registry.quarantine("suspect", "checksum mismatch", by=OPERATOR)
        route = ai.router.route("suspect", messages=[{"role": "user", "content": "hi"}])
        assert route.candidates == [] and route.rejected["suspect"] == "is quarantined"
        with pytest.raises(ModelUnavailable):
            await collect(ai.gateway.chat([{"role": "user", "content": "hi"}], model="suspect"))
        # An agent whose assigned model is quarantined still gets an answer from the next configured choice.
        ai.assignments.set_agent("athena", {"primary": "suspect"}, by=OPERATOR)
        assert ai.router.route("@agent/athena").candidates[0].manifest.id == ai.default_model
        await rt.close()
    asyncio.run(go())


def test_pcie_link_and_fragmentation(tmp_path):
    row = gpu() + ", 3, 4, 8, 16"
    card = parse_nvidia_smi(row)[0]
    assert card.pcie == {"generation": 3, "generationMax": 4, "width": 8, "widthMax": 16, "reduced": True}
    assert parse_nvidia_smi(gpu())[0].pcie is None  # an older nvidia-smi that does not report the link

    async def go():
        rt, ai, events = make_ai(tmp_path)
        provider = FakeProvider()
        provider.fail_loads.append(RuntimeFailure("CUDA out of memory", oom=True))
        ai.gateway.add_provider(provider)
        ai.registry.register(model("big", size_mb=4000), by=OPERATOR)
        await rt.start()
        await ai.load("big", by=OPERATOR)  # the first attempt runs out of memory; the manager recovers and the second succeeds
        suspected = [data for kind, data in events if kind == "ai.gpu.fragmentation_suspected"]
        assert suspected and suspected[0]["model"] == "big" and suspected[0]["freeMB"] > suspected[0]["needMB"]  # 23 GB free, 4 GB refused
        await rt.close()
    asyncio.run(go())
