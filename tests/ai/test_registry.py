"""Model discovery and the registry: found without being executed, validated, versioned, quarantined when changed."""

import json

import pytest

from jarvis_ai.discovery import describe_gguf, discover, read_gguf
from jarvis_core.errors import PermissionDenied, SchemaValidationError
from tests.ai.helpers import OPERATOR, gguf_bytes, kernel_parts, llama_meta, model, safetensors_bytes, write


def library(root):
    write(root / "llm" / "test-llama-7b.Q4_K_M.gguf", gguf_bytes(llama_meta()))
    write(root / "llm" / "copy-of-llama.gguf", gguf_bytes(llama_meta()))
    write(root / "embed" / "bge-small.gguf", gguf_bytes({"general.architecture": "bert", "general.name": "bge small", "bert.context_length": 512,
                                                         "bert.pooling_type": 1}))
    write(root / "voices" / "hu_HU-anna-medium.onnx", b"\x08\x07onnx")
    write(root / "voices" / "hu_HU-anna-medium.onnx.json", json.dumps({"audio": {"sample_rate": 22050}, "language": {"code": "hu_HU"},
                                                                         "num_speakers": 1}).encode())
    whisper = root / "asr" / "faster-whisper-small"
    write(whisper / "model.bin", b"ct2" * 100)
    write(whisper / "config.json", json.dumps({"alignment_heads": [[1, 2]]}).encode())
    write(whisper / "vocabulary.json", b"[]")
    hf = root / "hf" / "tiny-causal"
    write(hf / "config.json", json.dumps({"model_type": "llama", "architectures": ["LlamaForCausalLM"], "num_hidden_layers": 2,
                                          "num_attention_heads": 4, "hidden_size": 64, "max_position_embeddings": 2048}).encode())
    write(hf / "model.safetensors", safetensors_bytes({"w": (1000, 64), "b": (64,)}))
    write(hf / "pytorch_model.bin", b"\x80\x04pickle")
    write(root / "old" / "checkpoint.pt", b"\x80\x04pickle")
    write(root / "broken" / "truncated.gguf", b"GGUF\x03\x00")
    write(root / "notes.txt", b"not a model")
    return root


def test_gguf_metadata_is_read_from_the_header_only(tmp_path):
    path = write(tmp_path / "m.gguf", gguf_bytes(llama_meta(ctx=32768, file_type=17)))
    meta = read_gguf(str(path))
    assert meta["llama.context_length"] == 32768 and "tokenizer.ggml.tokens" not in meta, "arrays are skipped, not loaded"
    described = describe_gguf(str(path))
    assert described["runtime"] == {"backend": "llama-cpp", "quantization": "q5_k_m"}
    assert described["compatibility"]["headDim"] == 128 and described["capabilities"] == ["streaming", "tools", "chat"]
    assert described["license"] == {"id": "apache-2.0"}

    huge = write(tmp_path / "evil.gguf", b"GGUF" + (3).to_bytes(4, "little") + (0).to_bytes(8, "little") + (10**9).to_bytes(8, "little"))
    with pytest.raises(ValueError):
        read_gguf(str(huge))


def test_scan_registers_models_by_format_and_quarantines_what_cannot_be_trusted(tmp_path):
    parts = kernel_parts(tmp_path)
    report = parts.registry.scan([str(library(tmp_path / "models"))])
    found = {m.id: m for m in parts.registry.list()}

    llama = found["llm/test-llama-7b.q4_k_m"]
    assert (llama.category, llama.format, llama.backend, llama.status) == ("llm", "gguf", "llama-cpp", "available")
    assert llama.configuration["maxContextLength"] == 8192 and "chat" in llama.supportedTasks
    assert found["embed/bge-small"].category == "embedding"
    voice = found["voices/hu_hu-anna-medium"]
    assert (voice.category, voice.backend, voice.languages) == ("tts", "piper", ("hu_HU",))
    assert (found["asr/faster-whisper-small"].category, found["asr/faster-whisper-small"].backend) == ("asr", "faster-whisper")
    causal = found["hf/tiny-causal"]
    assert (causal.category, causal.backend, causal.compatibility["parameters"]) == ("llm", "vllm", 64064)
    assert "pytorch_model.bin" not in causal.files["members"] and "pickle" in report["problems"]["hf/tiny-causal"]

    assert found["old/checkpoint"].status == "quarantined" and "execute arbitrary code" in found["old/checkpoint"].lifecycle["reason"]
    assert found["broken/truncated"].status == "quarantined"
    assert sorted(report["quarantined"]) == ["broken/truncated", "old/checkpoint"]
    assert report["duplicates"] == [["llm/copy-of-llama", "llm/test-llama-7b.q4_k_m"]]
    assert "notes" not in found and len(report["added"]) == 6

    again = parts.registry.scan([str(tmp_path / "models")])
    assert again["added"] == [] and len(again["unchanged"]) == 8

    with pytest.raises(PermissionDenied):
        parts.registry.release("old/checkpoint", by=OPERATOR)  # a pickle is never released, by anyone


def test_a_changed_file_is_quarantined_and_a_missing_one_marked_unavailable(tmp_path):
    parts = kernel_parts(tmp_path)
    root = tmp_path / "models"
    path = write(root / "a.gguf", gguf_bytes(llama_meta()))
    other = write(root / "b.gguf", gguf_bytes(llama_meta(name="Other", ctx=4096)))
    parts.registry.scan([str(root)])
    assert parts.registry.validate("a", deep=True) is None
    pinned = parts.registry.get("a").files["sha256"]
    assert len(pinned) == 64

    data = bytearray(path.read_bytes())
    data[-10] ^= 0xFF  # same size, different content
    path.write_bytes(bytes(data))
    assert "checksum mismatch" in parts.registry.validate("a", deep=True)
    assert parts.registry.get("a").status == "quarantined"
    assert ("ai.model.quarantined", "ares") in [(t, d.get("by")) for t, d in parts.events]
    with pytest.raises(SchemaValidationError):
        parts.registry.release("a", by=OPERATOR)  # still not the file that was registered

    other.unlink()
    report = parts.registry.scan([str(root)])
    assert report["missing"] == ["b"] and parts.registry.get("b").status == "unavailable"
    write(root / "b.gguf", gguf_bytes(llama_meta(name="Other", ctx=4096)))
    assert parts.registry.scan([str(root)])["updated"] == ["b"] and parts.registry.get("b").status == "available"


def test_manual_registration_versions_aliases_and_lifecycle_rules(tmp_path):
    parts = kernel_parts(tmp_path)
    registry = parts.registry
    with pytest.raises(PermissionDenied):
        registry.register(model("m1"), by="athena")
    registry.register(model("m1", configuration={"temperature": 0.7}), by=OPERATOR)
    with pytest.raises(SchemaValidationError):
        registry.register({"id": "Bad Id", "name": "x", "category": "llm", "format": "gguf", "runtime": {"backend": "x"}}, by=OPERATOR)
    with pytest.raises(SchemaValidationError):
        registry.register(model("m2", category="telepathy"), by=OPERATOR)

    registry.update("m1", {"configuration": {"temperature": 0.2, "maxContextLength": 4096}}, by=OPERATOR, note="cooler")
    assert registry.get("m1").configuration == {"temperature": 0.2, "maxContextLength": 4096}
    with pytest.raises(SchemaValidationError):
        registry.update("m1", {"lifecycle": {"status": "loaded"}}, by=OPERATOR)
    assert [v["revision"] for v in registry.versions("m1")] == [2, 1]
    registry.rollback("m1", 1, by=OPERATOR)
    assert registry.get("m1").configuration == {"temperature": 0.7}

    registry.alias("primary", "m1", by=OPERATOR)
    assert registry.get("primary").id == "m1" and registry.aliases() == {"primary": "m1"}

    registry.transition("m1", "loading")
    registry.transition("m1", "loaded")
    with pytest.raises(SchemaValidationError):
        registry.transition("m1", "discovered")
    with pytest.raises(SchemaValidationError):
        registry.remove("m1", by=OPERATOR)
    states = [(d["from"], d["to"]) for t, d in parts.events if t == "ai.model.state"]
    assert states == [("available", "loading"), ("loading", "loaded")]

    # A restart forgets residency: nothing is loaded in a fresh process.
    from jarvis_ai.registry import ModelRegistry
    assert ModelRegistry(parts.db, parts.obs).get("m1").status == "available"

    registry.deprecate("m1", by=OPERATOR, replacement="m3")
    assert registry.get("m1").lifecycle["replacement"] == "m3"


def test_discovery_does_not_follow_links_out_of_the_model_directory(tmp_path):
    outside = write(tmp_path / "elsewhere" / "secret.gguf", gguf_bytes(llama_meta()))
    root = tmp_path / "models"
    root.mkdir()
    (root / "link.gguf").symlink_to(outside)
    assert list(discover(str(root))) == []
