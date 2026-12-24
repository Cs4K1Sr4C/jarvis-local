"""Model discovery: find model files and describe them **without running or deserialising them**.

Only bounded header reads and JSON side-car files are used:

* GGUF — the key/value metadata block (architecture, context length,
  quantization, chat template);
* safetensors — the JSON header (tensor shapes → parameter count);
* Hugging Face style directories — ``config.json`` / ``model_index.json``;
* ONNX, TensorRT engines, CTranslate2 directories, Piper voices — by layout
  and side-car metadata.

Pickle-based checkpoints (``.pt``, ``.pth``, ``.ckpt``, ``.pkl``,
``pytorch_model.bin``) can execute code when loaded. They are listed so the
operator can see them, marked ``quarantined``, and no adapter will load them.
"""

import hashlib
import json
import os
import re
import struct
from typing import Iterator, List, Optional

GGUF_MAGIC = b"GGUF"
_MAX_HEADER = 64 * 2**20
_MAX_ELEMENTS = 4_000_000
_SCALARS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_FILE_TYPES = {0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 7: "q8_0", 8: "q5_0", 9: "q5_1", 10: "q2_k", 11: "q3_k_s",
               12: "q3_k_m", 13: "q3_k_l", 14: "q4_k_s", 15: "q4_k_m", 16: "q5_k_s", 17: "q5_k_m", 18: "q6_k"}
_QUANT_IN_NAME = re.compile(r"(?i)[.\-_](q\d_k_[sml]|q\d_[01k]|q\d|f16|fp16|f32|bf16|awq|gptq|int8|[48]bit)(?=[.\-_]|$)")
_PICKLE = (".pt", ".pth", ".ckpt", ".pkl", ".pickle")
_DTYPE_BITS = {"F64": 64, "F32": 32, "F16": 16, "BF16": 16, "I64": 64, "I32": 32, "I16": 16, "I8": 8, "U8": 8, "BOOL": 8}

_NAME_HINTS = (  # first match wins; applied to lower-cased names and architectures
    ("reranker", ("rerank", "cross-encoder", "crossencoder")),
    ("embedding", ("embed", "bge-", "e5-", "gte-", "minilm", "sentence", "nomic")),
    ("asr", ("whisper", "parakeet", "wav2vec", "canary", "conformer")),
    ("tts", ("piper", "tts", "xtts", "vits", "kokoro", "bark")),
    ("image-generation", ("stable-diffusion", "sdxl", "flux", "diffusion", "unet")),
    ("vision", ("clip", "siglip", "vit-", "yolo", "detr", "dino", "ocr")),
    ("multimodal", ("llava", "qwen2-vl", "qwen-vl", "pixtral", "internvl", "minicpm-v", "phi-3-vision", "vision-instruct", "mmproj")),
    ("audio", ("qwen-audio", "clap", "audio", "wespeaker", "voxceleb", "ecapa", "titanet", "speaker")),
    ("classification", ("classif", "sentiment", "deberta", "roberta")),
)
_TASKS = {
    "llm": ("generation", "chat", "summarization", "translation", "extraction"), "embedding": ("embedding",),
    "reranker": ("reranking",), "asr": ("transcription",), "tts": ("synthesis",), "vision": ("classification", "detection"),
    "multimodal": ("chat", "visual-question-answering", "ocr", "document-understanding"),
    "image-generation": ("text-to-image", "image-to-image", "inpainting"), "audio": ("audio-understanding",),
    "classification": ("classification",), "video": ("video-understanding",), "specialized": (),
}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9._\-/]+", "-", text.lower()).strip("-/.") or "model"


def guess_category(*names: str, default: str = "specialized") -> str:
    text = " ".join(n for n in names if n).lower()
    for category, needles in _NAME_HINTS:
        if any(n in text for n in needles):
            return category
    return default


def quick_hash(path: str, size: int) -> str:
    """Fingerprint from the first and last MiB plus the size: cheap, good enough to spot duplicates and edits."""
    digest = hashlib.sha256(str(size).encode())
    with open(path, "rb") as handle:
        digest.update(handle.read(2**20))
        if size > 2**21:
            handle.seek(-(2**20), os.SEEK_END)
            digest.update(handle.read(2**20))
    return digest.hexdigest()


def sha256_file(path: str, chunk: int = 8 * 2**20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_hash(directory: str, names: List[str]) -> str:
    """Stable hash over a directory model: every file's relative name and contents."""
    digest = hashlib.sha256()
    for name in sorted(names):
        digest.update(name.encode() + b"\0" + sha256_file(os.path.join(directory, name)).encode())
    return digest.hexdigest()


# -- GGUF --------------------------------------------------------------------

class _Reader:
    def __init__(self, handle, limit: int):
        self.h, self.limit = handle, limit

    def take(self, n: int) -> bytes:
        if n < 0 or self.h.tell() + n > self.limit:
            raise ValueError("gguf: metadata exceeds the header limit")
        data = self.h.read(n)
        if len(data) != n:
            raise ValueError("gguf: truncated file")
        return data

    def scalar(self, kind: int):
        fmt = _SCALARS[kind]
        return struct.unpack(fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self, keep: bool = True) -> Optional[str]:
        length = struct.unpack("<Q", self.take(8))[0]
        if not keep or length > 2**20:
            if self.h.tell() + length > self.limit:
                raise ValueError("gguf: metadata exceeds the header limit")
            self.h.seek(length, os.SEEK_CUR)
            return None
        return self.take(length).decode("utf-8", "replace")

    def value(self, kind: int, keep: bool):
        if kind in _SCALARS:
            return self.scalar(kind)
        if kind == 8:
            return self.string(keep)
        if kind == 9:
            inner, count = struct.unpack("<IQ", self.take(12))
            if count > _MAX_ELEMENTS:
                raise ValueError("gguf: array too large")
            if inner in _SCALARS:
                span = struct.calcsize(_SCALARS[inner]) * count
                if self.h.tell() + span > self.limit:
                    raise ValueError("gguf: metadata exceeds the header limit")
                self.h.seek(span, os.SEEK_CUR)
            else:
                for _ in range(count):
                    self.value(inner, False)
            return ("array", count)
        raise ValueError(f"gguf: unknown value type {kind}")


def read_gguf(path: str) -> dict:
    """The scalar and short-string metadata of a GGUF file. Arrays (vocabularies) are skipped, tensors never read."""
    size = os.path.getsize(path)
    with open(path, "rb") as handle:
        reader = _Reader(handle, min(size, _MAX_HEADER))
        if reader.take(4) != GGUF_MAGIC:
            raise ValueError("not a GGUF file")
        version = reader.scalar(4)
        if version not in (2, 3):
            raise ValueError(f"gguf: unsupported version {version}")
        tensors, pairs = struct.unpack("<QQ", reader.take(16))
        if pairs > 100_000:
            raise ValueError("gguf: implausible metadata count")
        meta = {"gguf.version": version, "gguf.tensors": tensors}
        for _ in range(pairs):
            key = reader.string()
            kind = reader.scalar(4)
            value = reader.value(kind, keep=True)
            if key is not None and not isinstance(value, tuple) and value is not None:
                meta[key] = value
    return meta


def describe_gguf(path: str) -> dict:
    meta = read_gguf(path)
    arch = str(meta.get("general.architecture", "unknown"))
    name = str(meta.get("general.name") or os.path.splitext(os.path.basename(path))[0])
    match = _QUANT_IN_NAME.search(os.path.basename(path))
    quant = _FILE_TYPES.get(meta.get("general.file_type")) or (match.group(1).lower() if match else None)
    template = str(meta.get("tokenizer.chat_template") or "")
    heads, embedding = meta.get(f"{arch}.attention.head_count"), meta.get(f"{arch}.embedding_length")
    category = "embedding" if meta.get(f"{arch}.pooling_type") is not None or arch in ("bert", "nomic-bert") else \
        "multimodal" if arch == "clip" or "mmproj" in name.lower() else guess_category(name, default="llm")
    capabilities = ["streaming"] + (["tools"] if "tools" in template else []) + (["chat"] if template else [])
    return {
        "name": name, "category": category, "format": "gguf", "architecture": arch,
        "runtime": {"backend": "llama-cpp", "quantization": quant},
        "capabilities": capabilities,
        "configuration": {"maxContextLength": meta.get(f"{arch}.context_length")},
        "compatibility": {"layers": meta.get(f"{arch}.block_count"), "embedding": embedding, "heads": heads,
                          "kvHeads": meta.get(f"{arch}.attention.head_count_kv"),
                          "headDim": (embedding // heads) if embedding and heads else None,
                          "sizeLabel": meta.get("general.size_label"), "ggufVersion": meta["gguf.version"]},
        "license": {"id": meta.get("general.license")},
        "hardwareRequirements": {"supportedPrecisions": [quant] if quant else [], "cudaRequired": False},
    }


# -- safetensors / Hugging Face directories ----------------------------------

def read_safetensors_header(path: str) -> dict:
    with open(path, "rb") as handle:
        (length,) = struct.unpack("<Q", handle.read(8))
        if length > _MAX_HEADER:
            raise ValueError("safetensors: header too large")
        return json.loads(handle.read(length))


def safetensors_parameters(path: str) -> tuple:
    header = read_safetensors_header(path)
    total, bits = 0, {}
    for key, tensor in header.items():
        if key == "__metadata__" or not isinstance(tensor, dict):
            continue
        count = 1
        for dim in tensor.get("shape", []):
            count *= int(dim)
        total += count
        bits[tensor.get("dtype")] = bits.get(tensor.get("dtype"), 0) + count
    dominant = max(bits, key=bits.get) if bits else None
    return total, dominant, header.get("__metadata__") or {}


def _load_json(path: str) -> dict:
    try:
        if os.path.getsize(path) > 8 * 2**20:
            return {}
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def describe_directory(directory: str, names: List[str]) -> Optional[dict]:
    """A model stored as a directory (Transformers, Diffusers, CTranslate2). ``None`` if it is not one."""
    lower = {n.lower() for n in names}
    base = os.path.basename(directory.rstrip(os.sep))
    config = _load_json(os.path.join(directory, "config.json")) if "config.json" in lower else {}
    weights = [n for n in names if n.endswith(".safetensors")]
    if "model_index.json" in lower:  # Diffusers pipeline
        index = _load_json(os.path.join(directory, "model_index.json"))
        return {"name": base, "category": "image-generation", "format": "diffusers", "architecture": index.get("_class_name", "diffusion"),
                "runtime": {"backend": "diffusers"}, "hardwareRequirements": {"supportedPrecisions": ["fp16", "fp32"], "cudaRequired": True}}
    if "model.bin" in lower and config and ("vocabulary.json" in lower or "vocabulary.txt" in lower or "tokenizer.json" in lower):
        whisper = "num_mel_bins" in json.dumps(config) or "whisper" in base.lower() or "alignment_heads" in config
        return {"name": base, "category": "asr" if whisper else guess_category(base, default="llm"), "format": "ctranslate2",
                "architecture": "whisper" if whisper else "ctranslate2", "runtime": {"backend": "faster-whisper" if whisper else "ctranslate2"},
                "capabilities": ["timestamps", "language-detection"] if whisper else [],
                "hardwareRequirements": {"supportedPrecisions": ["int8", "fp16", "fp32"], "cudaRequired": False}}
    graphs = [n for n in names if n.lower().endswith(".onnx")]
    if config and graphs and not weights and "tokenizer.json" in lower:  # a text model exported to ONNX, with its tokenizer
        architectures = config.get("architectures") or []
        labels = config.get("id2label") or {}
        if any(a.endswith("ForSequenceClassification") for a in architectures):
            category = "reranker" if len(labels) <= 1 else "classification"
        elif any(a.endswith(("ForCausalLM", "LMHeadModel")) for a in architectures):
            category = "llm"  # registered so it is visible; the ONNX adapter does not generate text
        else:
            category = guess_category(base, default="embedding")
        size = max(os.path.getsize(os.path.join(directory, n)) for n in graphs)
        return {"name": base, "category": category, "format": "onnx", "architecture": str(config.get("model_type", "onnx")),
                "runtime": {"backend": "onnxruntime"},
                "configuration": {"maxContextLength": config.get("max_position_embeddings")},
                "compatibility": {"embedding": config.get("hidden_size"), "architectures": architectures,
                                  "labels": [labels[k] for k in sorted(labels, key=lambda k: int(k))] if len(labels) > 1 else None},
                "memory": {"weightsMB": round(size / 2**20), "estimated": True},
                "hardwareRequirements": {"supportedPrecisions": ["fp32", "fp16", "int8"], "cudaRequired": False}}
    if config and weights:
        architectures = config.get("architectures") or []
        model_type = str(config.get("model_type", "unknown"))
        text = " ".join([base, model_type] + architectures)
        default = "llm" if any(a.endswith(("ForCausalLM", "LMHeadModel")) for a in architectures) else "specialized"
        category = guess_category(text, default=default)
        params, dtype = 0, None
        try:
            for name in weights:
                count, dominant, _ = safetensors_parameters(os.path.join(directory, name))
                params, dtype = params + count, dtype or dominant
        except (OSError, ValueError, struct.error):
            pass
        heads, hidden = config.get("num_attention_heads"), config.get("hidden_size")
        backend = {"llm": "vllm", "multimodal": "vllm", "asr": "transformers", "embedding": "transformers",
                   "reranker": "transformers"}.get(category, "transformers")
        return {"name": base, "category": category, "format": "safetensors", "architecture": model_type,
                "runtime": {"backend": backend, "quantization": {"F16": "fp16", "BF16": "bf16", "F32": "fp32"}.get(dtype)},
                "configuration": {"maxContextLength": config.get("max_position_embeddings") or config.get("n_positions")},
                "compatibility": {"parameters": params or None, "layers": config.get("num_hidden_layers"), "heads": heads,
                                  "kvHeads": config.get("num_key_value_heads"), "embedding": hidden,
                                  "headDim": (hidden // heads) if hidden and heads else None, "architectures": architectures},
                "memory": {"weightsMB": round(params * _DTYPE_BITS.get(dtype, 16) / 8 / 2**20) if params else None, "estimated": True},
                "hardwareRequirements": {"supportedPrecisions": ["fp16", "bf16", "fp32"], "cudaRequired": backend == "vllm"}}
    return None


def describe_file(path: str) -> Optional[dict]:
    name = os.path.basename(path)
    lower, stem = name.lower(), os.path.splitext(name)[0]
    if lower.endswith(".gguf"):
        try:
            return describe_gguf(path)
        except (OSError, ValueError, struct.error, KeyError) as exc:
            return {"name": stem, "category": guess_category(stem, default="llm"), "format": "gguf", "runtime": {"backend": "llama-cpp"},
                    "_problem": f"unreadable GGUF header: {exc}"}
    if lower.endswith(".onnx"):
        sidecar = _load_json(path + ".json")
        if sidecar.get("audio") or sidecar.get("phoneme_type") or sidecar.get("espeak"):  # a Piper voice
            language = (sidecar.get("language") or {}).get("code") or (sidecar.get("espeak") or {}).get("voice")
            return {"name": stem, "category": "tts", "format": "onnx", "architecture": "vits", "runtime": {"backend": "piper"},
                    "languages": [language] if language else [], "capabilities": ["streaming"],
                    "configuration": {"defaultParameters": {"sampleRate": (sidecar.get("audio") or {}).get("sample_rate"),
                                                            "speakers": sidecar.get("num_speakers", 1)}},
                    "hardwareRequirements": {"supportedPrecisions": ["fp32"], "cudaRequired": False}}
        where = os.path.basename(os.path.dirname(path))
        category = guess_category(stem, where)
        speaker = category == "audio" and any(h in f"{stem} {where}".lower() for h in ("wespeaker", "voxceleb", "ecapa", "titanet", "speaker"))
        return {"name": stem, "category": category, "format": "onnx", "architecture": "onnx",
                "capabilities": ["speaker-embedding"] if speaker else [],
                "memory": {"weightsMB": round(os.path.getsize(path) / 2**20), "estimated": True},
                "runtime": {"backend": "onnxruntime"}, "hardwareRequirements": {"supportedPrecisions": ["fp32", "fp16", "int8"], "cudaRequired": False}}
    if lower.endswith((".engine", ".plan")):
        return {"name": stem, "category": guess_category(stem, default="llm"), "format": "tensorrt", "architecture": "tensorrt",
                "runtime": {"backend": "tensorrt-llm"}, "hardwareRequirements": {"supportedPrecisions": ["fp16", "int8"], "cudaRequired": True},
                "compatibility": {"note": "TensorRT engines are built for one GPU model and TensorRT version; rebuild after changing either."}}
    if lower.endswith(_PICKLE) or lower == "pytorch_model.bin":
        return {"name": stem, "category": guess_category(stem), "format": "pickle", "runtime": {"backend": "none"},
                "_problem": "pickle-based checkpoint: loading it can execute arbitrary code. Convert it to safetensors or GGUF."}
    if lower.endswith(".safetensors"):
        try:
            params, dtype, meta = safetensors_parameters(path)
        except (OSError, ValueError, struct.error) as exc:
            return {"name": stem, "category": guess_category(stem), "format": "safetensors", "runtime": {"backend": "transformers"},
                    "_problem": f"unreadable safetensors header: {exc}"}
        diffusion = "modelspec.architecture" in meta or "ss_base_model_version" in meta
        return {"name": stem, "category": "image-generation" if diffusion else guess_category(stem, str(meta.get("modelspec.architecture", ""))),
                "format": "safetensors", "architecture": str(meta.get("modelspec.architecture", "unknown")),
                "runtime": {"backend": "diffusers" if diffusion else "transformers"},
                "compatibility": {"parameters": params},
                "memory": {"weightsMB": round(params * _DTYPE_BITS.get(dtype, 16) / 8 / 2**20), "estimated": True},
                "hardwareRequirements": {"supportedPrecisions": ["fp16", "fp32"], "cudaRequired": False}}
    return None


def discover(root: str, *, max_depth: int = 6) -> Iterator[dict]:
    """Yield a description for every model under ``root``. Symlinks are not followed out of the tree."""
    root = os.path.realpath(root)
    if not os.path.isdir(root):
        return
    for directory, subdirs, names in os.walk(root, followlinks=False):
        depth = directory[len(root):].count(os.sep)
        subdirs[:] = sorted(d for d in subdirs if not d.startswith(".")) if depth < max_depth else []
        names = sorted(n for n in names if not n.startswith("."))
        relative = os.path.relpath(directory, root)
        as_directory = describe_directory(directory, names) if directory != root else None
        if as_directory:
            files = [n for n in names if os.path.isfile(os.path.join(directory, n))]
            size = sum(os.path.getsize(os.path.join(directory, n)) for n in files)
            unsafe = [n for n in files if n.lower().endswith(_PICKLE) or n.lower() == "pytorch_model.bin"]
            if unsafe:
                as_directory["_note"] = f"ignored pickle file(s) next to the safe weights: {', '.join(unsafe)}"
            yield dict(as_directory, id=slug(relative.replace(os.sep, "/")),
                       files={"path": directory, "sizeBytes": size, "kind": "directory",
                              "members": [n for n in files if n not in unsafe],
                              "mtime": max((os.path.getmtime(os.path.join(directory, n)) for n in files), default=0)})
            subdirs[:] = []
            continue
        for name in names:
            path = os.path.join(directory, name)
            if os.path.islink(path) and not os.path.realpath(path).startswith(root + os.sep):
                continue
            description = describe_file(path)
            if description is None:
                continue
            size = os.path.getsize(path)
            rel = name if relative == "." else f"{relative}/{name}"
            yield dict(description, id=slug(os.path.splitext(rel.replace(os.sep, "/"))[0]),
                       files={"path": path, "sizeBytes": size, "kind": "file", "mtime": os.path.getmtime(path),
                              "quickHash": quick_hash(path, size)})


def tasks_for(category: str) -> tuple:
    return _TASKS.get(category, ())
