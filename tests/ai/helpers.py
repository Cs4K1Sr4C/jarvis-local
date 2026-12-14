"""Fixtures for the local-AI tests: model files written by hand, a scriptable GPU, a scriptable runtime."""

import asyncio
import json
import struct
import types

from jarvis_ai.contracts import ModelRuntime, RuntimeFailure, RuntimeHealth
from jarvis_ai.hardware import GPU, HardwareDetector
from jarvis_core.config import build_config
from jarvis_core.db import Database
from jarvis_core.tracing import build_observability

OPERATOR = "operator"
SMI_HEADER = "index,uuid,name,total,used,free,util,memutil,temp,power,limit,driver,pci,cc"


def gguf_bytes(meta: dict, *, version: int = 3, payload: int = 4096) -> bytes:
    """A syntactically valid GGUF file with ``meta`` and ``payload`` bytes standing in for tensors."""
    def string(text):
        raw = text.encode()
        return struct.pack("<Q", len(raw)) + raw

    out = b"GGUF" + struct.pack("<IQQ", version, 0, len(meta))
    for key, value in meta.items():
        out += string(key)
        if isinstance(value, bool):
            out += struct.pack("<I?", 7, value)
        elif isinstance(value, int):
            out += struct.pack("<II", 4, value)
        elif isinstance(value, float):
            out += struct.pack("<If", 6, value)
        elif isinstance(value, list):  # array of strings, like a vocabulary
            out += struct.pack("<IIQ", 9, 8, len(value)) + b"".join(string(v) for v in value)
        else:
            out += struct.pack("<I", 8) + string(str(value))
    return out + b"\0" * payload


def llama_meta(name="Test Llama", *, ctx=8192, layers=32, heads=32, embedding=4096, file_type=15, template="{{ messages }} tools"):
    return {"general.architecture": "llama", "general.name": name, "general.file_type": file_type, "general.license": "apache-2.0",
            "llama.context_length": ctx, "llama.block_count": layers, "llama.embedding_length": embedding,
            "llama.attention.head_count": heads, "llama.attention.head_count_kv": 8,
            "tokenizer.ggml.tokens": ["<s>", "</s>", "hello"], "tokenizer.chat_template": template}


def safetensors_bytes(tensors: dict, metadata=None, dtype="F16") -> bytes:
    header, offset = {}, 0
    for name, shape in tensors.items():
        count = 1
        for dim in shape:
            count *= dim
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [offset, offset + count * 2]}
        offset += count * 2
    if metadata:
        header["__metadata__"] = metadata
    raw = json.dumps(header).encode()
    return struct.pack("<Q", len(raw)) + raw + b"\0" * 64


def write(path, data: bytes):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def gpu(index=0, total=24000, used=1000, *, util=10, temp=50, name="NVIDIA GeForce RTX 4090", cc="8.9") -> str:
    return f"{index}, GPU-{index:04d}, {name}, {total}, {used}, {total - used}, {util}, 5, {temp}, 80.5, 450.0, 560.94, 00000000:0{index + 1}:00.0, {cc}"


class FakeSmi:
    """Stands in for the ``nvidia-smi`` binary: tests set ``rows`` and may let loads move ``used``."""

    def __init__(self, *rows):
        self.rows = list(rows)
        self.fail = False

    def __call__(self, argv):
        if self.fail:
            raise OSError("NVML: Unknown Error")
        if any(a.startswith("--query-gpu") for a in argv):
            return "\n".join(self.rows) + "\n"
        if any(a.startswith("--query-compute-apps") for a in argv):
            return ""
        return "| NVIDIA-SMI 560.94   Driver Version: 560.94   CUDA Version: 12.6 |"

    def use(self, index: int, delta_mb: float):
        cells = [c.strip() for c in self.rows[index].split(",")]
        used = float(cells[4]) + delta_mb
        cells[4], cells[5] = str(used), str(float(cells[3]) - used)
        self.rows[index] = ", ".join(cells)


def detector(smi) -> HardwareDetector:
    from jarvis_ai.hardware import NvidiaSmiProbe

    return HardwareDetector(probes=[NvidiaSmiProbe(runner=smi)])


class FakeProvider:
    """A runtime adapter whose loads take (fake) GPU memory and can be made to fail."""

    backend, endpoint = "fake", None

    def __init__(self, smi=None, *, name="fake", memory=None, load_s=0.0):
        self.name, self.smi, self.memory, self.load_s = name, smi, memory or {}, load_s
        self.loaded, self.calls, self.fail_loads = {}, [], []

    async def initialize(self):
        pass

    async def load_model(self, manifest):
        self.calls.append(("load", manifest.id))
        await asyncio.sleep(self.load_s)
        if self.fail_loads:
            raise self.fail_loads.pop(0)
        mb = self.memory.get(manifest.id)
        if mb and self.smi:
            self.smi.use(0, mb)
        self.loaded[manifest.id] = mb
        return ModelRuntime(manifest.id, manifest.runtime.get("served_name") or manifest.id)

    async def unload_model(self, manifest):
        self.calls.append(("unload", manifest.id))
        mb = self.loaded.pop(manifest.id, None)
        if mb and self.smi:
            self.smi.use(0, -mb)

    async def health(self):
        return RuntimeHealth(True, self.backend, models=tuple(self.loaded))

    async def dispose(self):
        pass


def model(model_id, *, size_mb=4000, category="llm", backend="fake", **extra):
    data = {"id": model_id, "name": model_id, "category": category, "format": "gguf",
            "runtime": {"backend": backend}, "memory": {"weightsMB": size_mb, "overheadMB": 0}}
    data.update(extra)
    return data


def kernel_parts(tmp_path, smi=None, **ai):
    """Registry + monitor + resource manager wired like the kernel does, for focused tests."""
    from jarvis_ai.hardware import HardwareMonitor, HardwareProfiler
    from jarvis_ai.registry import ModelRegistry
    from jarvis_ai.resources import GPUResourceManager

    ai.setdefault("monitor_interval_s", 0)
    ai.setdefault("min_residency_s", 0)
    config = build_config({"home": str(tmp_path), "ai": ai})
    db = Database(":memory:")
    obs = build_observability(config.observability, db)
    registry = ModelRegistry(db, obs, is_admin=lambda p: p == OPERATOR)
    monitor = HardwareMonitor(detector(smi or FakeSmi()), obs, config.ai)
    manager = GPUResourceManager(registry, monitor, HardwareProfiler(), config.ai, obs)
    events = []
    obs.bus.subscribe(lambda e: events.append((e.type, e.data)), types=("ai",))
    return types.SimpleNamespace(config=config, db=db, obs=obs, registry=registry, monitor=monitor, manager=manager, events=events)


__all__ = ["RuntimeFailure", "GPU"]


def make_ai(tmp_path, *, smi=None, llm=None, pantheon=None, db=None, **ai):
    """A real runtime (scripted default model, fake nvidia-smi) with the Local AI kernel in the path."""
    from jarvis_agents.runtime import JarvisRuntime
    from tests.support import RoutedLLM

    ai.setdefault("monitor_interval_s", 0)
    ai.setdefault("min_residency_s", 0)
    config = {"home": str(tmp_path), "ai": ai, "tools": {"approval_mode": "auto"},
              "pantheon": dict({"llm_planning": False, "heartbeat_s": 0, "message_backoff_s": 0.005, "hitl_timeout_s": 2.0}, **(pantheon or {}))}
    runtime = JarvisRuntime(build_config(config), llm=llm or RoutedLLM(lambda messages, tools: "base model answer"),
                            db=db or Database(":memory:"))
    runtime.ai.monitor.detector = detector(smi or FakeSmi(gpu()))
    runtime.ai.detector = runtime.ai.monitor.detector
    runtime.ai.monitor.sample()
    events = []
    runtime.obs.bus.subscribe(lambda e: events.append((e.type, e.data)), types=("ai",))
    return runtime, runtime.ai, events


async def collect(stream):
    text, calls, model = [], [], None
    async for chunk in stream:
        text.append(chunk.text)
        calls.extend(chunk.tool_calls)
        model = getattr(chunk, "model", model)
    return "".join(text), calls, model
