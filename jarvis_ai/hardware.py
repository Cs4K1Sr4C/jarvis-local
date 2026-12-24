"""Hardware intelligence: what is in this machine, what it can run, and how it is doing right now.

Detection goes through NVML when ``pynvml`` is installed and through
``nvidia-smi`` otherwise; both are read-only. On a machine without an NVIDIA
GPU the snapshot simply has no GPUs — nothing here guesses.

The profiler separates two questions that are easy to conflate:

* *theoretical* fit — would the model fit into the card's total memory?
* *runtime* fit — does it fit into what is free **now**, next to what is
  already loaded?

and it estimates memory as weights + KV cache (context × batch) + runtime
overhead, never from parameter count alone.
"""

import asyncio
import csv
import io
import logging
import os
import platform
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

logger = logging.getLogger(__name__)

_QUERY = ("index,uuid,name,memory.total,memory.used,memory.free,utilization.gpu,utilization.memory,temperature.gpu,"
          "power.draw,power.limit,driver_version,pci.bus_id,compute_cap,"
          "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max")

# Compute capability → what the card can do. Sources: NVIDIA's CUDA GPU compute capability table.
_TENSOR_CORES_FROM = 7.0  # Volta and newer (the GTX 16xx series, also 7.5, is the exception: no tensor cores)
_BF16_FROM = 8.0  # Ampere and newer
_FP8_FROM = 8.9  # Ada and newer

# Bits per weight for common GGUF quantizations (llama.cpp's own figures, rounded).
QUANT_BITS = {"q2_k": 3.35, "q3_k_s": 3.5, "q3_k_m": 3.9, "q3_k_l": 4.3, "q4_0": 4.55, "q4_k_s": 4.6, "q4_k_m": 4.85,
              "q5_0": 5.55, "q5_k_s": 5.55, "q5_k_m": 5.7, "q6_k": 6.6, "q8_0": 8.5, "f16": 16.0, "fp16": 16.0,
              "bf16": 16.0, "f32": 32.0, "fp32": 32.0, "int8": 8.0, "awq": 4.25, "gptq": 4.25, "4bit": 4.5, "8bit": 8.5}


@dataclass
class GPU:
    index: int
    uuid: str
    name: str
    memory_total_mb: float
    memory_used_mb: float
    memory_free_mb: float
    utilization: Optional[float] = None  # 0..1
    memory_utilization: Optional[float] = None
    temperature_c: Optional[float] = None
    power_w: Optional[float] = None
    power_limit_w: Optional[float] = None
    driver: Optional[str] = None
    pci_bus: Optional[str] = None
    compute_capability: Optional[float] = None
    pcie: Optional[dict] = None  # negotiated link: generation, width, and whether it is below what the card supports
    processes: List[dict] = field(default_factory=list)  # [{"pid", "name", "memory_mb"}]

    @property
    def memory_fraction(self) -> float:
        return self.memory_used_mb / self.memory_total_mb if self.memory_total_mb else 0.0

    def capabilities(self) -> dict:
        cc = self.compute_capability
        gtx16 = "gtx 16" in self.name.lower()
        precisions = ["fp32", "fp16", "int8"] + (["bf16"] if cc and cc >= _BF16_FROM else []) + (["fp8"] if cc and cc >= _FP8_FROM else [])
        return {"tensorCores": bool(cc and cc >= _TENSOR_CORES_FROM and not gtx16) if cc else None,
                "precisions": precisions if cc else ["fp32", "fp16"], "computeCapability": cc}

    def to_dict(self) -> dict:
        return dict(asdict(self), memory_fraction=round(self.memory_fraction, 4), capabilities=self.capabilities())


@dataclass
class HardwareSnapshot:
    gpus: List[GPU]
    cuda: dict  # {"available", "version", "driver", "source"}
    cpu: dict  # {"arch", "model", "cores", "load"}
    ram: dict  # {"total_mb", "available_mb"}
    storage: List[dict]  # [{"path", "total_mb", "free_mb"}]
    source: str  # nvml | nvidia-smi | none | injected
    taken_at: float = field(default_factory=time.time)
    error: Optional[str] = None

    def gpu(self, device) -> Optional[GPU]:
        return next((g for g in self.gpus if str(device) in (str(g.index), g.uuid)), None)

    def to_dict(self) -> dict:
        return {"gpus": [g.to_dict() for g in self.gpus], "cuda": self.cuda, "cpu": self.cpu, "ram": self.ram,
                "storage": self.storage, "source": self.source, "taken_at": self.taken_at, "error": self.error}


def _number(value: str) -> Optional[float]:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None  # "[N/A]", "[Not Supported]"


def _pcie(gen, gen_max, width, width_max) -> Optional[dict]:
    """PCIe link as negotiated and as the card supports. A card in a slower or narrower slot loads models more slowly."""
    if gen is None and width is None:
        return None
    reduced = bool((gen and gen_max and gen < gen_max) or (width and width_max and width < width_max))
    return {"generation": int(gen) if gen else None, "generationMax": int(gen_max) if gen_max else None,
            "width": int(width) if width else None, "widthMax": int(width_max) if width_max else None, "reduced": reduced}


def parse_nvidia_smi(text: str) -> List[GPU]:
    """Parse ``nvidia-smi --query-gpu=<_QUERY> --format=csv,noheader,nounits`` output."""
    gpus = []
    for row in csv.reader(io.StringIO(text.strip())):
        cells = [c.strip() for c in row]
        if len(cells) < 6 or _number(cells[0]) is None:
            continue
        cells += [""] * (18 - len(cells))
        total, used, free = (_number(cells[3]) or 0.0), (_number(cells[4]) or 0.0), _number(cells[5])
        util, mem_util = _number(cells[6]), _number(cells[7])
        gpus.append(GPU(
            index=int(float(cells[0])), uuid=cells[1], name=cells[2], memory_total_mb=total, memory_used_mb=used,
            memory_free_mb=free if free is not None else max(0.0, total - used),
            utilization=util / 100 if util is not None else None,
            memory_utilization=mem_util / 100 if mem_util is not None else None,
            temperature_c=_number(cells[8]), power_w=_number(cells[9]), power_limit_w=_number(cells[10]),
            driver=cells[11] or None, pci_bus=cells[12] or None, compute_capability=_number(cells[13]),
            pcie=_pcie(*(_number(c) for c in cells[14:18]))))
    return gpus


def parse_compute_apps(text: str, gpus: List[GPU]) -> None:
    """Attach ``--query-compute-apps=gpu_uuid,pid,process_name,used_memory`` rows to their GPUs."""
    by_uuid = {g.uuid: g for g in gpus}
    for row in csv.reader(io.StringIO(text.strip())):
        cells = [c.strip() for c in row]
        if len(cells) >= 4 and cells[0] in by_uuid:
            by_uuid[cells[0]].processes.append({"pid": int(_number(cells[1]) or 0), "name": cells[2], "memory_mb": _number(cells[3])})


Runner = Callable[[List[str]], str]


def _run(argv: List[str]) -> str:
    return subprocess.run(argv, capture_output=True, text=True, timeout=8, check=True).stdout  # noqa: S603 (fixed argv)


class NvidiaSmiProbe:
    source = "nvidia-smi"

    def __init__(self, runner: Runner = _run, binary: Optional[str] = None):
        self._runner, self._binary = runner, binary

    def available(self) -> bool:
        return self._runner is not _run or bool(self._binary or shutil.which("nvidia-smi"))

    def read(self) -> tuple:
        binary = self._binary or shutil.which("nvidia-smi") or "nvidia-smi"
        gpus = parse_nvidia_smi(self._runner([binary, f"--query-gpu={_QUERY}", "--format=csv,noheader,nounits"]))
        try:
            parse_compute_apps(self._runner([binary, "--query-compute-apps=gpu_uuid,pid,process_name,used_memory",
                                             "--format=csv,noheader,nounits"]), gpus)
        except Exception as exc:  # optional detail; older drivers lack some fields
            logger.debug("nvidia-smi compute apps unavailable: %s", exc)
        cuda_version = None
        try:
            banner = self._runner([binary])
            if "CUDA Version:" in banner:
                cuda_version = banner.split("CUDA Version:")[1].split()[0].strip("|")
        except Exception as exc:
            logger.debug("nvidia-smi banner unavailable: %s", exc)
        driver = gpus[0].driver if gpus else None
        # The banner reports the highest CUDA version the *driver* supports, not an installed toolkit.
        return gpus, {"available": bool(gpus), "version": cuda_version, "driver": driver, "source": "driver"}


class NvmlProbe:
    """NVML through ``pynvml`` (``nvidia-ml-py``), when installed."""

    source = "nvml"

    def __init__(self):
        self._nvml = None

    def available(self) -> bool:
        try:
            import pynvml  # type: ignore

            pynvml.nvmlInit()
            self._nvml = pynvml
            return True
        except Exception:
            return False

    def read(self) -> tuple:
        n = self._nvml
        text = lambda v: v.decode() if isinstance(v, bytes) else v  # noqa: E731

        def optional(fn, *args):
            try:
                return fn(*args)
            except Exception:
                return None

        gpus = []
        for index in range(n.nvmlDeviceGetCount()):
            handle = n.nvmlDeviceGetHandleByIndex(index)
            mem = n.nvmlDeviceGetMemoryInfo(handle)
            util = optional(n.nvmlDeviceGetUtilizationRates, handle)
            power = optional(n.nvmlDeviceGetPowerUsage, handle)
            limit = optional(n.nvmlDeviceGetEnforcedPowerLimit, handle)
            cc = optional(n.nvmlDeviceGetCudaComputeCapability, handle)
            pci = optional(n.nvmlDeviceGetPciInfo, handle)
            gpu = GPU(index=index, uuid=text(n.nvmlDeviceGetUUID(handle)), name=text(n.nvmlDeviceGetName(handle)),
                      memory_total_mb=mem.total / 2**20, memory_used_mb=mem.used / 2**20, memory_free_mb=mem.free / 2**20,
                      utilization=util.gpu / 100 if util else None, memory_utilization=util.memory / 100 if util else None,
                      temperature_c=optional(n.nvmlDeviceGetTemperature, handle, n.NVML_TEMPERATURE_GPU),
                      power_w=power / 1000 if power else None, power_limit_w=limit / 1000 if limit else None,
                      driver=text(optional(n.nvmlSystemGetDriverVersion)), pci_bus=text(pci.busId) if pci else None,
                      compute_capability=float(f"{cc[0]}.{cc[1]}") if cc else None)
            for proc in optional(n.nvmlDeviceGetComputeRunningProcesses, handle) or []:
                gpu.processes.append({"pid": proc.pid, "name": text(optional(n.nvmlSystemGetProcessName, proc.pid)) or "",
                                      "memory_mb": proc.usedGpuMemory / 2**20 if proc.usedGpuMemory else None})
            gpus.append(gpu)
        cuda = optional(n.nvmlSystemGetCudaDriverVersion)
        version = f"{cuda // 1000}.{(cuda % 1000) // 10}" if cuda else None
        return gpus, {"available": bool(gpus), "version": version, "driver": gpus[0].driver if gpus else None, "source": "driver"}


def system_info(paths: List[str]) -> tuple:
    cpu = {"arch": platform.machine(), "model": platform.processor() or None, "cores": os.cpu_count(), "load": None}
    try:
        cpu["load"] = round(os.getloadavg()[0] / (os.cpu_count() or 1), 3)
    except (OSError, AttributeError):
        pass
    ram = {"total_mb": None, "available_mb": None}
    try:
        with open("/proc/meminfo", encoding="ascii") as handle:
            info = {line.split(":")[0]: float(line.split()[1]) / 1024 for line in handle if ":" in line}
        ram = {"total_mb": round(info["MemTotal"]), "available_mb": round(info.get("MemAvailable", info.get("MemFree", 0)))}
    except (OSError, KeyError, ValueError, IndexError):
        try:
            ram["total_mb"] = round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**20)
        except (ValueError, OSError, AttributeError):
            pass
    storage = []
    for path in paths:
        try:
            usage = shutil.disk_usage(path)
            storage.append({"path": path, "total_mb": round(usage.total / 2**20), "free_mb": round(usage.free / 2**20)})
        except OSError:
            storage.append({"path": path, "total_mb": None, "free_mb": None})
    return cpu, ram, storage


class HardwareDetector:
    def __init__(self, *, probes: Optional[list] = None, storage_paths: Optional[List[str]] = None):
        self._probes = probes if probes is not None else [NvmlProbe(), NvidiaSmiProbe()]
        self._paths = storage_paths or []
        self._probe = None

    def snapshot(self) -> HardwareSnapshot:
        cpu, ram, storage = system_info(self._paths)
        if self._probe is None:
            self._probe = next((p for p in self._probes if p.available()), False)
        if not self._probe:
            return HardwareSnapshot([], {"available": False, "version": None, "driver": None, "source": None},
                                    cpu, ram, storage, "none")
        try:
            gpus, cuda = self._probe.read()
            return HardwareSnapshot(gpus, cuda, cpu, ram, storage, self._probe.source)
        except Exception as exc:  # a GPU that stops answering is an event, not a crash
            return HardwareSnapshot([], {"available": False, "version": None, "driver": None, "source": None},
                                    cpu, ram, storage, self._probe.source, error=f"{type(exc).__name__}: {exc}")


# -- profiling ---------------------------------------------------------------

def quant_bits(quantization: Optional[str]) -> Optional[float]:
    return QUANT_BITS.get((quantization or "").lower().replace("-", "_"))


class HardwareProfiler:
    """Memory estimates and per-GPU suitability. Estimates are labelled as such everywhere they travel."""

    RUNTIME_OVERHEAD_MB = {"llama-cpp": 300, "ollama": 400, "vllm": 1500, "tensorrt-llm": 1200, "triton": 1000,
                           "transformers": 1200, "onnxruntime": 700}

    def estimate(self, manifest, *, context: Optional[int] = None, batch: int = 1, concurrency: int = 1) -> dict:
        """Estimated device memory for ``manifest`` in MB: weights + KV cache + runtime overhead."""
        memory, arch = manifest.memory or {}, manifest.compatibility or {}
        size_mb = (manifest.files.get("sizeBytes") or 0) / 2**20
        weights = memory.get("weightsMB") or size_mb
        basis = "file size" if weights else "unknown"
        if not weights and arch.get("parameters"):
            bits = quant_bits(manifest.runtime.get("quantization")) or 16.0
            weights, basis = arch["parameters"] * bits / 8 / 2**20, "parameter count × bits per weight"
        context = int(context or manifest.configuration.get("maxContextLength") or 0)
        kv = 0.0
        if manifest.category in ("llm", "multimodal") and context:
            layers, heads_kv, head_dim = arch.get("layers"), arch.get("kvHeads") or arch.get("heads"), arch.get("headDim")
            if not head_dim and arch.get("embedding") and arch.get("heads"):
                head_dim = arch["embedding"] / arch["heads"]
            if layers and heads_kv and head_dim:
                # K and V, fp16, per layer, per token: 2 × layers × kv_heads × head_dim × 2 bytes
                kv = 2 * layers * heads_kv * head_dim * 2 * context * max(1, batch) * max(1, concurrency) / 2**20
            else:
                kv = (memory.get("perTokenKVMB") or 0.06) * context * max(1, batch) * max(1, concurrency)
                basis += "; KV cache from a default per-token figure (architecture unknown)"
        overhead = memory["overheadMB"] if memory.get("overheadMB") is not None else self.RUNTIME_OVERHEAD_MB.get(manifest.backend, 600)
        total = weights + kv + overhead
        measured = memory.get("measuredMB")
        return {"weightsMB": round(weights), "kvCacheMB": round(kv), "overheadMB": round(overhead), "totalMB": round(total),
                "context": context, "batch": batch, "concurrency": concurrency, "basis": basis,
                "estimated": True, "measuredMB": measured, "planMB": round(max(total, measured or 0))}

    def fit(self, manifest, gpu: GPU, *, reserve_mb: float = 0, context: Optional[int] = None, committed_mb: float = 0) -> dict:
        estimate = self.estimate(manifest, context=context)
        need = estimate["planMB"]
        theoretical = need <= gpu.memory_total_mb - reserve_mb
        # Free memory as the device reports it, minus what we have promised to loads that are still in flight.
        free_now = gpu.memory_free_mb - reserve_mb - committed_mb
        cuda_ok = not manifest.hardwareRequirements.get("cudaRequired") or gpu.compute_capability is not None
        max_context = None
        per_token = estimate["kvCacheMB"] / estimate["context"] if estimate["context"] else 0
        if per_token:
            max_context = max(0, int((gpu.memory_total_mb - reserve_mb - estimate["weightsMB"] - estimate["overheadMB"]) / per_token))
        return {"device": gpu.index, "needMB": need, "theoretical": theoretical and cuda_ok, "runtime": need <= free_now and cuda_ok,
                "freeNowMB": round(max(0.0, free_now)), "headroomMB": round(free_now - need), "maxPracticalContext": max_context,
                "estimate": estimate}

    def profile(self, gpu: GPU, *, reserve_mb: float = 0) -> dict:
        """What class of model this card is suited to. Sizes assume a ~4.85 bit quantization and 8k context."""
        usable = max(0.0, gpu.memory_total_mb - reserve_mb)
        caps = gpu.capabilities()

        def largest(bits: float) -> float:  # billions of parameters whose weights use ~80% of usable memory
            return round(usable * 0.8 * 2**20 * 8 / bits / 1e9, 1)

        tier = ("workstation" if usable >= 40000 else "high" if usable >= 20000 else "mid" if usable >= 10000
                else "entry" if usable >= 5000 else "minimal")
        return {
            "device": gpu.index, "name": gpu.name, "usableMB": round(usable), "tier": tier,
            "largestModelB": {"q4": largest(4.85), "q8": largest(8.5), "fp16": largest(16.0)},
            "quantizations": ["q4_k_m", "q5_k_m", "q8_0"] + (["fp16"] if usable >= 16000 else []) + (["awq"] if caps["tensorCores"] else []),
            "precisions": caps["precisions"], "tensorCores": caps["tensorCores"],
            "preferredBackends": (["tensorrt-llm", "vllm", "llama-cpp"] if caps["tensorCores"] and usable >= 16000
                                  else ["llama-cpp", "ollama"]),
            "suitedTo": [w for w, need in (("llm", 4000), ("asr", 1500), ("tts", 1000), ("embedding", 800),
                                           ("image-generation", 6000), ("vision", 6000), ("video", 12000)) if usable >= need],
            "concurrentSmallModels": int(usable // 6000),
            "estimated": True,
        }


# -- monitoring --------------------------------------------------------------

class HardwareMonitor:
    """Polls the detector and raises events when a threshold is crossed (once per crossing, with hysteresis)."""

    def __init__(self, detector: HardwareDetector, obs, config, *, history: int = 240):
        self.detector, self._obs, self.config = detector, obs, config
        self.latest: Optional[HardwareSnapshot] = None
        self.history: List[dict] = []
        self._history = history
        self._active: Dict[tuple, bool] = {}
        self._known: set = set()
        self._task: Optional[asyncio.Task] = None
        self.listeners: List[Callable[[str, dict], None]] = []

    def _flag(self, key: tuple, on: bool, event: str, data: dict, *, clear: Optional[bool] = None) -> None:
        was = self._active.get(key, False)
        if on and not was:
            self._active[key] = True
            self._obs.emit(event, data)
            for listener in self.listeners:
                listener(event, data)
        elif was and (clear if clear is not None else not on):
            self._active[key] = False
            self._obs.emit(event + ".cleared", data)

    def sample(self) -> HardwareSnapshot:
        snap = self.detector.snapshot()
        cfg = self.config
        seen = {g.uuid for g in snap.gpus}
        for uuid in self._known - seen:
            self._flag(("gone", uuid), True, "ai.gpu.unavailable", {"gpu": uuid, "error": snap.error})
        for gpu in snap.gpus:
            self._flag(("gone", gpu.uuid), False, "ai.gpu.unavailable", {"gpu": gpu.uuid})
            base = {"gpu": gpu.index, "name": gpu.name}
            frac = gpu.memory_fraction
            self._flag(("vram", gpu.uuid), frac >= cfg.vram_critical, "ai.gpu.vram_critical",
                       dict(base, fraction=round(frac, 3), free_mb=round(gpu.memory_free_mb)), clear=frac < cfg.vram_critical - 0.05)
            if gpu.utilization is not None:
                self._flag(("util", gpu.uuid), gpu.utilization >= cfg.gpu_saturated, "ai.gpu.saturated",
                           dict(base, utilization=gpu.utilization), clear=gpu.utilization < cfg.gpu_saturated - 0.1)
            if gpu.temperature_c is not None:
                self._flag(("temp", gpu.uuid), gpu.temperature_c >= cfg.temperature_limit_c, "ai.gpu.overheating",
                           dict(base, temperature_c=gpu.temperature_c), clear=gpu.temperature_c < cfg.temperature_limit_c - 5)
        self._known |= seen
        self.latest = snap
        self.history.append({"t": snap.taken_at, "gpus": [{"i": g.index, "used": round(g.memory_used_mb), "util": g.utilization,
                                                            "temp": g.temperature_c, "power": g.power_w} for g in snap.gpus]})
        del self.history[:-self._history]
        return snap

    def pressure(self) -> dict:
        """What POSEIDON needs to know: is any device under memory, load or thermal pressure right now?"""
        flags = [k for k, on in self._active.items() if on]
        return {"vram": any(k[0] == "vram" for k in flags), "saturated": any(k[0] == "util" for k in flags),
                "thermal": any(k[0] == "temp" for k in flags), "unavailable": any(k[0] == "gone" for k in flags)}

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.get_running_loop().run_in_executor(None, self.sample)
            except Exception as exc:
                logger.warning("hardware sample failed: %s", exc)
            await asyncio.sleep(self.config.monitor_interval_s)

    def start(self) -> None:
        if self._task is None and self.config.monitor_interval_s > 0:
            self._task = asyncio.ensure_future(self._loop())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except (asyncio.CancelledError, Exception):
                pass
            self._task = None
