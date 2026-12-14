"""Hardware detection, profiling and monitoring — driven by recorded nvidia-smi output, no GPU needed."""

from jarvis_ai.contracts import ModelManifest
from jarvis_ai.hardware import HardwareDetector, HardwareMonitor, HardwareProfiler, parse_nvidia_smi
from jarvis_core.config import build_config
from jarvis_core.tracing import build_observability
from tests.ai.helpers import FakeSmi, detector, gpu, model


def test_nvidia_smi_output_becomes_gpus_with_capabilities():
    snap = detector(FakeSmi(gpu(0), gpu(1, total=8192, used=8000, name="NVIDIA GeForce GTX 1660", cc="7.5"))).snapshot()
    assert snap.source == "nvidia-smi" and snap.cuda == {"available": True, "version": "12.6", "driver": "560.94", "source": "driver"}
    first, second = snap.gpus
    assert (first.name, first.memory_total_mb, first.memory_free_mb, first.utilization) == ("NVIDIA GeForce RTX 4090", 24000, 23000, 0.10)
    assert first.temperature_c == 50 and first.power_w == 80.5 and first.pci_bus == "00000000:01:00.0"
    assert first.capabilities() == {"tensorCores": True, "precisions": ["fp32", "fp16", "int8", "bf16", "fp8"], "computeCapability": 8.9}
    assert second.capabilities()["tensorCores"] is False, "GTX 16xx reports compute capability 7.5 but has no tensor cores"
    assert snap.cpu["cores"] and snap.gpu(1) is second and snap.gpu("GPU-0000") is first


def test_unsupported_fields_and_missing_tools_are_not_guessed():
    rows = "0, GPU-a, Tesla T4, 15360, 100, [N/A], [Not Supported], [N/A], [N/A], [N/A], [N/A], 535.1, 0000:00:1e.0, 7.5"
    (card,) = parse_nvidia_smi(rows)
    assert card.memory_free_mb == 15260 and card.utilization is None and card.temperature_c is None and card.power_w is None

    none = HardwareDetector(probes=[]).snapshot()
    assert none.gpus == [] and none.source == "none" and none.cuda["available"] is False

    broken = FakeSmi(gpu(0))
    broken.fail = True
    snap = detector(broken).snapshot()
    assert snap.gpus == [] and "Unknown Error" in snap.error


def test_memory_estimate_counts_kv_cache_and_overhead_not_just_weights():
    profiler = HardwareProfiler()
    manifest = ModelManifest.from_dict(model("m", size_mb=4800, backend="llama-cpp", memory={"weightsMB": 4800},
                                             configuration={"maxContextLength": 8192},
                                             compatibility={"layers": 32, "kvHeads": 8, "headDim": 128}))
    estimate = profiler.estimate(manifest)
    # K and V, fp16: 2 × 32 layers × 8 heads × 128 dims × 2 bytes × 8192 tokens = 1024 MB
    assert (estimate["weightsMB"], estimate["kvCacheMB"], estimate["overheadMB"], estimate["totalMB"]) == (4800, 1024, 300, 6124)
    assert estimate["estimated"] is True
    assert profiler.estimate(manifest, context=32768, concurrency=2)["kvCacheMB"] == 8192

    (card,) = parse_nvidia_smi(gpu(0, total=8192, used=3000))
    fit = profiler.fit(manifest, card, reserve_mb=512)
    assert fit["theoretical"] is True and fit["runtime"] is False, "fits an empty 8 GB card, not next to 3 GB already in use"
    assert fit["maxPracticalContext"] == int((8192 - 512 - 4800 - 300) / (1024 / 8192))

    # A measurement, once there is one, overrides a smaller estimate.
    measured = ModelManifest.from_dict(model("n", size_mb=1000, memory={"weightsMB": 1000, "overheadMB": 0, "measuredMB": 2500}))
    assert profiler.estimate(measured)["planMB"] == 2500

    profile = profiler.profile(card, reserve_mb=512)
    assert profile["tier"] == "entry" and profile["estimated"] and "llm" in profile["suitedTo"] and "video" not in profile["suitedTo"]


def test_monitor_raises_each_threshold_event_once_and_clears_with_hysteresis():
    smi = FakeSmi(gpu(0, total=10000, used=1000))
    config = build_config({"home": "/tmp/x", "ai": {"vram_critical": 0.9, "temperature_limit_c": 80, "gpu_saturated": 0.95}})
    obs = build_observability(config.observability, None)
    events = []
    obs.bus.subscribe(lambda e: events.append(e.type), types=("ai",))
    monitor = HardwareMonitor(detector(smi), obs, config.ai)

    monitor.sample()
    assert events == [] and monitor.pressure() == {"vram": False, "saturated": False, "thermal": False, "unavailable": False}

    smi.rows = [gpu(0, total=10000, used=9300, util=99, temp=85)]
    monitor.sample()
    monitor.sample()
    assert events == ["ai.gpu.vram_critical", "ai.gpu.saturated", "ai.gpu.overheating"], "one event per crossing, not per sample"
    assert monitor.pressure()["vram"] and monitor.pressure()["thermal"]

    smi.rows = [gpu(0, total=10000, used=8800, util=90, temp=78)]  # below the limits but inside the hysteresis band
    monitor.sample()
    assert len(events) == 3
    smi.rows = [gpu(0, total=10000, used=5000, util=20, temp=60)]
    monitor.sample()
    assert events[3:] == ["ai.gpu.vram_critical.cleared", "ai.gpu.saturated.cleared", "ai.gpu.overheating.cleared"]

    smi.rows = []
    monitor.sample()
    assert events[-1] == "ai.gpu.unavailable" and monitor.pressure()["unavailable"]
    assert len(monitor.history) == 6
