"""GPU resource manager: placement against live memory, eviction, residency, queues, OOM recovery."""

import asyncio

import pytest

from jarvis_ai.contracts import InsufficientResources, RuntimeFailure
from jarvis_ai.security import LocalExecutionPolicy, endpoint_scope
from jarvis_ai.settings import AISettings
from jarvis_ai.contracts import ModelManifest, ModelUnavailable, OfflineViolation
from jarvis_core.errors import BudgetExceeded, PermissionDenied
from tests.ai.helpers import OPERATOR, FakeProvider, FakeSmi, gpu, kernel_parts, model
from tests.conftest import run


def setup(tmp_path, *rows, sizes=None, **ai):
    smi = FakeSmi(*(rows or [gpu(0, total=12000, used=0)]))
    parts = kernel_parts(tmp_path, smi, vram_reserve_mb=500, **ai)
    sizes = sizes or {"a": 5000, "b": 5000, "c": 5000}
    provider = FakeProvider(smi, memory=sizes)
    for model_id, mb in sizes.items():
        parts.registry.register(model(model_id, size_mb=mb), by=OPERATOR)
    return parts, provider, smi


def test_models_load_while_they_fit_and_the_least_recently_used_idle_one_is_evicted(tmp_path):
    async def main():
        parts, provider, smi = setup(tmp_path)
        m, get = parts.manager, parts.registry.get
        async with m.lease(get("a"), provider):
            assert get("a").status == "executing"
        async with m.lease(get("b"), provider):
            pass
        assert sorted(m.loaded()) == ["a", "b"] and get("a").status == "idle"
        assert get("a").memory["measuredMB"] == 5000, "the device's own reading replaces the estimate"

        async with m.lease(get("a"), provider):  # touch a, so b is now the older one
            pass
        plan = m.plan(get("c"))
        assert plan["fits"] is False and plan["theoretical"] is True and plan["short_mb"] == 3500
        async with m.lease(get("c"), provider):
            pass
        assert sorted(m.loaded()) == ["a", "c"] and get("b").status == "available"
        assert m.stats["evictions"] == 1 and ("unload", "b") in provider.calls

        snap = m.snapshot()
        assert snap["managed"] and snap["devices"][0]["usedMB"] == 10000 and snap["devices"][0]["budgetMB"] == 1500
    run(main())


def test_executing_pinned_and_freshly_loaded_models_are_not_evicted(tmp_path):
    async def main():
        parts, provider, smi = setup(tmp_path)
        m, get = parts.manager, parts.registry.get
        await m.ensure_loaded(get("a"), provider)
        await m.ensure_loaded(get("b"), provider)
        m.pin("a", True)
        async with m.lease(get("b"), provider):
            with pytest.raises(InsufficientResources, match="does not fit next to what is loaded"):
                await m.ensure_loaded(get("c"), provider)  # a is pinned, b is busy
            with pytest.raises(InsufficientResources):
                await m.unload("b")
        assert sorted(m.loaded()) == ["a", "b"] and get("c").status == "available"

        parts.registry.register(model("huge", size_mb=40000), by=OPERATOR)
        with pytest.raises(InsufficientResources, match="larger than any device"):
            await m.ensure_loaded(get("huge"), provider)
        assert sorted(m.loaded()) == ["a", "b"], "nothing is evicted for a model that could never fit"
    run(main())

    async def thrash():
        parts, provider, smi = setup(tmp_path / "t", min_residency_s=60)
        m, get = parts.manager, parts.registry.get
        await m.ensure_loaded(get("a"), provider)
        await m.ensure_loaded(get("b"), provider)
        with pytest.raises(InsufficientResources):
            await m.ensure_loaded(get("c"), provider)  # both were loaded seconds ago: no load/unload thrash
        assert provider.calls.count(("unload", "a")) == 0
    run(thrash())


def test_concurrent_loads_cannot_both_claim_the_same_free_memory(tmp_path):
    async def main():
        parts, provider, smi = setup(tmp_path, gpu(0, total=8000, used=0), sizes={"a": 5000, "b": 5000})
        provider.load_s = 0.05
        provider.smi = None  # the device does not show the memory until the load has finished
        m, get = parts.manager, parts.registry.get
        results = await asyncio.gather(m.ensure_loaded(get("a"), provider), m.ensure_loaded(get("b"), provider), return_exceptions=True)
        failed = [r for r in results if isinstance(r, Exception)]
        assert len(failed) == 1 and isinstance(failed[0], InsufficientResources) and len(m.loaded()) == 1
    run(main())


def test_a_model_is_split_over_two_gpus_only_for_backends_that_can(tmp_path):
    async def main():
        rows = (gpu(0, total=8000, used=0), gpu(1, total=8000, used=0))
        parts, provider, smi = setup(tmp_path, *rows, sizes={"big": 12000})
        assert parts.manager.plan(parts.registry.get("big"))["fits"] is False
        parts.registry.update("big", {"runtime": {"backend": "llama-cpp"}}, by=OPERATOR)
        plan = parts.manager.plan(parts.registry.get("big"))
        assert plan["fits"] and plan["devices"] == {0: 7500, 1: 4500} and plan["reason"] == "split across devices"
        parts.registry.update("big", {"runtime": {"deviceIds": ["1"]}}, by=OPERATOR)
        assert parts.manager.plan(parts.registry.get("big"))["fits"] is False
    run(main())


def test_requests_queue_by_priority_up_to_a_limit_and_are_refused_beyond_it(tmp_path):
    async def main():
        parts, provider, smi = setup(tmp_path, default_concurrency=1, max_queue=2)
        m, a = parts.manager, parts.registry.get("a")
        order, release = [], asyncio.Event()

        async def work(name, priority):
            async with m.lease(a, provider, priority=priority):
                order.append(name)
                await release.wait()

        first = asyncio.ensure_future(work("first", "normal"))
        await asyncio.sleep(0.01)
        low = asyncio.ensure_future(work("low", "low"))
        await asyncio.sleep(0.01)
        high = asyncio.ensure_future(work("high", "high"))
        await asyncio.sleep(0.01)
        with pytest.raises(BudgetExceeded, match="backpressure"):
            async with m.lease(a, provider):
                pass
        assert m.snapshot()["slots"][0]["queued"] == 2 and m.snapshot()["slots"][0]["active"] == 1
        release.set()
        await asyncio.gather(first, low, high)
        assert order == ["first", "high", "low"] and provider.calls.count(("load", "a")) == 1

        # A cancelled waiter leaves the queue and does not leak a slot.
        release.clear()
        holder = asyncio.ensure_future(work("holder", "normal"))
        await asyncio.sleep(0.01)
        waiter = asyncio.ensure_future(work("waiter", "normal"))
        await asyncio.sleep(0.01)
        waiter.cancel()
        release.set()
        await asyncio.gather(holder, waiter, return_exceptions=True)
        assert m.snapshot()["slots"][0]["active"] == 0 and m.snapshot()["slots"][0]["queued"] == 0
    run(main())


def test_out_of_memory_frees_idle_models_and_retries_once(tmp_path):
    async def main():
        parts, provider, smi = setup(tmp_path, sizes={"a": 3000, "b": 3000})
        m, get = parts.manager, parts.registry.get
        await m.ensure_loaded(get("a"), provider)
        provider.fail_loads = [RuntimeFailure("CUDA out of memory", oom=True)]
        slot = await m.ensure_loaded(get("b"), provider)
        assert slot.state == "loaded" and m.loaded() == ["b"], "the idle neighbour was unloaded before the retry"
        assert m.stats["oom"] == 1 and "ai.gpu.out_of_memory" in [t for t, _ in parts.events]

        provider.fail_loads = [RuntimeFailure("CUDA out of memory", oom=True), RuntimeFailure("CUDA out of memory", oom=True)]
        with pytest.raises(RuntimeFailure):
            await m.ensure_loaded(get("a"), provider)
        assert get("a").status == "failed" and "out of memory" in get("a").lifecycle["reason"]
    run(main())


def test_idle_and_pressure_sweeps_respect_residency(tmp_path):
    async def main():
        parts, provider, smi = setup(tmp_path, idle_unload_s=0.05, vram_critical=0.9)
        m, get = parts.manager, parts.registry.get
        parts.registry.update("b", {"configuration": {"residency": "pinned"}}, by=OPERATOR)
        await m.ensure_loaded(get("a"), provider)
        await m.ensure_loaded(get("b"), provider)
        assert await m.sweep() == []
        await asyncio.sleep(0.06)
        assert await m.sweep() == ["a"] and m.loaded() == ["b"], "the pinned model stays resident"

        m.pin("b", False)
        parts.manager.config  # idle limit not reached again yet; pressure alone triggers the eviction
        smi.rows = [gpu(0, total=12000, used=11500)]
        parts.monitor.sample()
        assert parts.monitor.pressure()["vram"] and await m.sweep() == ["b"]
    run(main())


def test_without_an_observable_gpu_only_count_and_concurrency_limits_apply(tmp_path):
    async def main():
        parts = kernel_parts(tmp_path, max_loaded_models=1)
        provider = FakeProvider()
        for name in ("a", "b"):
            parts.registry.register(model(name, size_mb=999999), by=OPERATOR)
        plan = parts.manager.plan(parts.registry.get("a"))
        assert plan["managed"] is False and plan["fits"] and "not managed" in plan["reason"]
        await parts.manager.ensure_loaded(parts.registry.get("a"), provider)
        await parts.manager.ensure_loaded(parts.registry.get("b"), provider)
        assert parts.manager.loaded() == ["b"] and parts.manager.snapshot()["managed"] is False
    run(main())


def test_local_execution_policy_fails_closed(tmp_path):
    resolver = {"localhost": ["127.0.0.1", "::1"], "gpu-box.lan": ["192.168.1.20"], "api.example.com": ["93.184.216.34"],
                "sneaky.localhost.example.com": ["93.184.216.34"]}.__getitem__
    assert endpoint_scope(None) == "in-process"
    assert endpoint_scope("http://localhost:8000/v1", resolver) == "loopback"
    assert endpoint_scope("http://127.0.0.1:11434") == "loopback" and endpoint_scope("http://[::1]:8080") == "loopback"
    assert endpoint_scope("http://gpu-box.lan:8000", resolver) == "private"
    assert endpoint_scope("https://sneaky.localhost.example.com/v1", resolver) == "external"
    assert endpoint_scope("https://nowhere.invalid", lambda host: (_ for _ in ()).throw(OSError("no such host"))) == "unresolvable"

    parts = kernel_parts(tmp_path)
    settings = AISettings(parts.db, parts.obs, is_admin=lambda p: p == OPERATOR)
    policy = LocalExecutionPolicy(parts.config.ai, settings, parts.obs, resolver=resolver)
    assert policy.check_endpoint("http://localhost:8000/v1") == "loopback"
    with pytest.raises(OfflineViolation, match="external access is disabled"):
        policy.check_endpoint("https://api.example.com/v1")
    with pytest.raises(OfflineViolation):
        policy.check_endpoint("http://gpu-box.lan:8000")

    with pytest.raises(PermissionDenied):
        settings.set("allow_external", True, by="zeus")
    settings.set("allow_external", True, by=OPERATOR)
    assert policy.check_endpoint("http://gpu-box.lan:8000") == "private"
    settings.set("offline_strict", True, by=OPERATOR)
    assert policy.allow_external is False, "offline-strict overrides the external switch"
    with pytest.raises(OfflineViolation, match="offline-strict"):
        policy.check_endpoint("http://gpu-box.lan:8000")
    assert policy.network_tool_allowed() is False
    assert [v["kind"] for v in policy.violations] == ["endpoint"] * 3
    assert [t for t, _ in parts.events].count("ai.security.blocked") == 3

    ok = ModelManifest.from_dict(dict(model("ok"), lifecycle={"status": "available"}))
    policy.check_model(ok)
    with pytest.raises(OfflineViolation, match="not a registered local model"):
        policy.check_model(ok, registered=False)
    for status in ("quarantined", "deprecated", "unavailable", "failed"):
        with pytest.raises(ModelUnavailable):
            policy.check_model(ModelManifest.from_dict(dict(model("m"), lifecycle={"status": status})))

    with pytest.raises(OfflineViolation):
        policy.check_download("https://huggingface.co/x/y.gguf", by=OPERATOR, is_admin=True)
    settings.set("offline_strict", False, by=OPERATOR)
    settings.set("allow_downloads", True, by=OPERATOR)
    settings.set("approved_sources", ["huggingface.co"], by=OPERATOR)
    assert policy.check_download("https://huggingface.co/x/y.gguf", by=OPERATOR, is_admin=True) == "huggingface.co"
    for bad in ("http://huggingface.co/x.gguf", "https://evil.example/x.gguf", "https://huggingface.co.evil.example/x.gguf"):
        with pytest.raises(OfflineViolation):
            policy.check_download(bad, by=OPERATOR, is_admin=True)
    with pytest.raises(PermissionDenied):
        policy.check_download("https://huggingface.co/x/y.gguf", by="artemis", is_admin=False)
    assert [h["version"] for h in settings.history("offline_strict")] == [2, 1]
