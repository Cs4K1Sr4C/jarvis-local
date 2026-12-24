"""GPU resource manager and model lifecycle: which model is resident on which device, and who may run now.

Rules it enforces:

* a model is loaded only if its planned memory fits what the device reports
  free **now**, minus a reserve and minus loads still in flight;
* when it does not fit, idle models are unloaded least-recently-used first —
  but not pinned ones and not ones loaded moments ago (no load/unload thrash);
* each model has a concurrency limit and a bounded, priority-ordered queue;
  a full queue is refused immediately (backpressure) instead of piling up;
* after an out-of-memory failure the model's concurrency is halved and idle
  neighbours are unloaded before one retry.

Planned memory is an estimate until the runtime or the device tells us what
the model really took; from then on the measured figure is used. On a
machine where no GPU can be observed only the count and concurrency limits
apply — the manager does not pretend to know about memory it cannot see.
"""

import asyncio
import heapq
import itertools
import logging
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from jarvis_ai.contracts import InsufficientResources, ModelManifest, RuntimeFailure
from jarvis_core.errors import BudgetExceeded, NotFound

logger = logging.getLogger(__name__)
PRIORITIES = {"critical": 0, "high": 1, "normal": 2, "low": 3, "background": 4}
SPLITTABLE = ("llama-cpp", "vllm", "transformers", "ollama")  # backends that can spread one model over several GPUs


@dataclass
class Slot:
    model_id: str
    provider: object
    devices: Dict[int, float]  # device index → MB planned on it
    plan_mb: float
    loaded_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    active: int = 0
    limit: int = 1
    pinned: bool = False
    measured_mb: Optional[float] = None
    uses: int = 0
    waiters: list = field(default_factory=list)  # heap of (priority, seq, future)
    state: str = "loading"
    external: bool = False  # held by a runtime we cannot unload from: evicting it would free nothing

    def to_dict(self) -> dict:
        return {"model": self.model_id, "devices": {str(k): round(v) for k, v in self.devices.items()}, "planMB": round(self.plan_mb),
                "measuredMB": self.measured_mb, "loadedAt": self.loaded_at, "lastUsed": self.last_used, "active": self.active,
                "limit": self.limit, "queued": len(self.waiters), "pinned": self.pinned, "uses": self.uses, "state": self.state, "external": self.external}


class GPUResourceManager:
    def __init__(self, registry, monitor, profiler, config, obs):
        self.registry, self.monitor, self.profiler, self.config, self._obs = registry, monitor, profiler, config, obs
        self._slots: Dict[str, Slot] = {}
        self._locks: Dict[str, asyncio.Lock] = {}
        self._placing = asyncio.Lock()
        self._seq = itertools.count()
        self._sweeper: Optional[asyncio.Task] = None
        self.stats = {"loads": 0, "unloads": 0, "evictions": 0, "oom": 0, "rejected": 0, "queued": 0, "load_failures": 0}

    # -- placement -------------------------------------------------------
    def _committed(self, device: int, *, exclude: Optional[str] = None) -> float:
        """Memory promised to loads that the device does not show as used yet."""
        return sum(s.devices.get(device, 0.0) for s in self._slots.values() if s.state == "loading" and s.model_id != exclude)

    def _free(self, gpu, *, exclude: Optional[str] = None) -> float:
        return gpu.memory_free_mb - self.config.vram_reserve_mb - self._committed(gpu.index, exclude=exclude)

    def plan(self, manifest: ModelManifest, *, context: Optional[int] = None) -> dict:
        """Where ``manifest`` would go right now, without changing anything."""
        snap = self.monitor.latest or self.monitor.sample()
        estimate = self.profiler.estimate(manifest, context=context, concurrency=1)
        need = estimate["planMB"]
        if not snap.gpus:
            return {"managed": False, "needMB": need, "devices": {}, "fits": True, "estimate": estimate,
                    "reason": "no GPU is observable; memory is not managed"}
        allowed = [str(d) for d in manifest.runtime.get("deviceIds") or []]
        gpus = [g for g in snap.gpus if not allowed or str(g.index) in allowed or g.uuid in allowed]
        if not gpus:
            return {"managed": True, "needMB": need, "devices": {}, "fits": False, "estimate": estimate,
                    "reason": f"none of the configured devices {allowed} is present"}
        best = max(gpus, key=lambda g: self._free(g))
        if need <= self._free(best):
            return {"managed": True, "needMB": need, "devices": {best.index: need}, "fits": True, "estimate": estimate, "reason": ""}
        if len(gpus) > 1 and manifest.backend in SPLITTABLE and need <= sum(max(0.0, self._free(g)) for g in gpus):
            share, left = {}, need
            for gpu in sorted(gpus, key=lambda g: -self._free(g)):
                take = min(left, max(0.0, self._free(gpu)))
                if take > 0:
                    share[gpu.index], left = take, left - take
            return {"managed": True, "needMB": need, "devices": share, "fits": True, "estimate": estimate, "reason": "split across devices"}
        theoretical = any(need <= g.memory_total_mb - self.config.vram_reserve_mb for g in gpus)
        return {"managed": True, "needMB": need, "devices": {best.index: need}, "fits": False, "estimate": estimate,
                "short_mb": round(need - self._free(best)), "theoretical": theoretical,
                "reason": ("does not fit next to what is loaded" if theoretical else "larger than any device, even when empty")}

    def _evictable(self, device: Optional[int] = None) -> List[Slot]:
        now = time.time()
        slots = [s for s in self._slots.values() if s.state == "loaded" and s.active == 0 and not s.waiters and not s.pinned and not s.external
                 and now - s.loaded_at >= self.config.min_residency_s and (device is None or device in s.devices or not s.devices)]
        return sorted(slots, key=lambda s: s.last_used)

    async def _make_room(self, manifest: ModelManifest, plan: dict) -> dict:
        """Unload idle models until ``manifest`` fits, or give up."""
        while not plan["fits"] and plan.get("theoretical", True) and plan["managed"]:
            device = next(iter(plan["devices"]), None)
            victims = self._evictable(device)
            if not victims:
                break
            await self._unload(victims[0], reason=f"evicted to make room for {manifest.id}")
            self.stats["evictions"] += 1
            await self._resample()
            plan = self.plan(manifest)
        while len([s for s in self._slots.values() if s.model_id != manifest.id and not s.external]) >= self.config.max_loaded_models:
            victims = self._evictable()
            if not victims:
                raise InsufficientResources(f"{self.config.max_loaded_models} models are loaded and none of them is idle")
            await self._unload(victims[0], reason=f"evicted: model limit, making room for {manifest.id}")
            self.stats["evictions"] += 1
        return plan

    async def _resample(self) -> None:
        await asyncio.get_running_loop().run_in_executor(None, self.monitor.sample)

    # -- loading and unloading -------------------------------------------
    def _limit(self, manifest: ModelManifest) -> int:
        return max(1, int(manifest.configuration.get("maxConcurrency") or self.config.default_concurrency))

    async def ensure_loaded(self, manifest: ModelManifest, provider) -> Slot:
        async with self._locks.setdefault(manifest.id, asyncio.Lock()):
            slot = self._slots.get(manifest.id)
            if slot and slot.state == "loaded":
                return slot
            for attempt in (1, 2):
                try:
                    return await self._load(manifest, provider)
                except RuntimeFailure as exc:
                    if not exc.oom or attempt == 2:
                        raise
                    await self._recover_oom(manifest.id)  # free what is idle, then try once more
                    self.registry.transition(manifest.id, "available", reason="retrying after out-of-memory")

    async def _load(self, manifest: ModelManifest, provider) -> Slot:
        held = bool(getattr(provider, "holds_models", False))  # the runtime process owns the memory, loaded or not
        resident = held
        if not held and hasattr(provider, "is_resident"):
            resident = await provider.is_resident(manifest)  # e.g. still in memory from an earlier session
        async with self._placing:  # one placement decision at a time, so two loads cannot both claim the same free memory
            await self._resample()
            plan = ({"fits": True, "devices": {}, "needMB": 0} if resident
                    else await self._make_room(manifest, self.plan(manifest)))
            if not plan["fits"]:
                self.stats["rejected"] += 1
                raise InsufficientResources(f"{manifest.id} needs about {plan['needMB']} MB: {plan['reason']}")
            slot = Slot(manifest.id, provider, dict(plan["devices"]), plan["needMB"], limit=self._limit(manifest),
                        pinned=manifest.configuration.get("residency") == "pinned", external=held)
            self._slots[manifest.id] = slot
            before = {g.index: g.memory_used_mb for g in (self.monitor.latest.gpus if self.monitor.latest else [])}
        self.registry.transition(manifest.id, "loading")
        started = time.monotonic()
        try:
            runtime = await asyncio.wait_for(provider.load_model(manifest), self.config.load_timeout_s)
        except Exception as exc:
            self._slots.pop(manifest.id, None)
            self.stats["load_failures"] += 1
            oom = isinstance(exc, RuntimeFailure) and exc.oom
            message = "timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc)
            self.registry.transition(manifest.id, "failed", reason=f"load failed: {message}")
            self._obs.emit("ai.model.load_failed", {"model": manifest.id, "error": message, "oom": oom})
            if oom and slot.devices:
                # Out of memory although the devices report more free memory than the plan needed: the free memory is not
                # contiguous (fragmentation), or another process took it between the plan and the load.
                await self._resample()
                gpus = [g for g in (self.monitor.latest.gpus if self.monitor.latest else []) if g.index in slot.devices]
                free = sum(g.memory_free_mb for g in gpus)
                if gpus and free >= plan["needMB"] * 1.1:
                    self.stats["fragmentation"] = self.stats.get("fragmentation", 0) + 1
                    self._obs.emit("ai.gpu.fragmentation_suspected", {"model": manifest.id, "needMB": round(plan["needMB"]),
                                                                      "freeMB": round(free), "devices": list(slot.devices)})
            if isinstance(exc, RuntimeFailure):
                raise
            raise RuntimeFailure(f"loading {manifest.id} failed: {message}", oom=oom) from exc
        await self._resample()
        measured = runtime.memory_mb
        if measured is None and before and slot.devices and self.monitor.latest:
            delta = sum(max(0.0, g.memory_used_mb - before.get(g.index, g.memory_used_mb))
                        for g in self.monitor.latest.gpus if g.index in slot.devices)
            measured = delta if delta > 16 else None  # a runtime that was already serving the model shows no change
        if measured:
            slot.measured_mb = round(measured)
            self.registry.record_memory(manifest.id, measured)
        slot.state, slot.loaded_at = "loaded", time.time()
        self.stats["loads"] += 1
        self.registry.transition(manifest.id, "loaded")
        self._obs.emit("ai.model.loaded", {"model": manifest.id, "devices": list(slot.devices), "planMB": round(slot.plan_mb),
                                          "measuredMB": slot.measured_mb, "ms": round((time.monotonic() - started) * 1000)})
        return slot

    async def _unload(self, slot: Slot, *, reason: str) -> None:
        if slot.active:
            raise InsufficientResources(f"{slot.model_id} is executing {slot.active} request(s)")
        slot.state = "unloading"
        self.registry.transition(slot.model_id, "unloading", reason=reason)
        try:
            await asyncio.wait_for(slot.provider.unload_model(self.registry.get(slot.model_id)), 60)
            self.registry.transition(slot.model_id, "available", reason=reason)
        except Exception as exc:
            self.registry.transition(slot.model_id, "failed", reason=f"unload failed: {exc}")
        finally:
            self._slots.pop(slot.model_id, None)
            self.stats["unloads"] += 1
            self._obs.emit("ai.model.unloaded", {"model": slot.model_id, "reason": reason})

    async def unload(self, model_id: str, *, reason: str = "requested", force: bool = False) -> None:
        slot = self._slots.get(self.registry.resolve(model_id))
        if slot is None:
            raise NotFound(f"model '{model_id}' is not loaded")
        if slot.active and not force:
            raise InsufficientResources(f"{slot.model_id} is executing {slot.active} request(s); it will not be unloaded under them")
        slot.active = 0
        await self._unload(slot, reason=reason)

    def pin(self, model_id: str, pinned: bool) -> None:
        slot = self._slots.get(self.registry.resolve(model_id))
        if slot:
            slot.pinned = pinned

    async def _recover_oom(self, model_id: str) -> None:
        self.stats["oom"] += 1
        self._obs.emit("ai.gpu.out_of_memory", {"model": model_id})
        slot = self._slots.get(model_id)
        if slot:
            slot.limit = max(1, slot.limit // 2)
        for victim in [s for s in self._evictable() if s.model_id != model_id]:
            await self._unload(victim, reason=f"freed after out-of-memory in {model_id}")
            self.stats["evictions"] += 1
        await self._resample()

    async def report_oom(self, model_id: str) -> None:
        """Called by the gateway when a request failed with out-of-memory."""
        await self._recover_oom(self.registry.resolve(model_id))

    # -- execution -------------------------------------------------------
    def _effective_limit(self, slot: Slot) -> int:
        return 1 if self.monitor.pressure()["vram"] else slot.limit  # under memory pressure, no parallel KV caches

    def _wake(self, slot: Slot) -> None:
        while slot.waiters and slot.active < self._effective_limit(slot):
            _, _, future = heapq.heappop(slot.waiters)
            if not future.done():
                slot.active += 1
                future.set_result(None)

    @asynccontextmanager
    async def lease(self, manifest: ModelManifest, provider, *, priority: str = "normal"):
        """Hold an execution slot on ``manifest`` (loading it first if needed) for the duration of the block."""
        slot = await self.ensure_loaded(manifest, provider)
        if slot.active >= self._effective_limit(slot) or slot.waiters:
            if len(slot.waiters) >= self.config.max_queue:
                self.stats["rejected"] += 1
                raise BudgetExceeded(f"backpressure: {len(slot.waiters)} requests are already queued for {manifest.id}")
            future = asyncio.get_running_loop().create_future()
            entry = (PRIORITIES.get(priority, 2), next(self._seq), future)
            heapq.heappush(slot.waiters, entry)
            self.stats["queued"] += 1
            try:
                await future
            except asyncio.CancelledError:
                if future.done() and not future.cancelled():
                    slot.active -= 1  # we were handed the slot just as we were cancelled
                    self._wake(slot)
                else:
                    slot.waiters[:] = [w for w in slot.waiters if w is not entry]
                    heapq.heapify(slot.waiters)
                raise
        else:
            slot.active += 1
        slot.uses += 1
        if slot.active == 1:
            self.registry.transition(manifest.id, "executing")
        try:
            yield slot
        finally:
            slot.active = max(0, slot.active - 1)
            slot.last_used = time.time()
            self._wake(slot)
            if slot.active == 0 and slot.state == "loaded" and manifest.id in self._slots:
                self.registry.transition(manifest.id, "idle")

    # -- housekeeping ----------------------------------------------------
    async def sweep(self) -> List[str]:
        """Unload what has been idle too long, and — under memory pressure — the least recently used idle model."""
        now, unloaded = time.time(), []
        for slot in self._evictable():
            residency = self.registry.get(slot.model_id).configuration.get("residency", "auto")
            idle_for = now - slot.last_used
            if residency == "ephemeral" or (self.config.idle_unload_s > 0 and idle_for >= self.config.idle_unload_s):
                await self._unload(slot, reason=f"idle for {round(idle_for)} s")
                unloaded.append(slot.model_id)
        if self.monitor.pressure()["vram"]:
            victims = self._evictable()
            if victims:
                await self._unload(victims[0], reason="memory pressure")
                self.stats["evictions"] += 1
                unloaded.append(victims[0].model_id)
        return unloaded

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(max(1.0, min(30.0, self.config.monitor_interval_s * 2)))
            try:
                await self.sweep()
            except Exception as exc:
                logger.warning("resource sweep failed: %s", exc)

    def start(self) -> None:
        if self._sweeper is None and self.config.monitor_interval_s > 0:
            self._sweeper = asyncio.ensure_future(self._sweep_loop())

    async def close(self) -> None:
        if self._sweeper:
            self._sweeper.cancel()
            try:
                await self._sweeper
            except (asyncio.CancelledError, Exception):
                pass
            self._sweeper = None
        for slot in list(self._slots.values()):
            slot.active = 0
            try:
                await self._unload(slot, reason="shutting down")
            except Exception as exc:
                logger.debug("unload at shutdown failed: %s", exc)

    def loaded(self) -> List[str]:
        return [s.model_id for s in self._slots.values() if s.state == "loaded"]

    def snapshot(self) -> dict:
        snap = self.monitor.latest
        devices = []
        for gpu in (snap.gpus if snap else []):
            planned = sum(s.devices.get(gpu.index, 0.0) for s in self._slots.values())
            devices.append({"device": gpu.index, "name": gpu.name, "totalMB": round(gpu.memory_total_mb), "usedMB": round(gpu.memory_used_mb),
                            "freeMB": round(gpu.memory_free_mb), "reserveMB": self.config.vram_reserve_mb, "plannedMB": round(planned),
                            "budgetMB": round(max(0.0, self._free(gpu))), "models": [s.model_id for s in self._slots.values() if gpu.index in s.devices]})
        return {"managed": bool(devices), "devices": devices, "slots": [s.to_dict() for s in self._slots.values()],
                "stats": dict(self.stats), "pressure": self.monitor.pressure(),
                "limits": {"maxLoadedModels": self.config.max_loaded_models, "maxQueue": self.config.max_queue,
                           "idleUnloadS": self.config.idle_unload_s, "minResidencyS": self.config.min_residency_s}}
