"""Execution control handle shared by a loop and whoever supervises it.

``stop`` cancels: the loop raises at its next checkpoint and in-flight tool
calls are cancelled through the scheduler. ``suspend`` is cooperative: the
loop parks at its next checkpoint — between model turns, never in the middle
of a tool call, so no side effect is left half-done — and keeps its message
state in memory until ``resume``.

All mutators are safe to call from another thread (the control API).
"""

import asyncio
from typing import Callable, Optional

from jarvis_core.errors import Cancelled


class ExecutionControl:
    def __init__(self, loop: Optional[asyncio.AbstractEventLoop] = None, on_state: Optional[Callable[[str], None]] = None):
        self._loop = loop or asyncio.get_running_loop()
        self.cancel_event = asyncio.Event()
        self._resume_event = asyncio.Event()
        self._resume_event.set()
        self._parked = asyncio.Event()
        self._on_state = on_state
        self.stop_reason: Optional[str] = None

    def _call(self, fn: Callable[[], None]) -> None:
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self._loop:
            fn()
        else:
            self._loop.call_soon_threadsafe(fn)

    # -- supervisor side --------------------------------------------------
    def stop(self, reason: str = "stopped by operator") -> None:
        def apply() -> None:
            self.stop_reason = self.stop_reason or reason
            self.cancel_event.set()
            self._resume_event.set()  # a suspended loop must wake up to observe the stop

        self._call(apply)

    def suspend(self) -> None:
        self._call(self._resume_event.clear)

    def resume(self) -> None:
        self._call(self._resume_event.set)

    @property
    def stopped(self) -> bool:
        return self.cancel_event.is_set()

    @property
    def suspend_requested(self) -> bool:
        return not self._resume_event.is_set()

    @property
    def parked(self) -> bool:
        """True while the loop is actually paused at a checkpoint."""
        return self._parked.is_set()

    async def wait_parked(self, timeout: Optional[float] = None) -> bool:
        try:
            await asyncio.wait_for(self._parked.wait(), timeout)
            return True
        except asyncio.TimeoutError:
            return False

    # -- loop side --------------------------------------------------------
    async def checkpoint(self) -> None:
        """Called by the loop at safe points; parks while suspended, raises when stopped."""
        if self.cancel_event.is_set():
            raise Cancelled(self.stop_reason or "stopped")
        if not self._resume_event.is_set():
            self._parked.set()
            if self._on_state:
                self._on_state("suspended")
            try:
                await self._resume_event.wait()
            finally:
                self._parked.clear()
            if self.cancel_event.is_set():
                raise Cancelled(self.stop_reason or "stopped")
            if self._on_state:
                self._on_state("running")
