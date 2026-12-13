"""Shared helpers for the memory tests."""

from tests.conftest import run  # noqa: F401


async def converse(manager, thread_id, turns, **kwargs):
    for user, assistant in turns:
        await manager.add_turn(thread_id, "user", user, **kwargs)
        await manager.add_turn(thread_id, "assistant", assistant, **kwargs)
