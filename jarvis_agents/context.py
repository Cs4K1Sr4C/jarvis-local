"""Where an agent's conversational context comes from.

The runtime asks a :class:`ContextProvider` for the messages that precede the
user's new turn and tells it what happened afterwards. The default keeps the
last few exchanges verbatim (what JARVIS always did); the memory subsystem
supplies a provider that adds summaries and retrieved memories instead.
"""

from typing import Optional, Protocol


class ContextProvider(Protocol):
    async def build(self, thread_id: str, user_text: str, *, principal: str) -> list:
        """Messages to place before the new user turn."""

    async def record(self, thread_id: str, user_text: str, assistant_text: str, *,
                     principal: str, results: Optional[list] = None) -> None:
        """Persist a finished exchange (and the tool results it produced)."""

    def clear(self, thread_id: str) -> None:
        """Forget a thread."""


class RecentTurnsContext:
    """Keeps the last ``max_turns`` user/assistant exchanges per thread, in memory."""

    def __init__(self, max_turns: int = 3):
        self.max_turns = max_turns
        self._threads: dict = {}

    async def build(self, thread_id: str, user_text: str, *, principal: str) -> list:
        return list(self._threads.get(thread_id, []))

    async def record(self, thread_id: str, user_text: str, assistant_text: str, *,
                     principal: str, results: Optional[list] = None) -> None:
        history = self._threads.setdefault(thread_id, [])
        history.append({"role": "user", "content": user_text})
        history.append({"role": "assistant", "content": assistant_text})
        del history[: max(0, len(history) - self.max_turns * 2)]

    def clear(self, thread_id: str) -> None:
        self._threads.pop(thread_id, None)

    def history(self, thread_id: str) -> list:
        return self._threads.setdefault(thread_id, [])
