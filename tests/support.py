"""Test doubles for the things that cannot run in CI: a language model."""

import asyncio
from typing import Callable, Optional, Union

from jarvis_agents.llm import LLMChunk
from jarvis_core.tracing import Observability
from jarvis_tools.engine import ToolExecutionEngine
from jarvis_tools.permissions import ApprovalBroker, ToolPermissionManager
from jarvis_tools.registry import ToolRegistry
from jarvis_tools.scheduler import ParallelExecutionScheduler


class ScriptedLLM:
    """An ``LLMClient`` that replays scripted turns.

    Each turn is a string (streamed in small pieces, like a real model), a
    list of ``(tool_name, args)`` tool calls, or a callable receiving the
    messages and returning either. ``calls`` records what the loop sent.
    """

    def __init__(self, turns: list, *, protocol: str = "native", delay: float = 0.0):
        self.turns = list(turns)
        self.protocol = protocol
        self.delay = delay
        self.calls: list = []

    async def tool_protocol(self, model: str) -> str:
        return self.protocol

    async def chat(self, messages, *, model, tools=None, protocol="none", options=None):
        self.calls.append({"messages": [dict(m) for m in messages], "tools": [t["function"]["name"] for t in tools or []],
                           "protocol": protocol})
        if not self.turns:
            raise AssertionError("ScriptedLLM ran out of turns")
        turn: Union[str, list, Callable] = self.turns.pop(0)
        if callable(turn):
            turn = turn(messages)
        if self.delay:
            await asyncio.sleep(self.delay)
        if isinstance(turn, str):
            for start in range(0, len(turn), 7):
                yield LLMChunk(text=turn[start : start + 7])
                await asyncio.sleep(0)
            yield LLMChunk(done=True)
        else:
            calls = [{"id": f"c{len(self.calls)}_{i}", "name": name, "args": args} for i, (name, args) in enumerate(turn)]
            yield LLMChunk(tool_calls=calls, done=True)

    async def complete(self, prompt: str, *, model: str, system: Optional[str] = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return "".join([c.text async for c in self.chat(messages, model=model)])


def build_engine(obs: Optional[Observability] = None, *, mode: str = "auto", concurrency: int = 4, **kwargs):
    """A fully wired engine with an empty registry and a wildcard grant for ``tester``."""
    obs = obs or Observability()
    registry = ToolRegistry()
    permissions = ToolPermissionManager()
    permissions.grant("tester", tools=["*"], capabilities=["network", "browser"], admin=True)
    approvals = ApprovalBroker(obs, mode=mode, timeout_s=2.0)
    engine = ToolExecutionEngine(registry, permissions, approvals, obs,
                                 scheduler=ParallelExecutionScheduler(concurrency), retry_backoff_s=0.01, **kwargs)
    return engine


class RoutedLLM(ScriptedLLM):
    """An ``LLMClient`` whose reply is computed from the conversation.

    ``route(messages, tools)`` returns a string or a list of ``(tool, args)``.
    Needed where several agents talk to the model concurrently and a fixed
    script would be consumed in a nondeterministic order.
    """

    def __init__(self, route: Callable, *, protocol: str = "native", delay: float = 0.0):
        super().__init__([], protocol=protocol, delay=delay)
        self.route = route

    async def chat(self, messages, *, model, tools=None, protocol="none", options=None):
        names = [t["function"]["name"] for t in tools or []]
        self.turns = [self.route(messages, names)]
        async for chunk in super().chat(messages, model=model, tools=tools, protocol=protocol, options=options):
            yield chunk


def goal_of(messages) -> str:
    """The task an agent was given: its first user message."""
    return next(m["content"] for m in messages if m["role"] == "user")


def tool_outputs(messages) -> list:
    return [m["content"] for m in messages if m["role"] == "tool"]
