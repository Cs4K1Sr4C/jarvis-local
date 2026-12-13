"""Composition root of the agentic runtime.

:class:`JarvisRuntime` builds every service once, wires them together and owns
their lifecycle. Nothing else constructs engines or registries, so there is
exactly one tool engine, one scheduler and one event bus per process — the
entry points (voice loop, CLI, control API) all go through this object.
"""

import asyncio
import logging
from typing import AsyncIterator, Optional

from jarvis_agents.context import ContextProvider, RecentTurnsContext
from jarvis_agents.control import ExecutionControl
from jarvis_agents.llm import LLMClient, OllamaLLMClient
from jarvis_agents.loop import AgentLoop, LoopEvent, LoopPolicy
from jarvis_core.config import JarvisConfig, load_config
from jarvis_core.db import Database
from jarvis_core.tracing import Observability, build_observability
from jarvis_tools.builtin import register_builtin_tools
from jarvis_tools.engine import ToolExecutionEngine
from jarvis_tools.fusion import ResultFusionEngine
from jarvis_tools.permissions import ApprovalBroker, ToolPermissionManager
from jarvis_tools.registry import ToolRegistry
from jarvis_tools.scheduler import ParallelExecutionScheduler

logger = logging.getLogger(__name__)

ASSISTANT = "jarvis"  # principal id of the root assistant
DEFAULT_THREAD = "main"


class JarvisRuntime:
    def __init__(
        self,
        config: Optional[JarvisConfig] = None,
        *,
        llm: Optional[LLMClient] = None,
        db: Optional[Database] = None,
        context: Optional[ContextProvider] = None,
    ):
        self.config = config or load_config()
        self.db = db or Database(self.config.database_path)
        self.obs: Observability = build_observability(self.config.observability, self.db)

        tools = self.config.tools
        self.registry = ToolRegistry()
        self.permissions = ToolPermissionManager()
        self.approvals = ApprovalBroker(self.obs, mode=tools.approval_mode, timeout_s=tools.approval_timeout_s)
        self.scheduler = ParallelExecutionScheduler(tools.max_concurrency)
        self.services: dict = {"tools_config": tools, "runtime": self}
        self.engine = ToolExecutionEngine(
            self.registry, self.permissions, self.approvals, self.obs,
            scheduler=self.scheduler, default_timeout_s=tools.default_timeout_s,
            default_retries=tools.default_retries, retry_backoff_s=tools.retry_backoff_s,
            services=self.services,
        )
        self.fusion = ResultFusionEngine()
        register_builtin_tools(self.registry)
        # The root assistant acts for the local user: it may use every tool the
        # user has installed. Human approval still gates side effects.
        self.permissions.grant(ASSISTANT, tools=["*"], capabilities=["network", "browser"], admin=True)

        llm_cfg = self.config.llm
        self.llm: LLMClient = llm or OllamaLLMClient(
            autostart=llm_cfg.autostart_ollama, timeout_s=llm_cfg.request_timeout_s,
            tool_protocol=llm_cfg.tool_protocol,
        )
        self.model = llm_cfg.model
        self.loop_runner = AgentLoop(self.llm, self.engine, self.obs)
        self.policy = LoopPolicy.from_config(self.config.loop, tools)
        self.context: ContextProvider = context or RecentTurnsContext(self.config.memory.recent_turns)

        self.event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._turn_control: Optional[ExecutionControl] = None
        self._closed = False

    # -- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        """Bind to the running event loop (needed for cross-thread control)."""
        self.event_loop = asyncio.get_running_loop()

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_current_turn("shutting down")
        self.db.close()

    # -- conversation -----------------------------------------------------
    async def respond(self, user_text: str, *, thread_id: str = DEFAULT_THREAD,
                      policy: Optional[LoopPolicy] = None) -> AsyncIterator[LoopEvent]:
        """Answer one user turn, yielding loop events (text deltas, tool activity, final)."""
        if self.event_loop is None:
            await self.start()
        control = ExecutionControl()
        self._turn_control = control
        with self.obs.span("turn", "turn", new_trace=True, agent_id=ASSISTANT, thread_id=thread_id, input=user_text):
            self.obs.emit("turn.start", {"thread_id": thread_id, "input": user_text})
            messages = await self.context.build(thread_id, user_text, principal=ASSISTANT)
            messages.append({"role": "user", "content": user_text})
            final: dict = {}
            try:
                async for event in self.loop_runner.run(
                    messages, principal=ASSISTANT, model=self.model, policy=policy or self.policy, control=control,
                ):
                    if event.type == "final":
                        final = event.data
                    yield event
            finally:
                if self._turn_control is control:
                    self._turn_control = None
                if final.get("text"):
                    await self.context.record(thread_id, user_text, final["text"], principal=ASSISTANT,
                                              results=final.get("results"))
                self.obs.emit("turn.end", {
                    "thread_id": thread_id, "stop_reason": final.get("stop_reason", "aborted"),
                    "tokens": final.get("tokens"), "tool_calls": final.get("tool_calls"),
                    "duration_ms": final.get("duration_ms"),
                })

    def stop_current_turn(self, reason: str = "interrupted") -> bool:
        """Cancel the turn in progress (barge-in, shutdown). Safe from any thread."""
        control = self._turn_control
        if control is None:
            return False
        control.stop(reason)
        return True


_runtime: Optional[JarvisRuntime] = None


def get_runtime() -> JarvisRuntime:
    """The process-wide runtime, created on first use."""
    global _runtime
    if _runtime is None:
        _runtime = JarvisRuntime()
    return _runtime


def set_runtime(runtime: Optional[JarvisRuntime]) -> None:
    global _runtime
    _runtime = runtime
