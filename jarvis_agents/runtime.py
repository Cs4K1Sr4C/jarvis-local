"""Composition root of the agentic runtime.

:class:`JarvisRuntime` builds every service once, wires them together and owns
their lifecycle. Nothing else constructs engines or registries, so there is
exactly one tool engine, one scheduler and one event bus per process — the
entry points (voice loop, CLI, control API) all go through this object.
"""

import asyncio
import logging
from typing import AsyncIterator, Optional

from jarvis_agents.agent import AgentFactory, AgentLifecycleManager, AgentRegistry
from jarvis_agents.context import ContextProvider, RecentTurnsContext
from jarvis_agents.control import ExecutionControl
from jarvis_agents.controller import MeshController
from jarvis_agents.llm import LLMClient, OllamaLLMClient
from jarvis_agents.loop import AgentLoop, LoopEvent, LoopPolicy
from jarvis_agents.mesh import AgentDelegationManager, AgentMeshManager
from jarvis_agents.tasks import TaskExecutionManager, TaskRepository
from jarvis_agents.templates import AgentRepository, AgentTemplate
from jarvis_agents.workflows import WorkflowExecutionEngine, WorkflowRepository
from jarvis_core.config import JarvisConfig, load_config
from jarvis_core.db import Database
from jarvis_core.errors import JarvisError
from jarvis_core.tracing import Observability, build_observability
from jarvis_mcp.manager import MCPServerManager
from jarvis_mcp.repository import MCPRepository
from jarvis_tools.builtin import register_builtin_tools
from jarvis_tools.engine import ToolExecutionEngine
from jarvis_tools.forge import DynamicToolFactory
from jarvis_tools.fusion import ResultFusionEngine
from jarvis_tools.permissions import ApprovalBroker, ToolPermissionManager
from jarvis_tools.registry import ToolRegistry
from jarvis_tools.repository import ToolRepository
from jarvis_tools.scheduler import ParallelExecutionScheduler

logger = logging.getLogger(__name__)

ASSISTANT = "jarvis"  # principal id of the root assistant
OPERATOR = "operator"  # principal id of the human supervising the system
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
        # user has installed, including every MCP server the operator enabled.
        # Human approval still gates side effects.
        assistant_caps = ["network", "browser", "mcp:*"] + (["tools.forge"] if tools.allow_agent_forging else [])
        if self.config.mesh.assistant_can_delegate:
            assistant_caps += ["delegate", "tasks.read"]
        self.permissions.grant(ASSISTANT, tools=["*"], capabilities=assistant_caps)
        # The human operator (CLI / dashboard). Only this principal is an
        # administrator: no agent, including the root assistant, can approve
        # its own requests.
        self.permissions.grant(OPERATOR, tools=["*"], capabilities=["network", "browser"], admin=True)

        llm_cfg = self.config.llm
        self.llm: LLMClient = llm or OllamaLLMClient(
            autostart=llm_cfg.autostart_ollama, timeout_s=llm_cfg.request_timeout_s,
            tool_protocol=llm_cfg.tool_protocol,
        )
        self.model = llm_cfg.model
        self.loop_runner = AgentLoop(self.llm, self.engine, self.obs)
        self.policy = LoopPolicy.from_config(self.config.loop, tools)
        self.memory = None
        if context is None and self.config.memory.enabled:
            context = self._build_memory()
            if self.config.memory.assistant_tools:
                assistant_caps += ["memory.read", "memory.write"]
                self.permissions.grant(ASSISTANT, tools=["*"], capabilities=assistant_caps)
        self.context: ContextProvider = context or RecentTurnsContext(self.config.memory.recent_turns)

        self.forge = DynamicToolFactory(
            self.engine, ToolRepository(self.db), self.approvals, self.obs, llm=self.llm, model=self.model,
            sandbox={"cpu_seconds": tools.sandbox_cpu_seconds, "memory_mb": tools.sandbox_memory_mb,
                     "timeout_s": tools.sandbox_timeout_s, "interpreter": tools.sandbox_python},
            max_depth=tools.max_composite_depth,
        )
        for fn in self.forge.agent_tools():
            self.registry.register(fn.tool_spec, fn)
        self.forge.load_published()

        mcp = self.config.mcp
        self.mcp = MCPServerManager(
            MCPRepository(self.db), self.engine, self.approvals, self.obs,
            allowed_commands=mcp.allowed_commands, connect_timeout_s=mcp.connect_timeout_s,
            call_timeout_s=mcp.call_timeout_s, health_interval_s=mcp.health_interval_s,
        )

        self._build_mesh(assistant_caps)

        self.event_loop: Optional[asyncio.AbstractEventLoop] = None
        self._turn_control: Optional[ExecutionControl] = None
        self._closed = False

    def _build_memory(self) -> ContextProvider:
        """Persistent memory as the conversation context (imported lazily: it needs numpy)."""
        from jarvis_memory import LLMSummarizer, MemoryManager, OllamaEmbedder
        from jarvis_memory.context import MemoryContext, memory_tools

        memory, llm = self.config.memory, self.config.llm
        summarizer = None
        if memory.summarizer == "llm":
            summarizer = LLMSummarizer(lambda prompt: self.llm.complete(prompt, model=self.model))
        embedder = OllamaEmbedder(llm.embed_model) if llm.embed_model else None
        self.memory = MemoryManager(memory, self.db, self.obs, embedder=embedder, summarizer=summarizer)
        for fn in memory_tools(self.memory):
            self.registry.register(fn.tool_spec, fn)
        return MemoryContext(self.memory)

    def _share_memory(self, agent) -> None:
        """Agents get their private scope by default; team templates also their group's shared scope."""
        if agent.template.memory == "shared" and agent.group:
            scope = f"shared:{agent.group}"
            self.memory.policy.grant(agent.id, read=[scope], write=[scope])

    def _retire_memory(self, agent) -> None:
        self.memory.policy.revoke(agent.id)
        if agent.ephemeral:
            # A one-task agent's private notes die with it; what it should
            # outlive it is what it returned or wrote to a shared scope.
            self.memory.forget(scope=f"agent:{agent.id}", principal=agent.id)

    def _build_mesh(self, assistant_caps: list) -> None:
        """Agents, tasks, delegation, workflows and the supervision controller."""
        mesh = self.config.mesh
        self.agents = AgentRegistry()
        self.lifecycle = AgentLifecycleManager(self.agents, self.permissions, self.obs)
        self.agent_templates = AgentRepository(self.db)
        self.agent_factory = AgentFactory(
            self.agent_templates, self.agents, self.lifecycle, self.permissions, self.obs,
            base_policy=self.policy, default_model=self.model, max_agents=mesh.max_agents,
        )
        if self.memory is not None:
            self.agent_factory.on_created(self._share_memory)
            self.lifecycle.on_terminated(self._retire_memory)
        self.tasks = TaskRepository(self.db, history=mesh.task_history)
        self.task_executor = TaskExecutionManager(self.tasks, self.agents, self.lifecycle, self.loop_runner, self.obs)
        self.delegation = AgentDelegationManager(self.agent_factory, self.agents, self.lifecycle, self.task_executor,
                                                 self.tasks, self.obs, mesh)
        self.mesh = AgentMeshManager(self.agents, self.agent_factory, self.lifecycle, self.task_executor, self.tasks,
                                     self.delegation, self.fusion, self.obs, operator=OPERATOR)
        for fn in self.mesh.agent_tools(delegate_timeout_s=self.policy.deadline_s):
            self.registry.register(fn.tool_spec, fn)
        # The voice assistant is the root of the hierarchy. Its grant was made
        # above; here it only gains an identity so its turns are tasks like any other.
        self.assistant = self.mesh.adopt_root(ASSISTANT, AgentTemplate(
            "assistant", "assistant", "The assistant the user talks to.", "",
            strategy=self.policy.strategy, tools=("*",), capabilities=tuple(assistant_caps),
            can_delegate=mesh.assistant_can_delegate, verify=self.policy.verify, builtin=True,
        ), name="Jarvis", policy=self.policy, model=self.model)
        self.workflows = WorkflowExecutionEngine(WorkflowRepository(self.db), self.engine, self.obs)
        self.workflows.mesh = self.mesh
        self.controller = MeshController(self.mesh, self.engine, self.workflows, self.obs, mcp=self.mcp)
        self.services["mesh"] = self.mesh

    # -- lifecycle --------------------------------------------------------
    async def start(self) -> None:
        """Bind to the running event loop (needed for cross-thread control)."""
        self.event_loop = asyncio.get_running_loop()
        for name, outcome in (await self.mcp.start()).items():
            logger.info("MCP server %s: %s", name, outcome)

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.stop_current_turn("shutting down")
        for task in self.tasks.active():
            task.control.stop("shutting down")
        for run in self.workflows.active():
            self.workflows.stop(run.id)
        pending = [t.runner for t in self.tasks.active() if t.runner] + [r.runner for r in self.workflows.active() if r.runner]
        if pending:
            await asyncio.wait(pending, timeout=5)
        await self.mcp.close()
        flush = getattr(self.context, "flush", None)
        if flush is not None:
            await flush()
        if self.memory is not None:
            self.memory.close()
        self.db.close()

    # -- conversation -----------------------------------------------------
    async def respond(self, user_text: str, *, thread_id: str = DEFAULT_THREAD,
                      policy: Optional[LoopPolicy] = None) -> AsyncIterator[LoopEvent]:
        """Answer one user turn, yielding loop events (text deltas, tool activity, final)."""
        if self.event_loop is None:
            await self.start()
        if self.assistant.current_task_id:
            raise JarvisError("the assistant is still answering the previous turn")
        with self.obs.span("turn", "turn", new_trace=True, agent_id=ASSISTANT, thread_id=thread_id, input=user_text):
            self.obs.emit("turn.start", {"thread_id": thread_id, "input": user_text})
            history = await self.context.build(thread_id, user_text, principal=ASSISTANT)
            # A turn is a task of the root agent: it shows up, and can be
            # stopped or suspended, exactly like delegated work.
            task = self.task_executor.create(self.assistant, user_text, history=history, policy=policy or self.policy)
            control = self._turn_control = task.control
            final: dict = {}
            try:
                async for event in self.task_executor.stream(task):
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
                    "thread_id": thread_id, "task_id": task.id, "stop_reason": final.get("stop_reason", "aborted"),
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
