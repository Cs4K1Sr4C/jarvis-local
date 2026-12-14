"""Authorisation for tool use: grants, delegation and human approval.

The model is default-deny. A *principal* (an agent id) may call a tool only if
it holds a grant whose tool patterns match the tool name **and** whose
capabilities cover everything the tool declares it needs.

Delegated agents get a *derived* grant that keeps a pointer to the parent's.
Authorisation walks that chain and requires every ancestor to allow the call
too, so a child can never do more than its parent — even if the parent's
grant is narrowed after the child was created — and nothing is inherited
implicitly: the delegating agent must name what it passes down.
"""

import asyncio
import fnmatch
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Iterable, Optional

from jarvis_core.errors import PermissionDenied
from jarvis_core.ids import new_id
from jarvis_core.tracing import Observability
from jarvis_tools.contracts import ToolCall, ToolSpec


@dataclass(frozen=True)
class Grant:
    principal: str
    tools: frozenset = frozenset()
    capabilities: frozenset = frozenset()
    deny: frozenset = frozenset()
    parent: Optional[str] = None
    # Principals with this flag may approve calls and manage tools/MCP servers.
    admin: bool = False

    def matches(self, tool_name: str) -> bool:
        if any(fnmatch.fnmatchcase(tool_name, p) for p in self.deny):
            return False
        return any(fnmatch.fnmatchcase(tool_name, p) for p in self.tools)

    def to_dict(self) -> dict:
        return {
            "principal": self.principal, "tools": sorted(self.tools),
            "capabilities": sorted(self.capabilities), "deny": sorted(self.deny),
            "parent": self.parent, "admin": self.admin,
        }


class ToolPermissionManager:
    def __init__(self):
        self._lock = threading.RLock()
        self._grants: dict = {}

    def grant(
        self,
        principal: str,
        *,
        tools: Iterable[str] = (),
        capabilities: Iterable[str] = (),
        deny: Iterable[str] = (),
        admin: bool = False,
    ) -> Grant:
        """Create or replace a root grant (administrative operation)."""
        g = Grant(principal, frozenset(tools), frozenset(capabilities), frozenset(deny), None, admin)
        with self._lock:
            self._grants[principal] = g
        return g

    def derive(
        self,
        parent: str,
        child: str,
        *,
        tools: Iterable[str] = (),
        capabilities: Iterable[str] = (),
    ) -> Grant:
        """Grant ``child`` a subset of what ``parent`` holds.

        Capabilities the parent lacks are rejected outright; tool patterns are
        additionally re-checked against the whole ancestor chain on every call.
        Admin rights are never delegated.
        """
        with self._lock:
            parent_grant = self._grants.get(parent)
            if parent_grant is None:
                raise PermissionDenied(f"'{parent}' holds no grant and cannot delegate")
            requested = frozenset(capabilities)
            missing = self.missing_capabilities(parent, requested)
            if missing:
                raise PermissionDenied(
                    f"'{parent}' cannot delegate capabilities it does not hold: {sorted(missing)}"
                )
            g = Grant(child, frozenset(tools), requested, frozenset(), parent, False)
            self._grants[child] = g
            return g

    def revoke(self, principal: str) -> None:
        """Remove a grant and every grant derived from it."""
        with self._lock:
            doomed = [principal]
            while doomed:
                current = doomed.pop()
                self._grants.pop(current, None)
                doomed.extend(p for p, g in self._grants.items() if g.parent == current)

    def get(self, principal: str) -> Optional[Grant]:
        with self._lock:
            return self._grants.get(principal)

    def _chain(self, principal: str) -> list:
        chain, seen = [], set()
        current: Optional[str] = principal
        while current is not None:
            if current in seen:
                raise PermissionDenied(f"grant chain of '{principal}' is cyclic")
            seen.add(current)
            g = self._grants.get(current)
            if g is None:
                # A missing link (revoked ancestor) invalidates everything below it.
                raise PermissionDenied(f"'{current}' holds no grant")
            chain.append(g)
            current = g.parent
        return chain

    def missing_capabilities(self, principal: str, required: Iterable[str]) -> set:
        """Capabilities in ``required`` that ``principal`` does not effectively hold.

        Every grant in the chain must cover a capability, either literally or
        through a glob it holds (``mcp:*`` covers ``mcp:files``). An
        administrator root covers everything.
        """
        with self._lock:
            chain = self._chain(principal)
        missing = set()
        for capability in required:
            for g in chain:
                if g.admin and g.parent is None:
                    continue
                if not any(fnmatch.fnmatchcase(capability, held) for held in g.capabilities):
                    missing.add(capability)
                    break
        return missing

    def effective_capabilities(self, principal: str) -> frozenset:
        """Capability patterns common to the whole grant chain (for display)."""
        with self._lock:
            chain = self._chain(principal)
        caps = chain[0].capabilities
        for g in chain[1:]:
            if g.admin and g.parent is None:
                continue
            caps = caps & g.capabilities
        return caps

    def is_admin(self, principal: str) -> bool:
        g = self.get(principal)
        return bool(g and g.admin and g.parent is None)

    def check(self, principal: str, spec: ToolSpec) -> None:
        """Raise :class:`PermissionDenied` unless ``principal`` may call ``spec``."""
        with self._lock:
            chain = self._chain(principal)
        for g in chain:
            if not g.matches(spec.name):
                who = "it" if g.principal == principal else f"its ancestor '{g.principal}'"
                raise PermissionDenied(f"'{principal}' may not call '{spec.name}' ({who} holds no matching grant)")
        missing = self.missing_capabilities(principal, spec.capabilities)
        if missing:
            raise PermissionDenied(
                f"'{principal}' lacks capabilities {sorted(missing)} required by '{spec.name}'"
            )
        if not spec.enabled:
            raise PermissionDenied(f"tool '{spec.name}' is disabled")

    def allowed(self, principal: str, spec: ToolSpec) -> bool:
        try:
            self.check(principal, spec)
            return True
        except PermissionDenied:
            return False

    def snapshot(self) -> list:
        with self._lock:
            return [g.to_dict() for g in self._grants.values()]


@dataclass
class ApprovalRequest:
    id: str
    principal: str
    action: str  # "tool.call", "tool.publish", "mcp.enable", …
    summary: str
    detail: dict
    created: float = field(default_factory=time.time)
    status: str = "pending"  # pending | approved | denied | expired
    resolved_by: Optional[str] = None
    reason: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "id": self.id, "principal": self.principal, "action": self.action,
            "summary": self.summary, "detail": self.detail, "created": self.created,
            "status": self.status, "resolved_by": self.resolved_by, "reason": self.reason,
        }


class ApprovalBroker:
    """Human-in-the-loop gate.

    Whether a tool call needs approval follows ``approval_mode`` unless the
    spec pins ``requires_approval``. A request waits until an *approver*
    answers: the operations dashboard, or an interactive callback installed by
    the CLI. With no approver attached the request is denied immediately —
    hanging a voice assistant for two minutes on a prompt nobody can see would
    be worse than a clear refusal.
    """

    def __init__(self, obs: Observability, *, mode: str = "auto_readonly", timeout_s: float = 120.0):
        self._obs = obs
        self.mode = mode
        self.timeout_s = timeout_s
        self._lock = threading.Lock()
        self._pending: dict = {}
        self._waiters: dict = {}
        self._history: list = []
        self._remembered: set = set()
        self._interactive: Optional[Callable[[ApprovalRequest], Optional[bool]]] = None
        self._approver_count = 0
        self._prompt_tasks: set = set()

    # -- policy -----------------------------------------------------------
    def needs_approval(self, spec: ToolSpec) -> bool:
        if spec.requires_approval is not None:
            return spec.requires_approval
        if self.mode == "auto":
            return False
        if self.mode == "ask":
            return spec.side_effects != "none"
        return spec.side_effects in ("write", "external")

    # -- approvers --------------------------------------------------------
    def attach_approver(self) -> Callable[[], None]:
        """Declare that something (the dashboard) is able to resolve requests."""
        with self._lock:
            self._approver_count += 1

        def detach() -> None:
            with self._lock:
                self._approver_count = max(0, self._approver_count - 1)

        return detach

    def set_interactive(self, callback: Optional[Callable[[ApprovalRequest], Optional[bool]]]) -> None:
        """Install a blocking prompt (run in a worker thread) for CLI sessions."""
        self._interactive = callback

    @property
    def has_approver(self) -> bool:
        return self._interactive is not None or self._approver_count > 0

    # -- requests ---------------------------------------------------------
    async def request(self, principal: str, action: str, summary: str, detail: dict, *, remember_key: Optional[str] = None) -> ApprovalRequest:
        req = ApprovalRequest(new_id("appr"), principal, action, summary, self._obs.redactor.redact(detail))
        if remember_key and (principal, remember_key) in self._remembered:
            req.status, req.resolved_by, req.reason = "approved", "remembered", "approved earlier this session"
            return req
        if not self.has_approver:
            req.status, req.reason = "denied", "approval required but no approver is attached"
            self._finish(req)
            return req

        loop = asyncio.get_running_loop()
        future: asyncio.Future = loop.create_future()
        with self._lock:
            self._pending[req.id] = req
            self._waiters[req.id] = (loop, future, remember_key)
        self._obs.emit("approval.requested", req.to_dict())

        if self._interactive is not None:
            task = asyncio.ensure_future(self._ask_interactive(req))
            self._prompt_tasks.add(task)  # keep a reference so the prompt is not collected
            task.add_done_callback(self._prompt_tasks.discard)
        try:
            await asyncio.wait_for(future, timeout=self.timeout_s)
        except asyncio.TimeoutError:
            self.resolve(req.id, False, by="timeout", reason=f"no answer within {self.timeout_s:.0f}s", _status="expired")
        except asyncio.CancelledError:
            self.resolve(req.id, False, by="system", reason="execution was cancelled")
            raise
        return req

    async def _ask_interactive(self, req: ApprovalRequest) -> None:
        try:
            answer = await asyncio.to_thread(self._interactive, req)
        except Exception as exc:  # a failing prompt must not leave the call hanging
            answer, reason = False, f"prompt failed: {exc}"
        else:
            reason = None
        if answer is not None:
            self.resolve(req.id, bool(answer), by="operator", reason=reason)

    def resolve(self, request_id: str, approved: bool, *, by: str = "operator", reason: Optional[str] = None,
                remember: bool = False, _status: Optional[str] = None) -> bool:
        """Answer a pending request. Returns False if it was already resolved."""
        with self._lock:
            req = self._pending.pop(request_id, None)
            waiter = self._waiters.pop(request_id, None)
        if req is None:
            return False
        req.status = _status or ("approved" if approved else "denied")
        req.resolved_by, req.reason = by, reason
        if waiter is not None:
            loop, future, remember_key = waiter
            if approved and remember and remember_key:
                self._remembered.add((req.principal, remember_key))
            loop.call_soon_threadsafe(lambda: future.done() or future.set_result(approved))
        self._finish(req)
        return True

    def _finish(self, req: ApprovalRequest) -> None:
        with self._lock:
            self._history.append(req)
            del self._history[:-200]
        self._obs.emit("approval.resolved", req.to_dict())

    def pending(self) -> list:
        with self._lock:
            return [r.to_dict() for r in self._pending.values()]

    def history(self, limit: int = 50) -> list:
        with self._lock:
            return [r.to_dict() for r in self._history[-limit:]]

    async def approve_tool_call(self, principal: str, spec: ToolSpec, call: ToolCall) -> ApprovalRequest:
        return await self.request(
            principal,
            "tool.call",
            f"{principal} wants to run {spec.name}",
            {"tool": spec.name, "args": call.args, "side_effects": spec.side_effects, "call_id": call.id},
            remember_key=f"tool:{spec.name}",
        )
