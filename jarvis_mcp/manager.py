"""MCP server lifecycle, discovery and health.

:class:`MCPServerManager` owns the definitions (through :class:`MCPRepository`)
and the live connections. :class:`MCPToolRegistry` maps what a connected
server offers onto the shared tool registry, so MCP tools are scheduled,
authorised, approved, timed out and traced by the same engine as every other
tool — there is no second execution path for them.

Access is explicit: an MCP tool is registered as ``mcp__<server>__<tool>``
and requires the capability ``mcp:<server>``. An agent that was not granted
that capability cannot see or call the server's tools.
"""

import asyncio
import fnmatch
import os
import re
import sys
import time
from typing import Any, Optional

from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError, ToolExecutionError
from jarvis_core.schema import check_schema, validate
from jarvis_core.tracing import Observability
from jarvis_mcp.client import MCPClient
from jarvis_mcp.protocol import MCPError
from jarvis_mcp.repository import MCPRepository
from jarvis_mcp.transport import _ENV_REF, HttpTransport, StdioTransport
from jarvis_tools.contracts import ToolSpec
from jarvis_tools.engine import ToolContext, ToolExecutionEngine
from jarvis_tools.permissions import ApprovalBroker

DEFINITION_SCHEMA = {
    "type": "object",
    "required": ["name", "transport"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,31}$"},
        "description": {"type": "string", "maxLength": 400, "default": ""},
        "transport": {"enum": ["stdio", "http"]},
        "command": {"type": "string"},
        "args": {"type": "array", "items": {"type": "string"}, "default": []},
        "env": {"type": "object", "additionalProperties": {"type": "string"}, "default": {}},
        "cwd": {"type": "string"},
        "url": {"type": "string"},
        "headers": {"type": "object", "additionalProperties": {"type": "string"}, "default": {}},
        "tools_allow": {"type": "array", "items": {"type": "string"}, "default": ["*"]},
        "tools_deny": {"type": "array", "items": {"type": "string"}, "default": []},
        "call_timeout_s": {"type": "number", "minimum": 0.5, "maximum": 600},
        "trust_read_only_hints": {"type": "boolean", "default": True},
    },
}

GROUP_SCHEMA = {
    "type": "object",
    "required": ["name", "servers"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{1,31}$"},
        "description": {"type": "string", "default": ""},
        "servers": {"type": "array", "items": {"type": "string"}, "minItems": 1},
        "tools": {"type": "array", "items": {"type": "string"}, "default": ["*"]},
    },
}

_SECRET_KEY = re.compile(r"(?i)authorization|api[-_]?key|token|secret|password|cookie")
_SAFE = re.compile(r"[^A-Za-z0-9_]")


def tool_name(server: str, tool: str) -> str:
    return f"mcp__{server}__{_SAFE.sub('_', tool)}"


class MCPToolRegistry:
    """Projects a connected server's tools into the shared :class:`ToolRegistry`."""

    def __init__(self, engine: ToolExecutionEngine, obs: Observability):
        self.engine = engine
        self.obs = obs
        self._by_server: dict = {}

    def sync(self, server: str, definition: dict, client: MCPClient, tools: list, default_timeout_s: float) -> list:
        """Register ``tools`` of ``server`` (replacing its previous set); return the registered names."""
        registry = self.engine.registry
        fresh = {}
        for remote in tools:
            name = remote.get("name")
            if not isinstance(name, str) or not name:
                continue
            if not any(fnmatch.fnmatchcase(name, p) for p in definition["tools_allow"]) or \
                    any(fnmatch.fnmatchcase(name, p) for p in definition["tools_deny"]):
                continue
            schema = remote.get("inputSchema") if isinstance(remote.get("inputSchema"), dict) else {"type": "object"}
            try:
                check_schema(schema)
            except SchemaValidationError as exc:
                self.obs.emit("mcp.tool_skipped", {"server": server, "tool": name, "reason": str(exc)})
                continue
            if "ctx" in (schema.get("properties") or {}):
                self.obs.emit("mcp.tool_skipped", {"server": server, "tool": name, "reason": "uses reserved argument 'ctx'"})
                continue
            annotations = remote.get("annotations") or {}
            # A server's own "read only" claim is a hint from an external party:
            # it is honoured only if the definition says this server is trusted.
            read_only = bool(annotations.get("readOnlyHint")) and definition["trust_read_only_hints"]
            spec = ToolSpec(
                name=tool_name(server, name),
                description=f"[{server}] " + str(remote.get("description") or name)[:900],
                input_schema=schema,
                side_effects="read" if read_only else "external",
                capabilities={f"mcp:{server}"},
                timeout_s=float(definition.get("call_timeout_s") or default_timeout_s),
                idempotent=read_only or bool(annotations.get("idempotentHint")),
                source="mcp",
                tags=(server,),
            )
            fresh[spec.name] = (spec, self._executor(server, name, client, spec.timeout_s))
        for stale in set(self._by_server.get(server, ())) - set(fresh):
            registry.unregister(stale)
        for spec, executor in fresh.values():
            registry.register(spec, executor, replace=True)
        self._by_server[server] = sorted(fresh)
        return self._by_server[server]

    def _executor(self, server: str, remote_name: str, client: MCPClient, timeout_s: float):
        obs = self.obs

        async def execute(ctx: ToolContext, **arguments: Any) -> Any:
            with obs.span(f"mcp:{server}/{remote_name}", "mcp", server=server, tool=remote_name) as scope:
                try:
                    return await client.call_tool(remote_name, arguments, timeout_s=timeout_s)
                except MCPError as exc:
                    scope.fail(str(exc))
                    raise ToolExecutionError(f"{server}: {exc}", retryable=exc.retryable) from exc

        return execute

    def remove(self, server: str) -> None:
        for name in self._by_server.pop(server, ()):
            self.engine.registry.unregister(name)

    def tools_of(self, server: str) -> list:
        return list(self._by_server.get(server, ()))


class _Connection:
    def __init__(self, client: MCPClient):
        self.client = client
        self.state = "connecting"  # connecting | healthy | unhealthy
        self.connected_at = time.time()
        self.last_ok: Optional[float] = None
        self.last_error: Optional[str] = None
        self.latency_ms: Optional[float] = None
        self.failures = 0
        self.resources: list = []


class MCPServerManager:
    def __init__(
        self,
        repository: MCPRepository,
        engine: ToolExecutionEngine,
        approvals: ApprovalBroker,
        obs: Observability,
        *,
        allowed_commands: tuple = ("python", "python3", "node", "npx", "uvx", "docker"),
        connect_timeout_s: float = 15.0,
        call_timeout_s: float = 30.0,
        health_interval_s: float = 30.0,
    ):
        self.repository = repository
        self.engine = engine
        self.approvals = approvals
        self.obs = obs
        self.allowed_commands = tuple(allowed_commands)
        self.connect_timeout_s = connect_timeout_s
        self.call_timeout_s = call_timeout_s
        self.health_interval_s = health_interval_s
        self.tools = MCPToolRegistry(engine, obs)
        self._connections: dict = {}
        self._locks: dict = {}
        self._monitor: Optional[asyncio.Task] = None
        self._refreshes: set = set()

    # -- definitions ------------------------------------------------------
    def normalise(self, definition: dict) -> dict:
        definition = validate(definition, DEFINITION_SCHEMA, path="definition")
        if definition["transport"] == "stdio":
            command = definition.get("command")
            if not command:
                raise SchemaValidationError("definition.command: required for stdio servers")
            base = os.path.basename(command).lower()
            base = base[:-4] if base.endswith(".exe") else base
            if base not in self.allowed_commands and os.path.abspath(command) != os.path.abspath(sys.executable):
                raise SchemaValidationError(
                    f"definition.command: '{base}' is not an allowed MCP launcher {sorted(self.allowed_commands)}"
                )
            if definition.get("url"):
                raise SchemaValidationError("definition.url: not used by stdio servers")
        else:
            url = definition.get("url") or ""
            if not url.startswith(("https://", "http://127.0.0.1", "http://localhost", "http://[::1]")):
                raise SchemaValidationError("definition.url: must be https (plain http only for localhost)")
            if definition.get("command"):
                raise SchemaValidationError("definition.command: not used by http servers")
        for section in ("env", "headers"):
            for key, value in definition[section].items():
                if _SECRET_KEY.search(key) and not _ENV_REF.search(value):
                    # Definitions are stored and shown to reviewers; a credential
                    # must be a reference to the environment, not the value.
                    raise SchemaValidationError(
                        f"definition.{section}.{key}: secrets must be referenced as ${{env:VARIABLE}}"
                    )
        return definition

    def create(self, definition: dict, *, created_by: str) -> dict:
        """Store a new server definition (or a new version). It starts disabled.

        A definition written by the operator is approved as created; one
        proposed by an agent stays unapproved until a human enables it.
        """
        definition = self.normalise(definition)
        approved_by = created_by if self.engine.permissions.is_admin(created_by) else None
        was_enabled = False
        try:
            was_enabled = self.repository.get(definition["name"])["enabled"]
        except NotFound:
            pass
        record = self.repository.add_version(definition, created_by=created_by, approved_by=approved_by)
        if was_enabled and approved_by is None:
            self.repository.set_enabled(definition["name"], False)  # an unapproved edit must not stay live
        self.obs.emit("mcp.defined", {"server": record["name"], "version": record["version"], "created_by": created_by,
                                      "approved": approved_by is not None})
        return self.describe(record["name"])

    async def update(self, definition: dict, *, by: str) -> dict:
        """Create a new version and, if the server was running and the edit is approved, reconnect."""
        was_enabled = self.repository.get(definition["name"])["enabled"]
        description = self.create(definition, created_by=by)
        if definition["name"] in self._connections:
            await self._disconnect(definition["name"])
        if was_enabled and description["approved"]:
            await self.enable(definition["name"], by=by)
        return self.describe(definition["name"])

    async def delete(self, name: str, *, by: str) -> None:
        if not self.engine.permissions.is_admin(by):
            raise PermissionDenied("only the operator may delete an MCP server")
        await self._disconnect(name)
        self.repository.delete(name)
        self.obs.emit("mcp.deleted", {"server": name, "by": by})

    # -- lifecycle --------------------------------------------------------
    def _lock(self, name: str) -> asyncio.Lock:
        return self._locks.setdefault(name, asyncio.Lock())

    def _transport(self, definition: dict):
        if definition["transport"] == "stdio":
            return StdioTransport(definition["command"], definition["args"], definition["env"], definition.get("cwd"))
        return HttpTransport(definition["url"], definition["headers"],
                             float(definition.get("call_timeout_s") or self.call_timeout_s))

    async def _open(self, definition: dict, on_changed=None) -> MCPClient:
        client = MCPClient(self._transport(definition), request_timeout_s=self.call_timeout_s, on_tools_changed=on_changed)
        try:
            await client.connect(self.connect_timeout_s)
        except BaseException:
            await client.close()
            raise
        return client

    async def enable(self, name: str, *, by: str) -> dict:
        """Connect a server and register its tools. Unapproved definitions need a human decision first."""
        async with self._lock(name):
            record = self.repository.get(name)
            if record["approved_by"] is None:
                if self.engine.permissions.is_admin(by):
                    self.repository.approve(name, record["version"], by)
                else:
                    decision = await self.approvals.request(
                        by, "mcp.enable", f"{by} wants to enable MCP server '{name}'",
                        {"definition": record["definition"]},
                    )
                    if decision.status != "approved":
                        raise PermissionDenied(f"enabling MCP server '{name}' was not approved: {decision.reason or decision.status}")
                    self.repository.approve(name, record["version"], decision.resolved_by or "operator")
            await self._connect(name, record["definition"])
            self.repository.set_enabled(name, True)
        return self.describe(name)

    async def _connect(self, name: str, definition: dict) -> None:
        await self._disconnect(name)
        with self.obs.span(f"mcp-connect:{name}", "mcp", server=name, transport=definition["transport"]) as scope:
            started = time.perf_counter()
            try:
                client = await self._open(definition, on_changed=lambda: self._schedule_refresh(name))
                connection = _Connection(client)
                remote_tools = await client.list_tools()
                connection.resources = await client.list_resources()
            except (MCPError, asyncio.TimeoutError, OSError) as exc:
                scope.fail(str(exc))
                self.obs.emit("mcp.connect_failed", {"server": name, "error": str(exc)})
                raise MCPError(f"cannot connect to MCP server '{name}': {exc}") from exc
            connection.latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            connection.state, connection.last_ok = "healthy", time.time()
            self._connections[name] = connection
            registered = self.tools.sync(name, definition, client, remote_tools, self.call_timeout_s)
            scope.set(tools=len(registered), server_info=client.server_info)
            self.obs.emit("mcp.connected", {"server": name, "tools": registered, "protocol": client.protocol_version,
                                            "server_info": client.server_info, "latency_ms": connection.latency_ms})

    async def _disconnect(self, name: str) -> None:
        connection = self._connections.pop(name, None)
        self.tools.remove(name)
        if connection is not None:
            await connection.client.close()
            self.obs.emit("mcp.disconnected", {"server": name})

    async def disable(self, name: str, *, by: str) -> dict:
        async with self._lock(name):
            self.repository.get(name)
            await self._disconnect(name)
            self.repository.set_enabled(name, False)
            self.obs.emit("mcp.disabled", {"server": name, "by": by})
        return self.describe(name)

    async def restart(self, name: str) -> dict:
        async with self._lock(name):
            record = self.repository.get(name)
            if not record["enabled"]:
                raise ToolExecutionError(f"MCP server '{name}' is disabled")
            await self._connect(name, record["definition"])
        return self.describe(name)

    def _schedule_refresh(self, name: str) -> None:
        task = asyncio.ensure_future(self.refresh(name))
        self._refreshes.add(task)
        task.add_done_callback(self._refreshes.discard)

    async def refresh(self, name: str) -> list:
        """Re-read the server's tool list (after ``tools/list_changed`` or on demand)."""
        async with self._lock(name):
            connection = self._connections.get(name)
            if connection is None:
                raise NotFound(f"MCP server '{name}' is not connected")
            definition = self.repository.get(name)["definition"]
            remote = await connection.client.list_tools()
            registered = self.tools.sync(name, definition, connection.client, remote, self.call_timeout_s)
            self.obs.emit("mcp.refreshed", {"server": name, "tools": registered})
            return registered

    async def test(self, definition_or_name, *, by: str) -> dict:
        """Connect to a server without registering anything and report what it offers.

        Launching an unreviewed stdio command is itself a privileged act, so
        only the operator may test a definition that is not yet approved.
        """
        if isinstance(definition_or_name, str):
            record = self.repository.get(definition_or_name)
            definition, approved = record["definition"], record["approved_by"] is not None
        else:
            definition, approved = self.normalise(definition_or_name), False
        if not approved and not self.engine.permissions.is_admin(by):
            raise PermissionDenied("only the operator may test an MCP server that has not been approved")
        report = {"server": definition["name"], "ok": False, "tools": [], "resources": []}
        started = time.perf_counter()
        client = None
        try:
            client = await self._open(definition)
            report["connect_ms"] = round((time.perf_counter() - started) * 1000.0, 1)
            report["protocol"], report["server_info"] = client.protocol_version, client.server_info
            report["tools"] = [{"name": t.get("name"), "description": (t.get("description") or "")[:200],
                                "read_only": bool((t.get("annotations") or {}).get("readOnlyHint"))}
                               for t in await client.list_tools()]
            report["resources"] = [r.get("uri") for r in await client.list_resources()]
            ping_started = time.perf_counter()
            await client.ping()
            report["ping_ms"] = round((time.perf_counter() - ping_started) * 1000.0, 1)
            report["ok"] = True
        except (MCPError, asyncio.TimeoutError, OSError) as exc:
            report["error"] = str(exc)
        finally:
            if client is not None:
                await client.close()
        self.obs.emit("mcp.tested", {"server": definition["name"], "ok": report["ok"], "error": report.get("error")})
        return report

    async def read_resource(self, name: str, uri: str) -> list:
        connection = self._connections.get(name)
        if connection is None:
            raise NotFound(f"MCP server '{name}' is not connected")
        return await connection.client.read_resource(uri)

    # -- health -----------------------------------------------------------
    async def check_health(self, name: str) -> str:
        """Ping one server; reconnect it if the connection is gone. Returns its state."""
        connection = self._connections.get(name)
        if connection is None:
            return "disconnected"
        previous = connection.state
        try:
            started = time.perf_counter()
            await connection.client.ping()
            connection.latency_ms = round((time.perf_counter() - started) * 1000.0, 1)
            connection.state, connection.last_ok, connection.failures, connection.last_error = "healthy", time.time(), 0, None
        except MCPError as exc:
            connection.state, connection.last_error = "unhealthy", str(exc)
            connection.failures += 1
            if not connection.client.connected:
                try:
                    async with self._lock(name):
                        await self._connect(name, self.repository.get(name)["definition"])
                    return "healthy"
                except (MCPError, NotFound) as reconnect_error:
                    # Keep the record so status shows the outage; its tools are withdrawn.
                    failed = _Connection(connection.client)
                    failed.state, failed.last_error, failed.failures = "unhealthy", str(reconnect_error), connection.failures
                    self._connections[name] = failed
        state = self._connections[name].state if name in self._connections else "disconnected"
        if state != previous:
            self.obs.emit("mcp.health", {"server": name, "state": state, "error": connection.last_error})
        return state

    async def _monitor_loop(self) -> None:
        while True:
            await asyncio.sleep(self.health_interval_s)
            for name in list(self._connections):
                try:
                    await self.check_health(name)
                except Exception as exc:  # the monitor must outlive any single failure
                    self.obs.emit("mcp.health", {"server": name, "state": "unhealthy", "error": str(exc)})

    async def start(self) -> dict:
        """Connect every enabled server and start health monitoring. Failures are reported, not raised."""
        outcome = {}
        for record in self.repository.list():
            if not record["enabled"] or record["approved_by"] is None:
                continue
            try:
                async with self._lock(record["name"]):
                    await self._connect(record["name"], record["definition"])
                outcome[record["name"]] = "healthy"
            except MCPError as exc:
                outcome[record["name"]] = f"error: {exc}"
        if self._monitor is None:
            self._monitor = asyncio.ensure_future(self._monitor_loop())
        return outcome

    async def close(self) -> None:
        if self._monitor is not None:
            self._monitor.cancel()
            self._monitor = None
        for name in list(self._connections):
            await self._disconnect(name)

    # -- capability groups ------------------------------------------------
    def save_group(self, group: dict, *, by: str) -> dict:
        if not self.engine.permissions.is_admin(by):
            raise PermissionDenied("only the operator may define capability groups")
        group = validate(group, GROUP_SCHEMA, path="group")
        for server in group["servers"]:
            self.repository.get(server)
        self.repository.save_group(group)
        return group

    def group_grant(self, name: str) -> dict:
        """The tool patterns and capabilities that granting group ``name`` amounts to."""
        group = self.repository.get_group(name)
        patterns = []
        for server in group["servers"]:
            patterns.extend(tool_name(server, "") + pattern for pattern in group["tools"])
        return {"tools": patterns, "capabilities": [f"mcp:{s}" for s in group["servers"]]}

    # -- inspection -------------------------------------------------------
    def describe(self, name: str) -> dict:
        record = self.repository.get(name)
        connection = self._connections.get(name)
        return {
            "name": name, "version": record["version"], "enabled": record["enabled"],
            "approved": record["approved_by"] is not None, "approved_by": record["approved_by"],
            "created_by": record["created_by"], "definition": record["definition"],
            "state": connection.state if connection else ("disconnected" if record["enabled"] else "disabled"),
            "latency_ms": connection.latency_ms if connection else None,
            "last_ok": connection.last_ok if connection else None,
            "last_error": connection.last_error if connection else None,
            "server_info": connection.client.server_info if connection else None,
            "tools": self.tools.tools_of(name),
            "resources": [r.get("uri") for r in connection.resources] if connection else [],
            "capability": f"mcp:{name}",
        }

    def status(self) -> list:
        return [self.describe(record["name"]) for record in self.repository.list()]

    def discover(self, principal: Optional[str] = None) -> list:
        """Capabilities available across servers, optionally limited to what ``principal`` may use."""
        out = []
        for name in sorted(self._connections):
            for registered in self.tools.tools_of(name):
                spec = self.engine.registry.spec(registered)
                if principal is None or self.engine.permissions.allowed(principal, spec):
                    out.append({"server": name, "tool": registered, "description": spec.description,
                                "side_effects": spec.side_effects})
        return out
