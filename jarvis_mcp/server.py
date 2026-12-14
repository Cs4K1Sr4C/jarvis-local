"""Expose JARVIS tools as an MCP server.

A :class:`JarvisMCPServer` publishes a named, explicit set of registry tools
to other MCP clients. Calls go through the tool engine as the principal
``mcp:<server name>``, whose grant is exactly the exposed set — a connected
client can reach nothing else, and every call is authorised, validated,
approved and traced like any other invocation.
"""

import asyncio
import fnmatch
import json
import sys
from typing import Iterable, Optional

from jarvis_core.ids import new_id
from jarvis_mcp import protocol
from jarvis_tools.contracts import ToolCall, ToolSpec
from jarvis_tools.engine import ToolExecutionEngine


class JarvisMCPServer:
    def __init__(self, name: str, engine: ToolExecutionEngine, expose: Iterable[str], *,
                 capabilities: Iterable[str] = (), description: str = ""):
        self.name = name
        self.engine = engine
        self.expose = tuple(expose)
        self.description = description
        self.principal = f"mcp:{name}"
        # Forging and delegation are never reachable from outside, whatever the pattern says.
        engine.permissions.grant(self.principal, tools=self.expose, capabilities=capabilities,
                                 deny=["forge_*", "delegate*", "mcp_admin_*"])

    def _tools(self) -> list:
        return [s for s in self.engine.visible_tools(self.principal)
                if any(fnmatch.fnmatchcase(s.name, p) for p in self.expose)]

    @staticmethod
    def _describe(spec: ToolSpec) -> dict:
        schema = dict(spec.input_schema)
        schema.setdefault("type", "object")
        tool = {
            "name": spec.name, "description": spec.description, "inputSchema": schema,
            "annotations": {"readOnlyHint": spec.side_effects in ("none", "read"), "idempotentHint": spec.idempotent},
        }
        if spec.output_schema:
            tool["outputSchema"] = spec.output_schema
        return tool

    async def handle(self, message: dict) -> Optional[dict]:
        """Process one JSON-RPC message; return the response (None for notifications)."""
        if not isinstance(message, dict) or message.get("jsonrpc") != "2.0" or "method" not in message:
            return protocol.error_response((message or {}).get("id") if isinstance(message, dict) else None,
                                           protocol.INVALID_REQUEST, "not a JSON-RPC 2.0 request")
        method, params, request_id = message["method"], message.get("params") or {}, message.get("id")
        if request_id is None:
            return None  # notifications (initialized, cancelled) need no reply
        try:
            if method == "initialize":
                requested = params.get("protocolVersion")
                version = requested if requested in protocol.SUPPORTED_VERSIONS else protocol.PROTOCOL_VERSION
                return protocol.response(request_id, {
                    "protocolVersion": version,
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": f"jarvis:{self.name}", "version": "1.0.0"},
                    "instructions": self.description,
                })
            if method == "ping":
                return protocol.response(request_id, {})
            if method == "tools/list":
                return protocol.response(request_id, {"tools": [self._describe(s) for s in self._tools()]})
            if method == "tools/call":
                return protocol.response(request_id, await self._call(params))
            return protocol.error_response(request_id, protocol.METHOD_NOT_FOUND, f"unknown method '{method}'")
        except Exception as exc:  # never let one request take the server down
            return protocol.error_response(request_id, protocol.INTERNAL_ERROR, f"{type(exc).__name__}: {exc}")

    async def _call(self, params: dict) -> dict:
        name, arguments = params.get("name"), params.get("arguments") or {}
        if not isinstance(name, str) or not isinstance(arguments, dict):
            return {"content": [{"type": "text", "text": "invalid tool call parameters"}], "isError": True}
        if name not in {s.name for s in self._tools()}:
            # Unknown and not-exposed look the same to the client: no probing for hidden tools.
            return {"content": [{"type": "text", "text": f"unknown tool '{name}'"}], "isError": True}
        with self.engine.obs.span(f"mcp-serve:{self.name}", "mcp", new_trace=True, agent_id=self.principal, tool=name):
            result = await self.engine.execute(ToolCall(new_id("call"), name, arguments), self.principal)
        reply = {"content": [{"type": "text", "text": result.text()}], "isError": not result.ok}
        if result.ok and isinstance(result.output, dict):
            reply["structuredContent"] = result.output
        return reply

    async def serve_stdio(self, stdin=None, stdout=None) -> None:
        """Serve newline-delimited JSON-RPC on stdin/stdout until EOF."""
        stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
        loop = asyncio.get_running_loop()
        write_lock = asyncio.Lock()
        tasks: set = set()

        async def respond(message: dict) -> None:
            reply = await self.handle(message)
            if reply is not None:
                async with write_lock:
                    stdout.write(json.dumps(reply, separators=(",", ":")) + "\n")
                    stdout.flush()

        while True:
            line = await loop.run_in_executor(None, stdin.readline)
            if not line:
                break
            line = line.strip()
            if not line:
                continue
            try:
                message = json.loads(line)
            except ValueError:
                message = None
            if message is None:
                stdout.write(json.dumps(protocol.error_response(None, protocol.PARSE_ERROR, "invalid JSON")) + "\n")
                stdout.flush()
                continue
            # Requests are served concurrently: a slow tool must not block ping.
            task = asyncio.ensure_future(respond(message))
            tasks.add(task)
            task.add_done_callback(tasks.discard)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
