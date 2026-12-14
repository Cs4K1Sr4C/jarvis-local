"""MCP client: initialise, discover and invoke over any transport."""

import asyncio
import itertools
import json
from typing import Any, Callable, Optional

from jarvis_mcp import protocol
from jarvis_mcp.protocol import MCPError


class MCPClient:
    def __init__(self, transport, *, request_timeout_s: float = 30.0,
                 on_tools_changed: Optional[Callable[[], None]] = None):
        self.transport = transport
        self.request_timeout_s = request_timeout_s
        self.on_tools_changed = on_tools_changed
        self.server_info: dict = {}
        self.capabilities: dict = {}
        self.protocol_version: Optional[str] = None
        self._ids = itertools.count(1)
        self._pending: dict = {}
        self._reader: Optional[asyncio.Task] = None
        self._closed = False

    async def connect(self, timeout_s: float = 15.0) -> dict:
        """Start the transport and run the initialise handshake."""
        await self.transport.start()
        self._reader = asyncio.ensure_future(self._read())
        result = await self.request(
            "initialize",
            {"protocolVersion": protocol.PROTOCOL_VERSION, "capabilities": {}, "clientInfo": protocol.CLIENT_INFO},
            timeout_s=timeout_s,
        )
        version = result.get("protocolVersion")
        if version not in protocol.SUPPORTED_VERSIONS:
            raise MCPError(f"server speaks unsupported MCP version {version!r}")
        self.protocol_version = version
        if hasattr(self.transport, "protocol_version"):
            self.transport.protocol_version = version
        self.server_info = result.get("serverInfo") or {}
        self.capabilities = result.get("capabilities") or {}
        await self.transport.send(protocol.notification("notifications/initialized"))
        return result

    async def _read(self) -> None:
        error: Optional[BaseException] = None
        try:
            async for message in self.transport.messages():
                if "id" in message and ("result" in message or "error" in message):
                    future = self._pending.pop(message["id"], None)
                    if future is not None and not future.done():
                        future.set_result(message)
                elif message.get("method") == "notifications/tools/list_changed" and self.on_tools_changed:
                    self.on_tools_changed()
                elif "id" in message and "method" in message:
                    # Server-to-client requests (sampling, roots, elicitation) are not offered.
                    await self.transport.send(protocol.error_response(
                        message["id"], protocol.METHOD_NOT_FOUND, f"client does not support {message['method']}"))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            error = exc
        finally:
            failure = MCPError(f"connection to MCP server lost{': ' + str(error) if error else ''}", retryable=True)
            for future in self._pending.values():
                if not future.done():
                    future.set_exception(failure)
            self._pending.clear()
            self._closed = True

    @property
    def connected(self) -> bool:
        return self._reader is not None and not self._reader.done() and not self._closed

    async def request(self, method: str, params: Optional[dict] = None, *, timeout_s: Optional[float] = None) -> Any:
        if self._closed:
            raise MCPError("MCP client is closed", retryable=True)
        request_id = next(self._ids)
        future: asyncio.Future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = future
        try:
            await self.transport.send(protocol.request(request_id, method, params))
            message = await asyncio.wait_for(future, timeout_s or self.request_timeout_s)
        except asyncio.TimeoutError:
            # Tell the server to stop working on a request nobody waits for.
            try:
                await self.transport.send(protocol.notification(
                    "notifications/cancelled", {"requestId": request_id, "reason": "timeout"}))
            except MCPError:
                pass
            raise MCPError(f"MCP request '{method}' timed out", retryable=True) from None
        finally:
            self._pending.pop(request_id, None)
        if "error" in message:
            err = message["error"] or {}
            raise MCPError(f"{err.get('message', 'MCP error')} (code {err.get('code')})", rpc_code=err.get("code"))
        return message.get("result") or {}

    async def _paged(self, method: str, key: str) -> list:
        items, cursor = [], None
        for _ in range(50):  # bound a server that never stops paginating
            result = await self.request(method, {"cursor": cursor} if cursor else None)
            items.extend(result.get(key) or [])
            cursor = result.get("nextCursor")
            if not cursor:
                break
        return items

    async def list_tools(self) -> list:
        return await self._paged("tools/list", "tools")

    async def list_resources(self) -> list:
        if "resources" not in self.capabilities:
            return []
        return await self._paged("resources/list", "resources")

    async def read_resource(self, uri: str) -> list:
        return (await self.request("resources/read", {"uri": uri})).get("contents") or []

    async def call_tool(self, name: str, arguments: dict, *, timeout_s: Optional[float] = None) -> Any:
        """Invoke a tool and return its structured content, text, or list of content parts."""
        result = await self.request("tools/call", {"name": name, "arguments": arguments}, timeout_s=timeout_s)
        parts = []
        for item in result.get("content") or []:
            if item.get("type") == "text":
                parts.append(item.get("text", ""))
            else:
                parts.append({k: (v if k != "data" else f"[{len(str(v))} base64 chars]") for k, v in item.items()})
        text = "\n".join(p for p in parts if isinstance(p, str))
        if result.get("isError"):
            raise MCPError(text or "the tool reported an error")
        if result.get("structuredContent") is not None:
            return result["structuredContent"]
        if parts and all(isinstance(p, str) for p in parts):
            try:
                return json.loads(text)
            except ValueError:
                return text
        return parts

    async def ping(self, timeout_s: float = 5.0) -> None:
        await self.request("ping", timeout_s=timeout_s)

    async def close(self) -> None:
        self._closed = True
        if self._reader:
            self._reader.cancel()
        await self.transport.close()
