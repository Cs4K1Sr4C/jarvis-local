"""MCP transports: stdio (child process) and Streamable HTTP.

Both expose the same small surface — ``start``, ``send`` (a JSON-RPC message
out), an async iterator of messages in, ``close`` — so :class:`MCPClient`
does not care which one it is talking through.
"""

import asyncio
import json
import logging
import os
import re
import urllib.error
import urllib.request
from typing import AsyncIterator, Optional

from jarvis_mcp.protocol import MCPError

logger = logging.getLogger(__name__)

_ENV_REF = re.compile(r"\$\{env:([A-Z][A-Z0-9_]*)\}")
# The child gets only what it needs to start, never the parent's whole
# environment (which may hold unrelated credentials).
_PASSTHROUGH = ("PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "TEMP", "TMP", "LANG", "APPDATA", "LOCALAPPDATA")
MAX_MESSAGE_BYTES = 8 * 1024 * 1024


def resolve_env_refs(value: str) -> str:
    """Replace ``${env:NAME}`` with the variable's value; fail if it is unset."""

    def sub(match: re.Match) -> str:
        found = os.environ.get(match.group(1))
        if found is None:
            raise MCPError(f"environment variable {match.group(1)} is not set")
        return found

    return _ENV_REF.sub(sub, value)


class StdioTransport:
    def __init__(self, command: str, args: Optional[list] = None, env: Optional[dict] = None, cwd: Optional[str] = None):
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.cwd = cwd
        self._process: Optional[asyncio.subprocess.Process] = None
        self._stderr_task: Optional[asyncio.Task] = None
        self._write_lock = asyncio.Lock()
        self.stderr_tail: list = []

    async def start(self) -> None:
        env = {k: os.environ[k] for k in _PASSTHROUGH if k in os.environ}
        env.update({k: resolve_env_refs(str(v)) for k, v in self.env.items()})
        try:
            self._process = await asyncio.create_subprocess_exec(
                self.command, *self.args,
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                env=env, cwd=self.cwd, limit=MAX_MESSAGE_BYTES,
            )
        except (OSError, ValueError) as exc:
            raise MCPError(f"cannot start MCP server '{self.command}': {exc}") from exc
        self._stderr_task = asyncio.ensure_future(self._drain_stderr())

    async def _drain_stderr(self) -> None:
        # The pipe must be read or a chatty server blocks once the buffer fills.
        assert self._process and self._process.stderr
        async for raw in self._process.stderr:
            line = raw.decode("utf-8", "replace").rstrip()
            self.stderr_tail = (self.stderr_tail + [line])[-20:]
            logger.debug("mcp[%s] %s", self.command, line)

    async def send(self, message: dict) -> None:
        if self._process is None or self._process.stdin is None or self._process.returncode is not None:
            raise MCPError("MCP server process is not running", retryable=True)
        data = json.dumps(message, separators=(",", ":")).encode("utf-8") + b"\n"
        async with self._write_lock:
            try:
                self._process.stdin.write(data)
                await self._process.stdin.drain()
            except (ConnectionError, RuntimeError) as exc:
                raise MCPError(f"MCP server closed its input: {exc}", retryable=True) from exc

    async def messages(self) -> AsyncIterator[dict]:
        assert self._process and self._process.stdout
        while True:
            try:
                raw = await self._process.stdout.readline()
            except (ValueError, asyncio.LimitOverrunError) as exc:
                raise MCPError(f"MCP server sent an oversized message: {exc}") from exc
            if not raw:
                return
            line = raw.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except ValueError:
                logger.debug("mcp[%s] ignoring non-JSON output: %r", self.command, line[:200])

    async def close(self) -> None:
        process, self._process = self._process, None
        if process is None:
            return
        if process.returncode is None:
            try:
                if process.stdin:
                    process.stdin.close()
                await asyncio.wait_for(process.wait(), 2.0)
            except (asyncio.TimeoutError, ConnectionError, RuntimeError):
                try:
                    process.kill()
                except ProcessLookupError:
                    pass
                await process.wait()
        if self._stderr_task:
            self._stderr_task.cancel()

    def describe(self) -> str:
        return f"stdio:{os.path.basename(self.command)}"


class HttpTransport:
    """Streamable HTTP: every message is a POST; replies arrive as JSON or as an SSE stream."""

    def __init__(self, url: str, headers: Optional[dict] = None, timeout_s: float = 30.0):
        self.url = url
        self.headers = dict(headers or {})
        self.timeout_s = timeout_s
        self.session_id: Optional[str] = None
        self.protocol_version: Optional[str] = None
        self._inbox: asyncio.Queue = asyncio.Queue()
        self._closed = False

    async def start(self) -> None:
        if not self.url.startswith(("https://", "http://")):
            raise MCPError("MCP server URL must be http(s)")

    def _post(self, message: dict) -> list:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
                   "User-Agent": "jarvis-local"}
        headers.update({k: resolve_env_refs(str(v)) for k, v in self.headers.items()})
        if self.session_id:
            headers["Mcp-Session-Id"] = self.session_id
        if self.protocol_version:
            headers["MCP-Protocol-Version"] = self.protocol_version
        req = urllib.request.Request(self.url, data=json.dumps(message).encode("utf-8"), headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:  # noqa: S310 - scheme checked in start()
                self.session_id = resp.headers.get("Mcp-Session-Id") or self.session_id
                content_type = (resp.headers.get("Content-Type") or "").split(";")[0].strip().lower()
                body = resp.read(MAX_MESSAGE_BYTES + 1)
        except urllib.error.HTTPError as exc:
            raise MCPError(f"MCP server answered HTTP {exc.code}", retryable=exc.code >= 500) from exc
        except OSError as exc:
            raise MCPError(f"MCP server unreachable: {exc}", retryable=True) from exc
        if len(body) > MAX_MESSAGE_BYTES:
            raise MCPError("MCP server response is too large")
        if not body.strip():
            return []  # 202 Accepted for notifications
        text = body.decode("utf-8", "replace")
        if content_type == "text/event-stream":
            out, data_lines = [], []
            for line in text.splitlines() + [""]:
                if line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
                elif not line.strip() and data_lines:
                    out.append(json.loads("\n".join(data_lines)))
                    data_lines = []
            return out
        parsed = json.loads(text)
        return parsed if isinstance(parsed, list) else [parsed]

    async def send(self, message: dict) -> None:
        if self._closed:
            raise MCPError("transport is closed")
        try:
            replies = await asyncio.to_thread(self._post, message)
        except ValueError as exc:
            raise MCPError(f"MCP server sent invalid JSON: {exc}") from exc
        for reply in replies:
            self._inbox.put_nowait(reply)

    async def messages(self) -> AsyncIterator[dict]:
        while True:
            message = await self._inbox.get()
            if message is None:
                return
            yield message

    async def close(self) -> None:
        self._closed = True
        self._inbox.put_nowait(None)

    def describe(self) -> str:
        return f"http:{urllib.request.urlparse(self.url).netloc}"
