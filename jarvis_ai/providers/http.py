"""Small HTTP client for local runtimes (standard library only): JSON calls and cancellable line streams."""

import asyncio
import json
import threading
import urllib.error
import urllib.request
import uuid
from typing import AsyncIterator, Optional

from jarvis_ai.contracts import RuntimeFailure

_OOM = ("out of memory", "cuda oom", "outofmemory", "failed to allocate", "insufficient memory")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A local runtime has no business redirecting us; following one could leave the machine."""

    def redirect_request(self, *args, **kwargs):
        return None


_opener = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))  # never through a proxy


def failure(exc: Exception, what: str) -> RuntimeFailure:
    if isinstance(exc, RuntimeFailure):
        return exc
    if isinstance(exc, urllib.error.HTTPError):
        try:
            body = exc.read(4096).decode("utf-8", "replace")
        except Exception:
            body = ""
        oom = any(marker in body.lower() for marker in _OOM)
        return RuntimeFailure(f"{what}: HTTP {exc.code} {body[:300]}".strip(), retryable=exc.code >= 500 or exc.code == 429, oom=oom)
    text = f"{type(exc).__name__}: {exc}"
    return RuntimeFailure(f"{what}: {text}", retryable=True, oom=any(marker in text.lower() for marker in _OOM))


def _prepare(url: str, body, headers: Optional[dict], method: Optional[str]) -> urllib.request.Request:
    data = None
    headers = dict(headers or {})
    if isinstance(body, (bytes, bytearray)):
        data = bytes(body)
    elif body is not None:
        data = json.dumps(body).encode()
        headers.setdefault("Content-Type", "application/json")
    return urllib.request.Request(url, data=data, headers=headers, method=method or ("POST" if data is not None else "GET"))  # noqa: S310


def call(url: str, body=None, *, headers: Optional[dict] = None, timeout: float = 30.0, method: Optional[str] = None, raw: bool = False):
    """Blocking request. Returns parsed JSON (or bytes with ``raw``)."""
    try:
        with _opener.open(_prepare(url, body, headers, method), timeout=timeout) as response:
            payload = response.read()
    except Exception as exc:
        raise failure(exc, f"{method or ('POST' if body is not None else 'GET')} {url}") from None
    if raw:
        return payload
    try:
        return json.loads(payload) if payload else {}
    except ValueError:
        raise RuntimeFailure(f"{url}: the runtime did not answer with JSON", retryable=False) from None


async def acall(url: str, body=None, **kwargs):
    return await asyncio.get_running_loop().run_in_executor(None, lambda: call(url, body, **kwargs))


def multipart(fields: dict, files: dict) -> tuple:
    """Encode a multipart/form-data body. ``files`` maps field → (filename, bytes, content type)."""
    boundary = uuid.uuid4().hex
    out = b""
    for name, value in fields.items():
        if value is not None:
            out += f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'.encode()
    for name, (filename, data, content_type) in files.items():
        out += (f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'
                f"Content-Type: {content_type}\r\n\r\n").encode() + data + b"\r\n"
    return out + f"--{boundary}--\r\n".encode(), {"Content-Type": f"multipart/form-data; boundary={boundary}"}


async def stream_lines(url: str, body, *, headers: Optional[dict] = None, timeout: float = 120.0) -> AsyncIterator[str]:
    """Yield the response line by line. Closing the generator closes the connection, which stops the runtime's work."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    state = {"response": None, "stopped": False}

    def pump() -> None:
        try:
            response = _opener.open(_prepare(url, body, headers, "POST"), timeout=timeout)
            state["response"] = response
            with response:
                for raw in response:
                    if state["stopped"]:
                        break
                    loop.call_soon_threadsafe(queue.put_nowait, raw.decode("utf-8", "replace").rstrip("\r\n"))
            loop.call_soon_threadsafe(queue.put_nowait, None)
        except Exception as exc:
            if not state["stopped"]:
                loop.call_soon_threadsafe(queue.put_nowait, failure(exc, f"POST {url}"))

    threading.Thread(target=pump, name="ai-stream", daemon=True).start()
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), timeout)
            except asyncio.TimeoutError:
                raise RuntimeFailure(f"{url}: no data for {timeout:.0f} s", retryable=True) from None
            if item is None:
                return
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        state["stopped"] = True
        response = state["response"]
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
