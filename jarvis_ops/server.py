"""HTTP shell around :class:`ControlAPI`: local only, token-protected, with a live event stream.

Security model (this API can stop agents, approve actions and publish tools):

* binds to loopback unless explicitly configured otherwise;
* every ``/api`` request needs the bearer token generated at start-up
  (stored in ``<home>/ops-token``, mode 0600) — compared in constant time;
* the ``Host`` header must name the bound address (defeats DNS rebinding) and
  a present ``Origin`` must be the dashboard's own (defeats cross-site
  requests from a page open in the same browser);
* static files are served from a fixed directory, by allow-listed name.

Requests are handled on server threads and marshalled onto the runtime's
event loop, which stays the only place runtime state is touched.
"""

import asyncio
import hmac
import json
import logging
import os
import queue
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional
from urllib.parse import parse_qsl, urlsplit

from jarvis_ops.api import ControlAPI

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
_TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
          ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml"}
MAX_BODY = 1 << 20
_SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff", "X-Frame-Options": "DENY", "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
    "Content-Security-Policy": "default-src 'self'; img-src 'self' data:; media-src 'self' blob:; style-src 'self'; script-src 'self'; "
                               "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
}


class OpsServer:
    def __init__(self, runtime, *, host: Optional[str] = None, port: Optional[int] = None,
                 token: Optional[str] = None, request_timeout_s: float = 300.0):
        self.runtime = runtime
        self.api = ControlAPI(runtime)
        self.host = host or runtime.config.ops.host
        self.port = runtime.config.ops.port if port is None else port
        self.token = token or secrets.token_urlsafe(32)
        self.request_timeout_s = request_timeout_s
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._closing = threading.Event()

    # -- lifecycle --------------------------------------------------------
    def start(self) -> str:
        """Start serving in a background thread. Returns the dashboard URL (token in the fragment)."""
        if self.runtime.event_loop is None:
            raise RuntimeError("start the runtime before the ops server")
        server = self

        class Handler(_Handler):
            ops = server

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self.port = self._httpd.server_address[1]
        self._write_token()
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="ops-server")
        self._thread.start()
        logger.info("Operations dashboard listening on http://%s:%s", self.host, self.port)
        return self.url

    @property
    def url(self) -> str:
        # The token travels in the fragment: it is never sent to the server in
        # a request line, so it stays out of access logs and Referer headers.
        return f"http://{self.host}:{self.port}/#token={self.token}"

    def _write_token(self) -> None:
        try:
            path = Path(self.runtime.config.home) / "ops-token"
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "w") as handle:
                handle.write(self.token)
        except OSError as exc:
            logger.warning("could not store the ops token: %s", exc)

    def stop(self) -> None:
        self._closing.set()
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    # -- helpers used by the handler -------------------------------------
    def allowed_hosts(self) -> set:
        names = {self.host, "localhost", "127.0.0.1"} if self.host in ("127.0.0.1", "localhost", "::1") else {self.host}
        return {f"{name}:{self.port}" for name in names}

    def call(self, method: str, path: str, query: dict, body: dict) -> tuple:
        future = asyncio.run_coroutine_threadsafe(self.api.dispatch(method, path, query, body), self.runtime.event_loop)
        try:
            return future.result(self.request_timeout_s)
        except TimeoutError:
            future.cancel()
            return 504, {"error": {"code": "timeout", "message": "the request took too long"}}
        except Exception:
            logger.exception("control API call failed")
            return 500, {"error": {"code": "internal_error", "message": "the request failed; see the log"}}


class _Handler(BaseHTTPRequestHandler):
    ops: OpsServer
    protocol_version = "HTTP/1.1"
    server_version = "JarvisOps"
    sys_version = ""

    def log_message(self, fmt, *args):  # route access logs through logging, at debug level
        logger.debug("ops %s", fmt % args)

    # -- plumbing ---------------------------------------------------------
    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        for name, value in _SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload) -> None:
        self._send(status, json.dumps(payload, default=str).encode("utf-8"), "application/json")

    def _refuse(self, status: int, code: str, message: str) -> None:
        self._json(status, {"error": {"code": code, "message": message}})

    def _guard(self, *, need_token: bool) -> bool:
        if self.headers.get("Host", "") not in self.ops.allowed_hosts():
            self._refuse(421, "bad_host", "unexpected Host header")
            return False
        origin = self.headers.get("Origin")
        if origin is not None and origin not in {f"http://{h}" for h in self.ops.allowed_hosts()}:
            self._refuse(403, "bad_origin", "cross-origin requests are not allowed")
            return False
        if need_token:
            scheme, _, supplied = self.headers.get("Authorization", "").partition(" ")
            if scheme != "Bearer" or not hmac.compare_digest(supplied.strip().encode(), self.ops.token.encode()):
                self._refuse(401, "unauthorized", "missing or invalid token")
                return False
        return True

    def _body(self) -> Optional[dict]:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            length = -1
        if length < 0 or length > MAX_BODY:
            self._refuse(413, "too_large", "request body too large")
            return None
        if length == 0:
            return {}
        if "application/json" not in self.headers.get("Content-Type", ""):
            self._refuse(415, "unsupported_media_type", "send JSON")
            return None
        try:
            body = json.loads(self.rfile.read(length).decode("utf-8"))
        except (ValueError, UnicodeDecodeError):
            self._refuse(400, "bad_json", "the body is not valid JSON")
            return None
        if not isinstance(body, dict):
            self._refuse(400, "bad_json", "the body must be a JSON object")
            return None
        return body

    # -- methods ----------------------------------------------------------
    def do_GET(self):
        url = urlsplit(self.path)
        if not url.path.startswith("/api/"):
            return self._static(url.path)
        if not self._guard(need_token=True):
            return
        query = dict(parse_qsl(url.query))
        if url.path == "/api/stream":
            return self._stream(query)
        self._json(*self.ops.call("GET", url.path, query, {}))

    def do_POST(self):
        self._write("POST")

    def do_DELETE(self):
        self._write("DELETE")

    def _write(self, method: str) -> None:
        url = urlsplit(self.path)
        if not url.path.startswith("/api/"):
            return self._refuse(404, "not_found", "no such resource")
        if not self._guard(need_token=True):
            return
        body = self._body()
        if body is None:
            return
        self._json(*self.ops.call(method, url.path, dict(parse_qsl(url.query)), body))

    def _static(self, path: str) -> None:
        if not self._guard(need_token=False):
            return
        name = "index.html" if path in ("/", "") else path.lstrip("/")
        allowed = {p.name: p for p in STATIC_DIR.iterdir() if p.is_file() and p.suffix in _TYPES}
        target = allowed.get(name)
        if target is None:
            return self._refuse(404, "not_found", "no such resource")
        self._send(200, target.read_bytes(), _TYPES[target.suffix])

    def _stream(self, query: dict) -> None:
        """Server-sent events: the runtime's event bus, live. While a dashboard is
        connected, approval requests wait for it instead of being refused."""
        bus = self.ops.runtime.obs.bus
        approvals = self.ops.runtime.approvals
        pending: "queue.Queue" = queue.Queue(maxsize=2000)

        def push(event) -> None:
            try:
                pending.put_nowait(event)
            except queue.Full:
                pass  # a stalled client loses events; it re-syncs from /api/state

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Connection", "close")
        for name, value in _SECURITY_HEADERS.items():
            self.send_header(name, value)
        self.end_headers()
        self.close_connection = True
        detach = approvals.attach_approver()
        subscription = bus.subscribe(push)
        try:
            since = int(query.get("since", bus.last_seq))
            last = since
            for event in bus.history(since_seq=since):
                last = event.seq
                self._emit(event)
            while not self.ops._closing.is_set():
                try:
                    event = pending.get(timeout=10.0)
                except queue.Empty:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    continue
                if event.seq > last:
                    last = event.seq
                    self._emit(event)
        except (BrokenPipeError, ConnectionResetError, OSError, ValueError):
            pass
        finally:
            subscription.close()
            detach()

    def _emit(self, event) -> None:
        data = json.dumps(event.to_dict(), default=str)
        self.wfile.write(f"id: {event.seq}\nevent: message\ndata: {data}\n\n".encode("utf-8"))
        self.wfile.flush()
