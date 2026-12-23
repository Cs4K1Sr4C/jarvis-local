"""A loopback stand-in for ``tritonserver``'s HTTP port: health, repository, metadata, generate_stream, infer, stats."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LLM_INPUTS = [{"name": "text_input", "datatype": "BYTES", "shape": [-1, 1]}, {"name": "max_tokens", "datatype": "INT32", "shape": [-1, 1]},
              {"name": "temperature", "datatype": "FP32", "shape": [-1, 1]}, {"name": "stop_words", "datatype": "BYTES", "shape": [-1, 1]},
              {"name": "stream", "datatype": "BOOL", "shape": [-1, 1]}]


class FakeTriton:
    """``models`` maps a name to ``{"reply": fn(body) -> [events], "inputs": [...], "state": "READY" | "UNAVAILABLE"}``."""

    def __init__(self, models: dict, *, explicit: bool = True):
        self.models, self.explicit = models, explicit
        for spec in models.values():
            spec.setdefault("state", "READY")
            spec.setdefault("inputs", LLM_INPUTS)
            spec.setdefault("outputs", [{"name": "text_output", "datatype": "BYTES", "shape": [-1]}])
        self.requests: list = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, status: int, data=None):
                payload = b"" if data is None else json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _spec(self, name):
                spec = outer.models.get(name)
                if spec is None:
                    self._send(400, {"error": f"Request for unknown model: '{name}' is not found"})
                return spec

            def do_GET(self):
                parts = self.path.strip("/").split("/")
                if self.path == "/v2/health/ready":
                    return self._send(200)
                if parts[:2] == ["v2", "models"] and len(parts) >= 3:
                    spec = self._spec(parts[2])
                    if spec is None:
                        return None
                    if parts[-1] == "ready":
                        return self._send(200 if spec["state"] == "READY" else 400)
                    if parts[-1] == "stats":
                        return self._send(200, {"model_stats": [{"name": parts[2], "inference_count": 4, "execution_count": 2, "inference_stats": {
                            "queue": {"count": 4, "ns": 8_000_000}, "compute_infer": {"count": 4, "ns": 400_000_000}, "fail": {"count": 1, "ns": 0}}}]})
                    if spec["state"] != "READY":
                        return self._send(400, {"error": f"Request for unknown model: '{parts[2]}' is not found"})
                    return self._send(200, {"name": parts[2], "versions": ["1"], "platform": spec.get("platform", "ensemble"),
                                            "inputs": spec["inputs"], "outputs": spec["outputs"]})
                self._send(404, {"error": "not found"})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                body = json.loads(raw) if raw else {}
                outer.requests.append((self.path, body))
                parts = self.path.strip("/").split("/")
                if self.path == "/v2/repository/index":
                    return self._send(200, [{"name": n, "version": "1", "state": s["state"], "reason": ""} for n, s in outer.models.items()])
                if parts[:3] == ["v2", "repository", "models"]:
                    spec = self._spec(parts[3])
                    if spec is None:
                        return None
                    if not outer.explicit:
                        return self._send(400, {"error": "explicit model load / unload is not allowed if polling is enabled"})
                    spec["state"] = "READY" if parts[4] == "load" else "UNAVAILABLE"
                    return self._send(200)
                spec = self._spec(parts[2]) if parts[:2] == ["v2", "models"] else None
                if spec is None:
                    return None
                if parts[-1] == "infer":
                    texts = body["inputs"][0]["data"]
                    return self._send(200, {"outputs": [{"name": spec["outputs"][0]["name"], "datatype": "FP32", "shape": [len(texts), 3],
                                                         "data": [v for t in texts for v in (float(len(t)), 1.0, 0.5)]}]})
                if parts[-1] == "generate_stream":
                    unknown = set(body) - {i["name"] for i in spec["inputs"]}
                    if unknown:
                        return self._send(400, {"error": f"unexpected inference input '{sorted(unknown)[0]}'"})
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    for event in spec["reply"](body):
                        self.wfile.write(b"data: " + json.dumps(event).encode() + b"\n\n")
                        self.wfile.flush()
                    self.close_connection = True
                    return None
                self._send(404, {"error": "not found"})

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.endpoint = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def posts(self, suffix: str) -> list:
        return [b for p, b in self.requests if p.endswith(suffix)]

    def close(self):
        self._server.shutdown()
        self._server.server_close()
