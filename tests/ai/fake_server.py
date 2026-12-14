"""A loopback stand-in for an OpenAI-compatible inference server (vLLM, llama.cpp server, TensorRT-LLM/Triton front-ends)."""

import base64
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class FakeServer:
    """``models`` maps a served name to ``fn(body) -> str | [(tool, args)]``; raise ``Fail(status, text)`` to return an error."""

    def __init__(self, models: dict, *, chunk_delay: float = 0.0):
        self.models, self.chunk_delay = dict(models), chunk_delay
        self.requests: list = []
        self.disconnects = 0
        self.transcript = {"text": "guten morgen", "language": "de", "segments": [{"start": 0.0, "end": 0.8, "text": "guten morgen"}]}
        self.speech = lambda body: b"RIFF" + body["input"].encode()
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _json(self, status: int, data, raw: bytes = None, kind: str = "application/json"):
                payload = raw if raw is not None else json.dumps(data).encode()
                self.send_response(status)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self):
                if self.path == "/v1/models":
                    return self._json(200, {"data": [{"id": name} for name in outer.models]})
                self._json(404, {"error": "not found"})

            def do_POST(self):
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                is_json = "json" in (self.headers.get("Content-Type") or "")
                body = json.loads(raw) if is_json else {"_raw": raw}
                outer.requests.append((self.path, body))
                try:
                    if self.path == "/v1/chat/completions":
                        return self._chat(body)
                    if self.path == "/v1/embeddings":
                        return self._json(200, {"data": [{"index": i, "embedding": [float(len(t)), 1.0, 0.5]} for i, t in enumerate(body["input"])]})
                    if self.path == "/v1/rerank":
                        scores = [sum(w in d.lower() for w in body["query"].lower().split()) for d in body["documents"]]
                        return self._json(200, {"results": [{"index": i, "relevance_score": float(s)} for i, s in enumerate(scores)]})
                    if self.path == "/v1/audio/transcriptions":
                        return self._json(200, outer.transcript)
                    if self.path == "/v1/audio/speech":
                        return self._json(200, None, raw=outer.speech(body), kind="audio/wav")
                    if self.path == "/v1/images/edits":
                        return self._json(200, {"data": [{"b64_json": base64.b64encode(b"PNG:edited").decode()}]})
                    if self.path == "/v1/images/generations":
                        return self._json(200, {"data": [{"b64_json": base64.b64encode(b"PNG:" + body["prompt"].encode()).decode()}]})
                except Fail as exc:
                    return self._json(exc.status, {"error": {"message": exc.text}})
                self._json(404, {"error": "not found"})

            def _chat(self, body):
                reply = outer.models[body["model"]](body)
                if not body.get("stream"):
                    return self._json(200, {"choices": [{"message": {"content": reply}}]})
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()

                def send(event):
                    self.wfile.write(b"data: " + (event if isinstance(event, bytes) else json.dumps(event).encode()) + b"\n\n")
                    self.wfile.flush()

                try:
                    if isinstance(reply, str):
                        for start in range(0, len(reply), 6):
                            send({"choices": [{"delta": {"content": reply[start:start + 6]}}]})
                            if outer.chunk_delay:
                                time.sleep(outer.chunk_delay)
                        send({"choices": [{"delta": {}, "finish_reason": "stop"}]})
                    else:
                        for index, (name, args) in enumerate(reply):
                            text = json.dumps(args)
                            send({"choices": [{"delta": {"tool_calls": [{"index": index, "id": f"call_{index}", "function": {"name": name, "arguments": text[:3]}}]}}]})
                            send({"choices": [{"delta": {"tool_calls": [{"index": index, "function": {"arguments": text[3:]}}]}}]})
                        send({"choices": [{"delta": {}, "finish_reason": "tool_calls"}]})
                    send({"choices": [], "usage": {"prompt_tokens": 11, "completion_tokens": 7}})
                    send(b"[DONE]")
                except (BrokenPipeError, ConnectionResetError):
                    outer.disconnects += 1
                self.close_connection = True

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self.endpoint = f"http://127.0.0.1:{self._server.server_address[1]}"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def chats(self, model=None) -> list:
        return [b for p, b in self.requests if p == "/v1/chat/completions" and (model is None or b["model"] == model)]

    def close(self):
        self._server.shutdown()
        self._server.server_close()


class Fail(Exception):
    def __init__(self, status: int, text: str):
        self.status, self.text = status, text
