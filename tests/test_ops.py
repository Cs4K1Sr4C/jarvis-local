import asyncio
import http.client
import json
import threading

import pytest

from jarvis_agents.runtime import JarvisRuntime
from jarvis_core.config import build_config
from jarvis_core.db import Database
from jarvis_ops import ControlAPI, OpsServer
from jarvis_tools.contracts import ToolSpec
from tests.conftest import run
from tests.support import RoutedLLM, tool_outputs


def make(tmp_path, route=lambda m, t: "Certainly, sir.", **config):
    runtime = JarvisRuntime(build_config(dict(config, home=str(tmp_path))), llm=RoutedLLM(route), db=Database(":memory:"))

    async def send_mail(to: str):
        return {"sent": to}

    runtime.registry.register(ToolSpec("send_mail", "Send a mail.", {
        "type": "object", "required": ["to"], "properties": {"to": {"type": "string"}}}, side_effects="external"), send_mail)
    return runtime, ControlAPI(runtime)


def test_api_covers_agents_tasks_control_and_reports_errors_as_status_codes(tmp_path):
    runtime, api = make(tmp_path)

    async def scenario():
        call = api.dispatch
        status, state = await call("GET", "/api/state")
        assert status == 200 and state["counts"]["agents"] == 1 and state["tree"][0]["id"] == "jarvis"
        assert "suspend" not in state["controls"]["invocation"]

        status, agent = await call("POST", "/api/agents", body={"template": "analyst", "name": "ana", "group": "g"})
        assert status == 200 and agent["state"] == "idle"
        status, task = await call("POST", f"/api/agents/{agent['id']}/tasks", body={"goal": "add things up"})
        assert status == 200
        status, waited = await call("POST", "/api/control", body={
            "action": "wait", "target": {"level": "task", "id": task["id"]}, "params": {"timeout": 3}})
        assert status == 200 and waited["tasks"][0]["status"] == "completed"
        status, detail = await call("GET", f"/api/tasks/{task['id']}")
        assert detail["task"]["result"]["text"] == "Certainly, sir." and detail["analysis"]["status"] == "completed"
        assert detail["trace"], "the task's span tree is included"
        status, listing = await call("GET", "/api/tasks", {"limit": "5"})
        assert listing["tasks"][0]["summary"]["text"] == "Certainly, sir." and "result" not in listing["tasks"][0]

        status, chat = await call("POST", "/api/chat", body={"text": "hello"})
        assert status == 200 and chat["text"] == "Certainly, sir."

        # Errors map to HTTP statuses; internals are not leaked.
        assert (await call("POST", "/api/agents", body={}))[0] == 400
        assert (await call("POST", "/api/agents", body={"template": "nope"}))[0] == 404
        assert (await call("DELETE", "/api/agents/jarvis"))[0] == 400
        assert (await call("POST", "/api/control", body={"action": "suspend", "target": {"level": "invocation", "id": "x"}}))[0] == 409
        assert (await call("GET", "/api/nothing"))[0] == 404
        assert (await call("DELETE", "/api/state"))[0] == 405
        status, gone = await call("DELETE", f"/api/agents/{agent['id']}")
        assert gone["terminated"] == [agent["id"]]
        status, config = await call("GET", "/api/config")
        assert config["tools"]["approval_mode"] == "auto_readonly"

    run(scenario())


def test_api_forge_workflow_memory_speech_and_trace_routes(tmp_path):
    runtime, api = make(tmp_path)

    async def scenario():
        call = api.dispatch
        status, draft = await call("POST", "/api/forge", body={"definition": {
            "name": "double_it", "description": "Double a number.", "kind": "composite",
            "input_schema": {"type": "object", "required": ["n"], "properties": {"n": {"type": "number"}}},
            "config": {"steps": [{"id": "s", "tool": "calculate", "args": {"expression": "{{input.n}} * 2"}}],
                       "output": {"$ref": "s.value"}},
            "tests": [{"args": {"n": 2}, "expect": {"equals": 4}}]}})
        assert status == 200, draft
        status, report = await call("POST", "/api/forge/double_it/test")
        assert status == 200 and report["passed"] is True, report
        status, published = await call("POST", "/api/forge/double_it/publish")
        assert status == 200
        status, tools = await call("GET", "/api/tools")
        assert any(t["name"] == "double_it" and t["source"] == "dynamic" for t in tools["tools"])
        status, catalog = await call("GET", "/api/forge")
        assert catalog["catalog"][0]["status"] == "published" and catalog["templates"]

        status, saved = await call("POST", "/api/workflows", body={"name": "twice", "steps": [
            {"id": "a", "tool": "double_it", "args": {"n": 4}},
            {"id": "b", "tool": "double_it", "args": {"n": {"$ref": "a"}}}]})
        assert status == 200 and saved["levels"] == [["a"], ["b"]]
        status, started = await call("POST", "/api/workflows/twice/run")
        status, done = await call("POST", "/api/control", body={
            "action": "wait", "target": {"level": "process", "id": started["id"]}})
        assert done["run"]["status"] == "completed" and done["run"]["outputs"]["b"] == 16
        status, record = await call("GET", f"/api/workflow-runs/{started['id']}")
        assert record["status"] == "completed"

        status, entry = await call("POST", "/api/memory/entries", body={"content": "The garage code is 4417.", "kind": "fact"})
        assert status == 200
        status, found = await call("POST", "/api/memory/search", body={"query": "garage code"})
        assert found["hits"][0]["entry"]["id"] == entry["id"] and "breakdown" in found["hits"][0]
        status, overview = await call("GET", "/api/memory")
        assert overview["scopes"] == ["global"] and overview["access"]["jarvis"]["read"]
        assert (await call("DELETE", f"/api/memory/entries/{entry['id']}"))[1]["removed"] == 1

        status, speech = await call("GET", "/api/speech")
        assert speech["running"] is False
        assert (await call("POST", "/api/speech/interrupt"))[0] == 503
        status, analysis = await call("POST", "/api/speech/analyze", body={
            "text": "Warning! The reactor is overheating. Shall I shut it down?"})
        assert status == 200 and len(analysis["chunks"]) >= 2
        assert "certainty" in analysis["chunks"][0]["emotion"] and "rate" in analysis["chunks"][0]["plan"]

        status, traces = await call("GET", "/api/traces")
        status, trace = await call("GET", f"/api/traces/{traces['traces'][0]['trace_id']}")
        assert status == 200 and trace["tree"]
        status, events = await call("GET", "/api/events", {"types": "workflow", "limit": "50"})
        assert {e["type"] for e in events["events"]} >= {"workflow.started", "workflow.finished"}

    run(scenario())


def test_approvals_wait_for_the_dashboard_and_are_resolved_through_the_api(tmp_path):
    def route(messages, tools):
        return "Sent." if tool_outputs(messages) else [("send_mail", {"to": "pepper@example.com"})]

    runtime, api = make(tmp_path, route)

    async def scenario():
        detach = runtime.approvals.attach_approver()  # what an open dashboard stream does
        chat = asyncio.ensure_future(api.dispatch("POST", "/api/chat", body={"text": "mail pepper"}))
        for _ in range(200):
            status, listing = await api.dispatch("GET", "/api/approvals")
            if listing["pending"]:
                break
            await asyncio.sleep(0.01)
        [request] = listing["pending"]
        assert request["principal"] == "jarvis" and "send_mail" in request["summary"]
        assert (await api.dispatch("POST", f"/api/approvals/{request['id']}", body={}))[0] == 400
        assert (await api.dispatch("POST", f"/api/approvals/{request['id']}", body={"approved": True}))[0] == 200
        assert (await api.dispatch("POST", f"/api/approvals/{request['id']}", body={"approved": True}))[0] == 404
        status, reply = await chat
        detach()
        return reply

    assert run(scenario())["text"] == "Sent."
    [call] = [i for i in runtime.engine.invocations() if i["call"]["name"] == "send_mail"]
    assert call["status"] == "ok"


# -- HTTP shell -----------------------------------------------------------------
class Served:
    """A runtime on its own event-loop thread with the ops server in front of it."""

    def __init__(self, tmp_path):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self.loop.run_forever, daemon=True)
        self.thread.start()
        self.runtime, _ = self.on_loop(self._build(tmp_path))
        self.server = OpsServer(self.runtime, port=0, token="test-token")
        self.server.start()

    async def _build(self, tmp_path):
        runtime, api = make(tmp_path)
        await runtime.start()
        return runtime, api

    def on_loop(self, coro):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(10)

    def request(self, method, path, body=None, *, token="test-token", headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=10)
        send = dict(headers or {})
        if token:
            send["Authorization"] = f"Bearer {token}"
        data = None
        if body is not None:
            data, send["Content-Type"] = json.dumps(body), "application/json"
        conn.request(method, path, body=data, headers=send)
        response = conn.getresponse()
        raw = response.read()
        conn.close()
        return response.status, raw, dict(response.getheaders())

    def close(self):
        self.server.stop()
        self.on_loop(self.runtime.close())
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(5)


@pytest.fixture
def served(tmp_path):
    s = Served(tmp_path)
    yield s
    s.close()


def test_http_requires_the_token_and_rejects_foreign_hosts_and_origins(served):
    status, raw, headers = served.request("GET", "/api/state")
    assert status == 200 and json.loads(raw)["counts"]["agents"] == 1
    assert headers["X-Frame-Options"] == "DENY" and "default-src 'self'" in headers["Content-Security-Policy"]
    assert served.request("GET", "/api/state", token=None)[0] == 401
    assert served.request("GET", "/api/state", token="wrong")[0] == 401
    # DNS rebinding: the request reaches loopback but names another host.
    assert served.request("GET", "/api/state", headers={"Host": "evil.example:80"})[0] == 421
    # A page from another site, open in the same browser.
    assert served.request("POST", "/api/chat", {"text": "hi"}, headers={"Origin": "https://evil.example"})[0] == 403
    own = f"http://127.0.0.1:{served.server.port}"
    assert served.request("POST", "/api/chat", {"text": "hi"}, headers={"Origin": own})[0] == 200
    # Bodies must be JSON objects of a sane size.
    conn = http.client.HTTPConnection("127.0.0.1", served.server.port, timeout=5)
    conn.request("POST", "/api/chat", body="text=hi", headers={"Authorization": "Bearer test-token",
                                                                "Content-Type": "application/x-www-form-urlencoded"})
    assert conn.getresponse().status == 415
    conn.close()
    assert served.request("POST", "/api/chat", [1, 2])[0] == 400
    # The token file is private and the URL carries the token only in the fragment.
    token_file = served.runtime.config.home_path / "ops-token"
    assert token_file.read_text() == "test-token" and (token_file.stat().st_mode & 0o077) == 0
    assert served.server.url.split("#")[0].count("token") == 0


def test_static_files_are_served_by_allow_list_only(served):
    status, raw, headers = served.request("GET", "/", token=None)
    assert status == 200 and b"<title>" in raw and headers["Content-Type"].startswith("text/html")
    assert served.request("GET", "/app.js", token=None)[0] == 200
    for path in ("/../api.py", "/..%2Fapi.py", "/server.py", "/static/index.html", "/%2e%2e/%2e%2e/jarvis.py"):
        assert served.request("GET", path, token=None)[0] == 404, path


def test_event_stream_delivers_live_events_and_acts_as_the_approver(served):
    conn = http.client.HTTPConnection("127.0.0.1", served.server.port, timeout=10)
    conn.request("GET", "/api/stream", headers={"Authorization": "Bearer test-token"})
    response = conn.getresponse()
    assert response.status == 200 and response.getheader("Content-Type").startswith("text/event-stream")
    for _ in range(100):
        if served.runtime.approvals.has_approver:
            break
        threading.Event().wait(0.02)
    assert served.runtime.approvals.has_approver
    served.request("POST", "/api/chat", {"text": "hello"})
    seen = []
    while "turn.end" not in seen:
        line = response.fp.readline().decode()
        if line.startswith("data: "):
            seen.append(json.loads(line[6:])["type"])
    assert "task.started" in seen and "turn.start" in seen
    response.close()
    conn.close()
    # Dropping the stream releases the approver slot, so approvals fail closed again.
    served.runtime.obs.emit("nudge", {})
    for _ in range(200):
        if not served.runtime.approvals.has_approver:
            break
        served.runtime.obs.emit("nudge", {})
        threading.Event().wait(0.02)
    assert not served.runtime.approvals.has_approver
