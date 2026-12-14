"""The inference gateway against a real HTTP runtime on loopback: streaming, tools, fallback, escalation, policy, audit."""

import asyncio
import hashlib
import json
import os
import stat
import sys

import pytest

from jarvis_ai.contracts import ModelUnavailable, OfflineViolation
from jarvis_ai.providers.process import ManagedRuntimes, free_port
from jarvis_core.errors import Cancelled, NotFound, PermissionDenied, SchemaValidationError
from tests.ai.fake_server import Fail, FakeServer
from tests.ai.helpers import FakeSmi, OPERATOR, collect, gguf_bytes, gpu, llama_meta, make_ai, model
from tests.pantheon.helpers import node, who
from tests.support import RoutedLLM

USER = [{"role": "user", "content": "hello"}]
TOOLS = [{"type": "function", "function": {"name": "get_time", "description": "Current time", "parameters": {
    "type": "object", "properties": {"zone": {"type": "string"}}}}}]


async def served(tmp_path, models, *, name="vllm", **kwargs):
    server = FakeServer(models, chunk_delay=kwargs.pop("chunk_delay", 0.0))
    rt, ai, events = make_ai(tmp_path, **kwargs)
    await rt.start()
    ai.add_runtime(name, "vllm", server.endpoint, by=OPERATOR)
    await ai.sync_runtime(name, by=OPERATOR)
    return server, rt, ai, events


def test_streams_from_a_registered_runtime_and_records_what_ran(tmp_path):
    async def go():
        server, rt, ai, events = await served(tmp_path, {"big": lambda body: "The answer is forty-two."})
        assert ai.registry.get("vllm/big").runtime["provider"] == "vllm"
        text, calls, used = await collect(rt.llm.chat(USER, model="vllm/big", options={"temperature": 0.2, "max_tokens": 64}))
        assert (text, calls, used) == ("The answer is forty-two.", [], "vllm/big")
        sent = server.chats("big")[0]
        assert sent["temperature"] == 0.2 and sent["max_tokens"] == 64 and sent["stream"] is True
        record = ai.gateway.recent[-1]
        assert record["status"] == "ok" and record["completion_tokens"] == 7 and record["ttft_ms"] is not None and record["scope"] == "loopback"
        assert ai.registry.get("vllm/big").status == "idle" and ai.resources.snapshot()["slots"][0]["external"] is True
        # The audit trail says what ran and for whom — never the prompt or the answer.
        audit = rt.pantheon.governance.ledger.query(kind="ai.inference")[-1]
        assert audit["data"]["model"] == "vllm/big" and "hello" not in json.dumps(audit) and "forty-two" not in json.dumps(audit)
        assert [t for t, _ in events if t.startswith("ai.inference")] == ["ai.inference.start", "ai.inference.end"]
        # The model named in configuration still answers exactly as before the gateway existed.
        assert (await collect(rt.llm.chat(USER, model=rt.model)))[0] == "base model answer" and len(rt.llm.calls) == 1
        await rt.close()
        server.close()
    asyncio.run(go())


def test_tool_calls_native_and_emulated(tmp_path):
    async def go():
        replies = {"plain": lambda body: '[get_time(zone="UTC")]', "tooled": lambda body: [("get_time", {"zone": "CET"})]}
        server, rt, ai, _ = await served(tmp_path, replies)
        ai.registry.update("vllm/tooled", {"capabilities": ["chat", "streaming", "tools"]}, by=OPERATOR)
        assert await rt.llm.tool_protocol("vllm/plain") == "bracket" and await rt.llm.tool_protocol("vllm/tooled") == "native"
        text, calls, _ = await collect(rt.llm.chat(USER, model="vllm/plain", tools=TOOLS, protocol="bracket"))
        assert text == "" and [(c["name"], c["args"]) for c in calls] == [("get_time", {"zone": "UTC"})]
        sent = server.chats("plain")[0]
        assert "tools" not in sent and "get_time" in sent["messages"][0]["content"]  # described in the prompt, never streamed as speech
        text, calls, _ = await collect(rt.llm.chat(USER, model="vllm/tooled", tools=TOOLS, protocol="native"))
        assert [(c["name"], c["args"]) for c in calls] == [("get_time", {"zone": "CET"})]
        assert server.chats("tooled")[0]["tools"] == TOOLS
        await rt.close()
        server.close()
    asyncio.run(go())


def test_failure_falls_back_to_the_next_local_model_only(tmp_path):
    async def go():
        def broken(body):
            raise Fail(500, "CUDA out of memory. Tried to allocate 2.00 GiB")
        server, rt, ai, events = await served(tmp_path, {"small": broken, "big": lambda body: "from big"})
        ai.assignments.set_workload("general", {"model": "vllm/small", "fallback": ["vllm/big"]}, by=OPERATOR)
        text, _, used = await collect(rt.llm.chat(USER, model="@workload/general"))
        assert (text, used) == ("from big", "vllm/big") and ai.gateway.totals["fallbacks"] == 1
        fallback = next(d for t, d in events if t == "ai.inference.fallback")
        assert fallback["from"] == "vllm/small" and fallback["to"] == "vllm/big" and ai.resources.stats["oom"] == 1
        # With no working candidate the request fails; nothing else is tried.
        ai.assignments.set_workload("general", {"model": "vllm/small"}, by=OPERATOR)
        ai.registry.quarantine("vllm/big", "test", by=OPERATOR)
        ai.registry.quarantine(ai.default_model, "test", by=OPERATOR)
        with pytest.raises(ModelUnavailable):
            await collect(rt.llm.chat(USER, model="@workload/general"))
        await rt.close()
        server.close()
    asyncio.run(go())


def test_escalates_on_failed_checks_not_on_self_reported_confidence(tmp_path):
    async def go():
        replies = {"small": lambda body: "I am 100% confident: the result is fine.", "big": lambda body: '{"ok": true, "items": 3}'}
        server, rt, ai, events = await served(tmp_path, replies)
        ai.registry.update("vllm/small", {"quality": 0.3}, by=OPERATOR)
        ai.registry.update("vllm/big", {"quality": 0.9}, by=OPERATOR)
        ai.assignments.set_workload("general", {"model": "vllm/small", "fallback": ["vllm/big"]}, by=OPERATOR)
        schema = {"type": "object", "required": ["ok"], "properties": {"ok": {"type": "boolean"}}}
        result = await ai.gateway.generate(USER, model="@workload/general", expect={"schema": schema})
        assert result["escalated"] and result["model"] == "vllm/big" and result["issues"] == []
        assert [a["model"] for a in result["attempts"]] == ["vllm/small", "vllm/big"] and result["attempts"][0]["issues"]
        retry = server.chats("big")[0]["messages"]
        assert "rejected" in retry[-1]["content"]  # the stronger model is told what failed, in a compact context
        assert next(d for t, d in events if t == "ai.inference.escalated")["to"] == "vllm/big"
        outcomes = {(o["workload"], o["model"]): o for o in ai.escalation.outcomes()}
        assert outcomes[("general", "vllm/small")]["failed"] == 1 and outcomes[("general", "vllm/big")]["ok"] == 1
        # An independent judge can reject an answer that passes the structural checks.
        judged = await ai.gateway.generate(USER, model="vllm/big", evaluate=lambda text: ["APOLLO: unsupported claim"])
        assert judged["issues"] == ["APOLLO: unsupported claim"] and not judged["escalated"]
        await rt.close()
        server.close()
    asyncio.run(go())


def test_embeddings_rerank_speech_and_images_share_the_gateway(tmp_path):
    async def go():
        server, rt, ai, _ = await served(tmp_path, {"bge-embed": None, "bge-rerank": None, "whisper-large-v3": None, "piper-tts": None,
                                                   "sdxl-diffusion": None, "llava-vision": lambda body: "a red cube"})
        kinds = {m.name: m.category for m in ai.registry.list()}
        assert kinds["bge-embed"] == "embedding" and kinds["bge-rerank"] == "reranker" and kinds["whisper-large-v3"] == "asr"
        embedded = await ai.gateway.embed(["ab", "abcd"])
        assert embedded["model"] == "vllm/bge-embed" and [v[0] for v in embedded["vectors"]] == [2.0, 4.0]
        ranked = await ai.gateway.rerank("gpu memory", ["about cats", "gpu memory pressure", "memory"])
        assert [r["index"] for r in ranked["results"]] == [1, 2, 0]
        heard = await ai.gateway.transcribe(b"RIFF....", language="de", timestamps=True)
        assert heard["text"] == "guten morgen" and heard["segments"][0]["end"] == 0.8 and heard["model"] == "vllm/whisper-large-v3"
        spoken = await ai.gateway.synthesize("Guten Morgen", voice="thorsten")
        assert spoken["audio"] == b"RIFFGuten Morgen" and spoken["model"] == "vllm/piper-tts"
        seen = await ai.gateway.describe([b"\x89PNG"], "What is this?")
        assert seen["text"] == "a red cube" and seen["model"] == "vllm/llava-vision"
        image = await ai.gateway.generate_image("a lighthouse", parameters={"steps": 20, "seed": 7})
        assert image["images"] == [b"PNG:a lighthouse"] and server.requests[-1][1]["seed"] == 7
        assert {r["kind"] for r in ai.gateway.recent} >= {"embed", "rerank", "transcribe", "synthesize", "describe", "generate_image"}
        await rt.close()
        server.close()
    asyncio.run(go())


def test_cancellation_stops_generation_at_the_runtime(tmp_path):
    async def go():
        server, rt, ai, _ = await served(tmp_path, {"slow": lambda body: "word " * 400}, chunk_delay=0.02)
        task = asyncio.ensure_future(collect(rt.llm.chat(USER, model="vllm/slow")))
        for _ in range(200):
            await asyncio.sleep(0.01)
            if ai.gateway.active:
                break
        await asyncio.sleep(0.08)
        assert ai.gateway.cancel(next(iter(ai.gateway.active)))
        with pytest.raises(Cancelled):
            await task
        assert ai.gateway.recent[-1]["status"] == "cancelled" and ai.gateway.totals["cancelled"] == 1
        assert ai.registry.get("vllm/slow").status == "idle"  # the slot was given back
        for _ in range(100):
            if server.disconnects:
                break
            await asyncio.sleep(0.02)
        assert server.disconnects == 1  # the server stopped producing: the connection was closed under it
        await rt.close()
        server.close()
    asyncio.run(go())


def test_offline_strict_fails_closed(tmp_path):
    async def go():
        rt, ai, events = make_ai(tmp_path)
        await rt.start()
        with pytest.raises(OfflineViolation):  # external runtimes are refused unless the operator enabled them
            ai.add_runtime("cloud", "vllm", "http://203.0.113.9:8000", by=OPERATOR)
        ai.configure({"allow_external": True}, by=OPERATOR)
        ai.add_runtime("cloud", "vllm", "http://203.0.113.9:8000", by=OPERATOR)
        ai.registry.register(model("cloud-llm", runtime={"backend": "vllm", "provider": "cloud", "served_name": "x"}), by=OPERATOR)
        ai.assignments.set_workload("general", {"model": "cloud-llm"}, by=OPERATOR)
        with pytest.raises(PermissionDenied):
            ai.configure({"offline_strict": True}, by="jarvis")  # no agent can change the mode
        ai.configure({"offline_strict": True}, by=OPERATOR)
        assert ai.policy.mode() == {"offline_strict": True, "allow_external": False, "allow_downloads": False, "approved_sources": []}
        assert ai.router.profile == "offline_strict"
        # Asked for by name: refused, and nothing was sent anywhere.
        with pytest.raises(OfflineViolation):
            await collect(rt.llm.chat(USER, model="cloud-llm"))
        assert rt.llm.calls == [] and ai.gateway.totals["blocked"] == 1
        # Assigned to a workload: the request is served by a local model instead, and the refusal is on record.
        text, _, used = await collect(rt.llm.chat(USER, model="@workload/general"))
        assert text == "base model answer" and used == ai.default_model
        # A name nobody registered is not passed along to whatever might accept it.
        with pytest.raises(ModelUnavailable):
            await collect(rt.llm.chat(USER, model="gpt-something"))
        # With no local model left the request fails; it is not forwarded.
        ai.registry.quarantine(ai.default_model, "test", by=OPERATOR)
        with pytest.raises(OfflineViolation):
            await collect(rt.llm.chat(USER, model="@workload/general"))
        assert len(rt.llm.calls) == 1
        blocked = rt.pantheon.governance.ledger.query(kind="ai.security.blocked")
        assert len(blocked) >= 3 and blocked[0]["actor"] == "ares"
        # Tools that reach the network are off too, for every principal.
        guard = next(g for g in rt.engine.guards if type(g).__name__ == "OfflineGuard")
        with pytest.raises(PermissionDenied):
            await guard.before_tool(None, rt.registry.spec(NETWORK_TOOL), "jarvis", {})
        with pytest.raises(OfflineViolation):
            await ai.acquire("https://models.example.org/m.gguf", sha256="0" * 64, by=OPERATOR)
        await rt.close()
    asyncio.run(go())


NETWORK_TOOL = "get_weather_report"


def test_unregistered_names_reach_the_default_runtime_unless_offline(tmp_path):
    async def go():
        seen = []
        rt, ai, _ = make_ai(tmp_path, llm=RoutedLLM(lambda messages, tools: "legacy"))
        original = rt.llm._default_client.chat

        def chat(messages, *, model, **kwargs):
            seen.append(model)
            return original(messages, model=model, **kwargs)
        rt.llm._default_client.chat = chat
        await rt.start()
        assert (await collect(rt.llm.chat(USER, model="llama3.2:3b")))[0] == "legacy" and seen == ["llama3.2:3b"]
        await rt.close()
    asyncio.run(go())


def test_acquisition_is_separate_gated_and_verified(tmp_path):
    async def go():
        rt, ai, events = make_ai(tmp_path)
        await rt.start()
        payload = gguf_bytes(llama_meta(name="Tiny"))
        digest = hashlib.sha256(payload).hexdigest()
        url = "https://models.example.org/tiny.Q4_K_M.gguf"

        def fetch(source, destination):
            with open(destination, "wb") as handle:
                handle.write(payload)

        with pytest.raises(OfflineViolation):  # off by default
            await ai.acquire(url, sha256=digest, by=OPERATOR, fetch=fetch)
        ai.configure({"allow_downloads": True, "approved_sources": ["example.org"]}, by=OPERATOR)
        with pytest.raises(PermissionDenied):
            await ai.acquire(url, sha256=digest, by="hephaestus", fetch=fetch)
        with pytest.raises(OfflineViolation):
            await ai.acquire("https://evil.test/tiny.gguf", sha256=digest, by=OPERATOR, fetch=fetch)
        with pytest.raises(SchemaValidationError):
            await ai.acquire("https://models.example.org/model.pt", sha256=digest, by=OPERATOR, fetch=fetch)
        with pytest.raises(SchemaValidationError):  # wrong contents are discarded, not registered
            await ai.acquire(url, sha256="1" * 64, by=OPERATOR, fetch=fetch)
        assert not any(name.endswith(".gguf") for name in os.listdir(ai.model_dirs[0]))
        done = await ai.acquire(url, sha256=digest, by=OPERATOR, fetch=fetch)
        assert len(done["added"]) == 1 and ai.registry.get(done["added"][0]).format == "gguf"
        assert [t for t, _ in events if t.startswith("ai.acquire")][-2:] == ["ai.acquire.started", "ai.acquire.completed"]
        await rt.close()
    asyncio.run(go())


def test_each_pantheon_agent_uses_its_assigned_model(tmp_path):
    async def go():
        base_saw = []

        def base(messages, tools):
            base_saw.append(who(messages))
            return "base model answer"
        server, rt, ai, _ = await served(tmp_path, {"sage": lambda body: "ATHENA's reasoning, from the sage model"}, llm=RoutedLLM(base))
        assert rt.agent_templates.get("athena").model == "@agent/athena"
        with pytest.raises(PermissionDenied):
            ai.assignments.set_agent("athena", {"primary": "vllm/sage"}, by="athena")  # no agent picks its own model
        with pytest.raises(NotFound):
            ai.assignments.set_agent("athena", {"primary": "no-such-model"}, by=OPERATOR)
        ai.assignments.set_agent("athena", {"primary": "vllm/sage", "fallback": ai.default_model, "parameters": {"temperature": 0.1}}, by=OPERATOR)
        mission = await rt.pantheon.mission({"intent": "weigh the options", "plan": [node("a", "athena"), node("b", "hera")]}, by=OPERATOR)
        assert mission["status"] == "completed"
        sage = server.chats("sage")
        assert sage and all(any("You are ATHENA" in m["content"] for m in c["messages"] if m["role"] == "system") for c in sage) and sage[0]["temperature"] == 0.1
        assert "athena" not in base_saw and "hera" in base_saw
        ledger = rt.pantheon.governance.ledger
        assert {r["data"]["model"] for r in ledger.query(kind="ai.inference", actor="athena")} == {"vllm/sage"}
        assert {r["data"]["model"] for r in ledger.query(kind="ai.inference", actor="hera")} == {ai.default_model}
        # The runtime goes away: ATHENA keeps working on her fallback, still locally.
        server.close()
        ai.registry.transition("vllm/sage", "unloading")
        ai.registry.transition("vllm/sage", "available")
        ai.resources._slots.pop("vllm/sage", None)
        mission = await rt.pantheon.mission({"intent": "weigh the options again", "plan": [node("a", "athena")]}, by=OPERATOR)
        assert mission["status"] == "completed" and "athena" in base_saw
        await rt.close()
    asyncio.run(go())


def test_gpu_pressure_reaches_poseidon_and_the_ledger(tmp_path):
    async def go():
        smi = FakeSmi(gpu(util=20))
        rt, ai, events = make_ai(tmp_path, smi=smi, pantheon={"max_branches": 4})
        await rt.start()
        capacity = rt.pantheon.capacity
        assert capacity.throttle() == 4 and capacity.snapshot()["effective"] == 4
        smi.rows[0] = gpu(used=23000, util=20)
        ai.monitor.sample()
        assert capacity.throttle() == 2  # memory is nearly full: half the parallelism
        smi.rows[0] = gpu(used=23000, util=99)
        ai.monitor.sample()
        assert capacity.throttle() == 1 and "ai.gpu.saturated" in [t for t, _ in events]
        smi.rows[0] = gpu(util=20)
        ai.monitor.sample()
        assert capacity.throttle() == 4
        ai.registry.register(model("suspect"), by=OPERATOR)
        ai.registry.quarantine("suspect", "checksum mismatch", by=OPERATOR)
        entry = rt.pantheon.governance.ledger.query(kind="ai.model.quarantined")[-1]
        assert entry["actor"] == "ares" and entry["data"]["reason"] == "checksum mismatch"
        assert rt.pantheon.governance.ledger.query(kind="ai.settings.changed") == []
        ai.configure({"profile": "quality"}, by=OPERATOR)
        assert rt.pantheon.governance.ledger.query(kind="ai.settings.changed")[-1]["actor"] == OPERATOR
        await rt.close()
    asyncio.run(go())


SERVER = '''#!{python}
import json, sys
from http.server import BaseHTTPRequestHandler, HTTPServer
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        body = json.dumps({{"data": [{{"id": "local"}}]}}).encode()
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
HTTPServer(("127.0.0.1", int(sys.argv[sys.argv.index("--port") + 1])), H).serve_forever()
'''


def test_runtime_processes_start_only_from_approved_launchers(tmp_path):
    async def go():
        launcher = tmp_path / "bin" / "llama-server"
        launcher.parent.mkdir()
        launcher.write_text(SERVER.format(python=sys.executable))
        launcher.chmod(launcher.stat().st_mode | stat.S_IEXEC)
        rt, ai, events = make_ai(tmp_path / "home", allow_launch=True)
        await rt.start()
        port = free_port()
        with pytest.raises(PermissionDenied):
            await ai.runtimes.start("x", [str(launcher), "--port", str(port)], port=port, by_admin=False)
        with pytest.raises(PermissionDenied):
            await ai.runtimes.start("x", [sys.executable, "-c", "print(1)"], port=port, by_admin=True)
        status = await ai.runtimes.start("llama", [str(launcher), "--port", str(port)], port=port, by_admin=True, devices=["0"], wait_s=20)
        assert status["running"] and status["endpoint"] == f"http://127.0.0.1:{port}" and status["devices"] == ["0"]
        ai.add_runtime("llama", "llama.cpp", status["endpoint"], by=OPERATOR)
        assert (await ai.sync_runtime("llama", by=OPERATOR))["added"] == ["llama/local"]
        assert next(h for h in await ai.health() if h["name"] == "llama")["ok"]
        await rt.close()  # shutting down stops what was started
        assert ai.runtimes.status("llama")["running"] is False
        locked = ManagedRuntimes(make_ai(tmp_path / "other")[1].cfg, str(tmp_path), rt.obs)
        with pytest.raises(PermissionDenied):
            await locked.start("x", [str(launcher), "--port", str(port)], port=port, by_admin=True)
    asyncio.run(go())
