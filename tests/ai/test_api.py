"""The Local AI studio's API: what it shows is what the kernel holds, and every control acts on the real services."""

import asyncio
import base64
import json

from jarvis_ops import ControlAPI
from tests.ai.fake_server import FakeServer
from tests.ai.helpers import FakeSmi, OPERATOR, gguf_bytes, gpu, llama_meta, make_ai, write
from tests.ai.test_modalities import tone


async def studio(tmp_path, models=None, **kwargs):
    server = FakeServer(models or {"big": lambda body: "a long and thoughtful answer", "tiny": lambda body: "ok"})
    rt, ai, events = make_ai(tmp_path, **kwargs)
    await rt.start()
    return server, rt, ai, events, ControlAPI(rt).dispatch


def test_overview_hardware_models_and_lifecycle_controls(tmp_path):
    async def go():
        write(tmp_path / "models" / "phi.Q4_K_M.gguf", gguf_bytes(llama_meta(name="Phi")))
        write(tmp_path / "models" / "old.pt", b"\x80\x04pickle")
        server, rt, ai, events, call = await studio(tmp_path, smi=FakeSmi(gpu(total=24000, used=3000, util=35, temp=61)))
        status, overview = await call("GET", "/api/ai")
        assert status == 200 and overview["mode"]["offline_strict"] is False and overview["counts"]["llm"] >= 2
        assert overview["last_scan"]["added"] and overview["last_scan"]["quarantined"]
        status, hardware = await call("GET", "/api/ai/hardware")
        card = hardware["gpus"][0]
        assert card["name"].startswith("NVIDIA") and card["memory_used_mb"] == 3000 and hardware["profiles"][0]["usableMB"] > 0
        assert hardware["history"] and hardware["thresholds"]["vram_reserve_mb"] == 512 and hardware["pressure"]["vram"] is False
        status, listing = await call("GET", "/api/ai/models")
        by_name = {m["name"]: m for m in listing["models"]}
        phi, unsafe = by_name["Phi"], by_name["old"]
        assert phi["status"] == "available" and phi["fit"]["basis"] == "estimated" and phi["estimate"]["planMB"] > 0
        assert unsafe["status"] == "quarantined" and unsafe["format"] == "pickle"
        status, refused = await call("POST", "/api/ai/model/release", body={"id": unsafe["id"]})
        assert status == 403 and "never released" in refused["error"]["message"]
        status, checked = await call("POST", "/api/ai/model/validate", body={"id": phi["id"]})
        assert checked["problem"] is None and ai.registry.get(phi["id"]).files["sha256"]
        status, detail = await call("POST", "/api/ai/model/alias", body={"id": phi["id"], "alias": "small"})
        assert detail["aliases"] == ["small"] and (await call("GET", "/api/ai/model", {"id": "small"}))[1]["id"] == phi["id"]
        status, detail = await call("POST", "/api/ai/model/update", body={"id": phi["id"], "changes": {"quality": 0.8}})
        assert detail["quality"] == 0.8 and len(detail["versions"]) >= 2
        status, detail = await call("POST", "/api/ai/model/rollback", body={"id": phi["id"], "revision": detail["versions"][-1]["revision"]})
        assert detail["quality"] != 0.8
        status, detail = await call("POST", "/api/ai/model/quarantine", body={"id": phi["id"], "reason": "suspicious"})
        assert detail["status"] == "quarantined"
        assert (await call("POST", "/api/ai/model/telepathy", body={"id": phi["id"]}))[0] == 404
        ledger = rt.pantheon.governance.ledger
        assert {r["data"]["action"] for r in ledger.query(kind="operator.action")} >= {"ai.model.validate", "ai.model.quarantine", "ai.model.update"}
        state = (await call("GET", "/api/state"))[1]["ai"]
        assert state["models"] == len(listing["models"]) and state["mode"]["offline_strict"] is False
        await rt.close()
        server.close()
    asyncio.run(go())


def test_runtimes_assignments_route_preview_and_manual_load(tmp_path):
    async def go():
        server, rt, ai, events, call = await studio(tmp_path)
        status, added = await call("POST", "/api/ai/runtimes", body={"name": "vllm", "backend": "vllm", "endpoint": server.endpoint})
        assert status == 200 and added["sync"]["added"] == ["vllm/big", "vllm/tiny"]
        status, runtimes = await call("GET", "/api/ai/runtimes")
        row = next(r for r in runtimes["runtimes"] if r["name"] == "vllm")
        assert row["ok"] and row["models"] == ["big", "tiny"] and runtimes["allow_launch"] is False
        status, refused = await call("POST", "/api/ai/runtimes/x/launch", body={"model": "vllm/big", "backend": "llama-cpp"})
        assert status == 403  # starting processes is off unless the operator's configuration allows it
        status, refused = await call("POST", "/api/ai/runtimes", body={"name": "cloud", "endpoint": "https://api.example.com"})
        assert status == 403 and refused["error"]["code"] == "offline_violation"

        status, page = await call("GET", "/api/ai/assignments")
        assert len(page["agents"]) == 10 and page["assignments"] == {"workloads": {}, "agents": {}} and "athena" in page["recommended"]["agents"]
        status, page = await call("POST", "/api/ai/assignments/agent", body={"agent": "athena", "entry": {"primary": "vllm/big", "fast": "vllm/tiny"}})
        assert page["assignments"]["agents"]["athena"]["primary"] == "vllm/big" and page["effective"]["athena"][0]["model"] == "vllm/big"
        status, bad = await call("POST", "/api/ai/assignments/agent", body={"agent": "athena", "entry": {"primary": "ghost"}})
        assert status == 404
        status, preview = await call("POST", "/api/ai/route", body={"model": "@agent/athena", "text": "hi", "purpose": "wrap_up"})
        assert preview["candidates"][0]["model"] == "vllm/tiny" and preview["workload"] == "fast" and not server.chats()  # explained, not run
        status, page = await call("POST", "/api/ai/assignments/recommended", body={})
        assert set(page["assignments"]["agents"]) == set(page["agents"]) and page["assignments"]["workloads"]["general"]["model"]
        first = page["history"][-1]["version"]
        status, page = await call("POST", "/api/ai/assignments/rollback", body={"version": first})
        assert list(page["assignments"]["agents"]) == ["athena"]

        status, detail = await call("POST", "/api/ai/model/load", body={"id": "vllm/big"})
        assert status == 200 and detail["status"] == "loaded" and detail["slot"]["external"] is True and "athena:primary" in detail["assigned_to"]
        status, detail = await call("POST", "/api/ai/model/pin", body={"id": "vllm/big"})
        assert detail["slot"]["pinned"] is True
        status, detail = await call("POST", "/api/ai/model/unload", body={"id": "vllm/big"})
        assert detail["status"] == "available" and detail["slot"] is None
        assert (await call("DELETE", "/api/ai/runtimes/vllm"))[0] == 200 and "vllm" not in ai.gateway.providers
        await rt.close()
        server.close()
    asyncio.run(go())


def test_offline_switch_speech_studio_benchmarks_and_documents(tmp_path):
    async def go():
        models = {"quick": lambda body: "ok " * 20, "whisper-large-v3": None, "piper-tts": None, "bge-rerank": None, "llava-vision": lambda body: "a quay"}
        server, rt, ai, events, call = await studio(tmp_path, models)
        server.speech = lambda body: tone(0.4)
        await call("POST", "/api/ai/runtimes", body={"name": "local", "backend": "vllm", "endpoint": server.endpoint})

        status, mode = await call("POST", "/api/ai/settings", body={"offline_strict": True, "profile": "quality"})
        assert status == 200 and mode["offline_strict"] is True and (await call("GET", "/api/ai"))[1]["profile"] == "offline_strict"
        assert (await call("POST", "/api/ai/settings", body={"offline_strict": "yes"}))[0] == 400
        status, refused = await call("POST", "/api/ai/acquire", body={"url": "https://models.example.org/m.gguf", "sha256": "0" * 64})
        assert status == 403 and refused["error"]["code"] == "offline_violation"
        assert (await call("GET", "/api/ai"))[1]["violations"][-1]["kind"] == "download"

        status, speech = await call("GET", "/api/ai/speech")
        assert [m["id"] for m in speech["asr"]] == ["local/whisper-large-v3"] and speech["active"]["name"] == "default" and len(speech["pipeline"]) == 9
        status, saved = await call("POST", "/api/ai/speech/profiles", body={"name": "deutsch", "values": {"language": "de", "silence_ms": 800}})
        status, active = await call("POST", "/api/ai/speech/profiles/deutsch/activate", body={})
        assert active["name"] == "deutsch" and (await call("GET", "/api/ai/speech"))[1]["endpointing"]["min_silence_duration"] == 0.8
        status, spoken = await call("POST", "/api/ai/speech/synthesize", body={"text": "Guten Morgen"})
        assert status == 200 and base64.b64decode(spoken["audio"])[:4] == b"RIFF" and spoken["model"] == "local/piper-tts" and spoken["ms"] >= 0
        status, heard = await call("POST", "/api/ai/speech/transcribe", body={"audio": base64.b64encode(tone(0.4, 16000)).decode()})
        assert heard["text"] == "guten morgen" and heard["segments"] and b'name="language"\r\n\r\nde' in server.requests[-1][1]["_raw"]
        assert (await call("POST", "/api/ai/speech/transcribe", body={"audio": "not base64!"}))[0] == 400

        status, started = await call("POST", "/api/ai/benchmarks", body={"model": "local/quick", "repetitions": 1, "prompts": ["short"], "max_tokens": 32})
        assert started == {"started": "local/quick"}
        for _ in range(400):
            status, page = await call("GET", "/api/ai/benchmarks")
            if page["jobs"] and page["jobs"][0]["state"] != "running":
                break
            await asyncio.sleep(0.01)
        assert page["jobs"][0]["state"] == "completed" and page["history"][0]["basis"] == "measured"
        assert page["compare"]["generation"][0]["measured"]["tokens_per_s"] > 0 and page["compare"]["generation"][0]["estimated"]["planMB"] >= 0

        status, seen = await call("POST", "/api/ai/vision", body={"image": base64.b64encode(b"\x89PNG....").decode(), "task": "describe"})
        assert seen["text"] == "a quay" and seen["trust"] == "untrusted"
        status, stored = await call("POST", "/api/ai/documents", body={"text": "The east gate opens at six. " * 12, "source": "gates.md"})
        assert status == 200 and stored["chunks"] >= 1
        status, found = await call("POST", "/api/ai/retrieve", body={"query": "when does the east gate open"})
        assert found["passages"][0]["source"] == "gates.md" and found["passages"][0]["trust"] == "untrusted"

        status, live = await call("GET", "/api/ai/inference")
        assert live["active"] == [] and live["totals"]["requests"] >= 4 and "hello" not in json.dumps(live)
        assert (await call("POST", "/api/ai/inference/inf_nope/cancel", body={}))[0] == 404
        actions = {r["data"]["action"] for r in rt.pantheon.governance.ledger.query(kind="operator.action", limit=500)}
        assert actions >= {"ai.settings", "ai.acquire", "ai.voice.save", "ai.benchmark", "ai.document.ingest"}
        await rt.close()
        server.close()
    asyncio.run(go())


def test_a_recommended_plan_is_one_reversible_version_and_measurements_outrank_guesses(tmp_path):
    async def go():
        from tests.ai.helpers import make_ai, model

        runtime, ai, _ = make_ai(tmp_path)
        ai.registry.register(model("small-unmeasured", size_mb=2000), by=OPERATOR)
        ai.registry.register(model("measured", size_mb=9000), by=OPERATOR)
        ai.registry.record_benchmark("measured", "generation", {"tokens_per_s": 60.0})
        assert ai.router._speed(ai.registry.get("measured")) > ai.router._speed(ai.registry.get("small-unmeasured"))
        before = len(ai.assignments.history())
        version = ai.assignments.apply(ai.router.recommend(["zeus", "athena"]), by=OPERATOR, note="recommended assignments")
        assert len(ai.assignments.history()) == before + 1
        assert ai.assignments.get()["workloads"]["fast"]["model"] == "measured"
        ai.assignments.set_agent("zeus", None, by=OPERATOR)
        ai.assignments.rollback(version, by=OPERATOR)
        assert "zeus" in ai.assignments.get()["agents"]
        await runtime.close()

    asyncio.run(go())


def test_knowledge_media_and_spatial_routes(tmp_path):
    import base64

    import numpy as np

    from jarvis_ai.speech import wav_bytes

    async def go():
        server, rt, ai, events, call = await studio(tmp_path)
        status, added = await call("POST", "/api/ai/documents", body={"source": "cranes.md", "text": "Crane Three is maintained by Nordhaven Services."})
        assert status == 200 and added["graph"] == {"entities": 2, "relations": 1, "method": "pattern"}
        status, totals = await call("GET", "/api/ai/graph")
        assert (totals["entities"], totals["relations"]) == (2, 1) and totals["retrieval"]["ingested_chunks"] == 1
        status, about = await call("GET", "/api/ai/graph", query={"entity": "crane three"})
        assert about["entity"]["name"] == "Crane Three" and about["relations"][0]["object"] == "Nordhaven Services"
        status, reached = await call("GET", "/api/ai/graph", query={"q": "who maintains Crane Three?"})
        assert reached["facts"][0]["predicate"] == "is maintained by"
        status, found = await call("POST", "/api/ai/retrieve", body={"query": "Crane Three", "hops": 2})
        assert found["graph"]["facts"] and found["passages"][0]["source"] == "cranes.md"
        status, plain = await call("POST", "/api/ai/retrieve", body={"query": "Crane Three", "graph": False})
        assert plain["graph"] is None
        status, rebuilt = await call("POST", "/api/ai/reindex", body={})
        assert status == 200 and rebuilt["graph_entries_pruned"] == 0

        cube = "\n".join(f"v {x} {y} {z}" for x in (0, 1) for y in (0, 1) for z in (0, 1)) + "\nf 1 2 4 3\n"
        status, mesh = await call("POST", "/api/ai/spatial/mesh", body={"file": base64.b64encode(cube.encode()).decode(), "format": "obj"})
        assert status == 200 and mesh["triangles"] == 2 and mesh["watertight"] is False and mesh["volume"] is None
        scene = {"geometries": [{"uuid": "g", "type": "BoxGeometry", "width": 1, "height": 1, "depth": 1}],
                 "object": {"type": "Scene", "children": [{"type": "Mesh", "name": "Box", "geometry": "g"}]}}
        status, layout = await call("POST", "/api/ai/spatial/scene", body={"scene": scene})
        assert layout["objects"][0]["size"] == [1.0, 1.0, 1.0]
        schema = {"parameters": {"width": {"type": "number", "min": 1, "max": 10}}, "constraints": [{"expr": "width <= 5"}]}
        status, checked = await call("POST", "/api/ai/spatial/configuration", body={"schema": schema, "values": {"width": 8}})
        assert checked["valid"] is False and checked["suggestions"][0]["to"] <= 5
        assert (await call("POST", "/api/ai/spatial/teleport", body={}))[0] == 404

        tone = wav_bytes((0.3 * np.sin(np.arange(8000) / 8)).astype(np.float32), 16000)
        status, heard = await call("POST", "/api/ai/audio", body={"audio": base64.b64encode(tone).decode(), "task": "profile"})
        assert status == 200 and heard["profile"]["duration_s"] == 0.5
        status, refused = await call("POST", "/api/ai/video", body={"path": "/etc/passwd"})
        assert status == 400  # only files inside the Jarvis home are analysed
        await rt.close()
        server.close()
    asyncio.run(go())
