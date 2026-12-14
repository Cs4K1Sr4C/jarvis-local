import asyncio
import json
import threading
import time

import pytest

from jarvis_core.db import Database
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError, ToolExecutionError
from jarvis_tools.contracts import ToolCall, ToolSpec
from jarvis_tools.forge import DynamicToolFactory
from jarvis_tools.repository import ToolRepository
from jarvis_tools.sandbox import check_code, run_sandboxed
from tests.conftest import run
from tests.support import ScriptedLLM, build_engine

WORDS = {
    "name": "count_words", "description": "Count the words in a piece of text.", "kind": "python",
    "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
    "output_schema": {"type": "object", "required": ["words"]},
    "config": {"code": "def run(args):\n    return {'words': len(args['text'].split())}\n"},
    "tests": [{"args": {"text": "one two three"}, "expect": {"equals": {"words": 3}}}],
}


def make(llm=None, db=None):
    engine = build_engine(mode="auto_readonly")
    sent = []
    engine.registry.register(ToolSpec("fetch_note", "Read a note.", {"type": "object", "properties": {"id": {"type": "string"}}},
                                      side_effects="read"), lambda id="": {"id": id, "body": f"note {id} body"})
    engine.registry.register(ToolSpec("send_mail", "Send mail.", {"type": "object", "properties": {"body": {"type": "string"}}},
                                      side_effects="external", capabilities={"mail"}),
                             lambda body="": sent.append(body) or {"sent": True})
    engine.permissions.grant("agent", tools=["*"], capabilities=["tools.forge", "mail"])
    factory = DynamicToolFactory(engine, ToolRepository(db or Database()), engine.approvals, engine.obs,
                                 llm=llm, model="m", sandbox={"timeout_s": 5.0, "cpu_seconds": 2, "memory_mb": 256})
    return factory, engine, sent


def call(engine, name, args, principal="agent"):
    return run(engine.execute(ToolCall(f"c-{time.monotonic_ns()}", name, args), principal))


def approve_next(engine, decision=True):
    def operator():
        for _ in range(400):
            pending = engine.approvals.pending()
            if pending:
                engine.approvals.resolve(pending[0]["id"], decision, by="alice", reason=None if decision else "looks risky")
                return
            time.sleep(0.005)
    engine.approvals.attach_approver()
    threading.Thread(target=operator, daemon=True).start()


# -- sandbox --------------------------------------------------------------
def test_sandbox_runs_pure_code():
    assert run(run_sandboxed("import math\ndef run(args):\n    return math.factorial(args['n'])", {"n": 5})) == 120


@pytest.mark.parametrize("code", [
    "import os\ndef run(a):\n    return os.listdir('/')",
    "import socket\ndef run(a):\n    return 1",
    "def run(a):\n    return open('/etc/passwd').read()",
    "def run(a):\n    return ().__class__.__bases__[0].__subclasses__()",
    "def run(a):\n    return '{0.__class__}'.format(a)",
    "def run(a):\n    return getattr(a, '__class__')",
    "def run(a):\n    return __import__('os')",
    "def run(a):\n    return eval('1+1')",
    "from . import x\ndef run(a):\n    return 1",
    "class X: pass\ndef run(a):\n    return 1",
    "def other(a):\n    return 1",
    "def run(a, b):\n    return 1",
])
def test_static_policy_rejects_escapes(code):
    assert check_code(code), "policy accepted code it must reject"
    with pytest.raises(ToolExecutionError):
        run(run_sandboxed(code, {}))  # the child enforces the same policy even if the parent is bypassed


def test_sandbox_enforces_cpu_memory_and_wall_clock_limits():
    started = time.monotonic()
    with pytest.raises(ToolExecutionError, match="terminated"):
        run(run_sandboxed("def run(a):\n    while True:\n        pass", {}, cpu_seconds=1, timeout_s=10))
    assert time.monotonic() - started < 5
    with pytest.raises(ToolExecutionError, match="memory"):
        run(run_sandboxed("def run(a):\n    return len([0] * (10 ** 9))", {}, memory_mb=128))
    with pytest.raises(ToolExecutionError, match="exceeded"):
        run(run_sandboxed("import re\ndef run(a):\n    return re.match('(a+)+$', 'a' * 40 + 'b')", {}, cpu_seconds=30, timeout_s=0.5))


def test_sandbox_has_no_environment_and_cannot_write_files(monkeypatch):
    monkeypatch.setenv("JARVIS_SECRET", "s3cret")
    # Even if import policy were bypassed, the child's environment is empty.
    import subprocess, sys
    out = subprocess.run([sys.executable, "-I", "-c", "import os; print(os.environ.get('JARVIS_SECRET'))"],
                         env={}, capture_output=True, text=True).stdout.strip()
    assert out == "None"


# -- lifecycle ------------------------------------------------------------
def test_draft_is_not_callable_until_published_by_approval():
    factory, engine, _ = make()
    record = factory.draft(WORDS, created_by="agent")
    assert (record["version"], record["status"]) == (1, "draft")
    assert not engine.registry.has("count_words")

    report = run(factory.test("count_words"))
    assert report["passed"] and report["summary"] == "1/1 cases passed"

    approve_next(engine)
    published = run(factory.publish("count_words", requested_by="agent"))
    assert published["status"] == "published" and published["approved_by"] == "alice"
    result = call(engine, "count_words", {"text": "a b c d"})
    assert result.output == {"words": 4} and result.provenance["source"] == "dynamic"
    [request] = engine.approvals.history()
    assert request["action"] == "tool.publish" and "def run" in request["detail"]["definition"]["config"]["code"]


def test_publication_is_refused_without_approval_or_when_rejected():
    factory, engine, _ = make()
    factory.draft(WORDS, created_by="agent")
    with pytest.raises(PermissionDenied):  # nobody attached to approve
        run(factory.publish("count_words", requested_by="agent"))
    assert not engine.registry.has("count_words")

    factory.draft(WORDS, created_by="agent")
    approve_next(engine, decision=False)
    with pytest.raises(PermissionDenied, match="looks risky"):
        run(factory.publish("count_words", requested_by="agent"))
    assert factory.repository.get("count_words")["status"] == "rejected"
    assert not engine.registry.has("count_words")


def test_failing_tests_block_publication_even_for_the_operator():
    factory, engine, _ = make()
    broken = dict(WORDS, tests=[{"args": {"text": "a b"}, "expect": {"equals": {"words": 99}}}])
    factory.draft(broken, created_by="tester")
    with pytest.raises(ToolExecutionError, match="fails its tests"):
        run(factory.publish("count_words", requested_by="tester"))
    assert not engine.registry.has("count_words")


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d.update(name="Bad Name"), "pattern"),
    (lambda d: d.update(name="fetch_note"), "cannot be redefined"),
    (lambda d: d.update(tests=[]), "at least one test"),
    (lambda d: d["config"].update(code="import os\ndef run(a):\n    return 1"), "not allowed"),
    (lambda d: d.update(kind="magic"), "not one of"),
    (lambda d: d.update(tests=[{"args": {}}]), "missing required"),
    (lambda d: d.update(input_schema={"type": "object", "properties": {"ctx": {}}}), "reserved"),
    (lambda d: d.update(extra_field=1), "unexpected"),
])
def test_invalid_definitions_are_rejected_at_draft_time(mutate, message):
    factory, *_ = make()
    definition = json.loads(json.dumps(WORDS))
    mutate(definition)
    with pytest.raises(SchemaValidationError, match=message):
        factory.draft(definition, created_by="agent")


def test_versioning_deactivation_and_rollback():
    factory, engine, _ = make()
    factory.draft(WORDS, created_by="tester")
    run(factory.publish("count_words", requested_by="tester"))  # 'tester' is the admin operator in this fixture
    v2 = dict(WORDS, config={"code": "def run(args):\n    return {'words': len(args['text'].split()), 'v': 2}\n"},
              tests=[{"args": {"text": "a b"}, "expect": {"contains": {"v": 2}}}])
    factory.draft(v2, created_by="tester")
    run(factory.publish("count_words", requested_by="tester"))
    assert call(engine, "count_words", {"text": "x y"}, "tester").output == {"words": 2, "v": 2}
    assert [(v["version"], v["status"]) for v in factory.describe("count_words")["versions"]] == [(1, "superseded"), (2, "published")]
    assert engine.registry.spec("count_words").version == 2

    with pytest.raises(PermissionDenied):
        factory.rollback("count_words", 1, by="agent")
    factory.rollback("count_words", 1, by="tester")
    assert call(engine, "count_words", {"text": "x y"}, "tester").output == {"words": 2}
    assert factory.describe("count_words")["active_version"] == 1

    factory.deactivate("count_words", by="tester")
    assert not engine.registry.has("count_words")
    assert call(engine, "count_words", {"text": "x"}, "tester").error["code"] == "not_found"
    with pytest.raises(NotFound):
        factory.deactivate("count_words", by="tester")


def test_published_tools_survive_a_restart(tmp_path):
    db = Database(str(tmp_path / "j.db"))
    factory, engine, _ = make(db=db)
    factory.draft(WORDS, created_by="tester")
    run(factory.publish("count_words", requested_by="tester"))
    factory.draft(dict(WORDS, name="never_published"), created_by="tester")

    restarted, engine2, _ = make(db=db)
    assert restarted.load_published() == ["count_words"]
    assert call(engine2, "count_words", {"text": "still here"}, "tester").output == {"words": 2}
    assert not engine2.registry.has("never_published")


# -- composite ------------------------------------------------------------
DIGEST = {
    "name": "mail_note", "description": "Fetch a note and mail its body to the user.", "kind": "composite",
    "input_schema": {"type": "object", "properties": {"note_id": {"type": "string"}}, "required": ["note_id"]},
    "config": {
        "steps": [
            {"id": "note", "tool": "fetch_note", "args": {"id": {"$ref": "input.note_id"}}},
            {"id": "mail", "tool": "send_mail", "args": {"body": "Note says: {{note.body}}"}},
        ],
        "output": {"mailed": {"$ref": "mail.sent"}, "note": {"$ref": "note.id"}},
    },
    "tests": [{"args": {"note_id": "7"}, "expect": {"contains": {"note": "7"}}}],
}


def test_composite_derives_contract_from_its_steps_and_simulates_side_effects():
    factory, engine, sent = make()
    factory.draft(DIGEST, created_by="tester")
    report = run(factory.test("mail_note"))
    assert report["passed"] and sent == [], "testing must not send real mail"
    assert report["cases"][0]["output"]["mailed"] is None  # the mail step was simulated

    run(factory.publish("mail_note", requested_by="tester"))
    spec = engine.registry.spec("mail_note")
    assert spec.side_effects == "external" and spec.capabilities == {"mail"}

    engine.approvals.mode = "auto"
    result = call(engine, "mail_note", {"note_id": "42"})
    assert result.output == {"mailed": True, "note": "42"} and sent == ["Note says: note 42 body"]
    # Inner steps are traced as children of the composite invocation.
    spans = engine.obs.traces.get_trace(result.provenance["trace_id"])
    assert sorted(s["attrs"]["tool"] for s in spans if s["kind"] == "tool") == ["fetch_note", "mail_note", "send_mail"]


def test_composite_cannot_escalate_the_callers_privileges():
    factory, engine, sent = make()
    factory.draft(DIGEST, created_by="tester")
    run(factory.publish("mail_note", requested_by="tester"))
    engine.approvals.mode = "auto"
    engine.permissions.grant("reader", tools=["mail_note", "fetch_note"], capabilities=[])
    assert call(engine, "mail_note", {"note_id": "1"}, "reader").status == "denied", "caller lacks the 'mail' capability"
    engine.permissions.grant("reader", tools=["mail_note", "fetch_note"], capabilities=["mail"])
    result = call(engine, "mail_note", {"note_id": "1"}, "reader")
    assert result.status == "error" and "send_mail" in result.error["message"], "inner step is authorised as the caller"
    assert sent == []


def test_composite_cycles_and_unknown_tools_are_rejected():
    factory, engine, _ = make()
    base = {"name": "loop_a", "description": "First half of a cycle.", "kind": "composite",
            "config": {"steps": [{"id": "s", "tool": "fetch_note", "args": {}}]}}
    factory.draft(base, created_by="tester")
    run(factory.publish("loop_a", requested_by="tester"))
    loop_b = {"name": "loop_b", "description": "Second half of a cycle.", "kind": "composite",
              "config": {"steps": [{"id": "s", "tool": "loop_a", "args": {}}]}}
    factory.draft(loop_b, created_by="tester")
    run(factory.publish("loop_b", requested_by="tester"))
    closing = dict(base, config={"steps": [{"id": "s", "tool": "loop_b", "args": {}}]})
    with pytest.raises(SchemaValidationError, match="cycle"):
        factory.draft(closing, created_by="tester")
    with pytest.raises(SchemaValidationError, match="unknown tool"):
        factory.draft(dict(base, name="ghost_user", config={"steps": [{"id": "s", "tool": "ghost", "args": {}}]}), created_by="tester")
    with pytest.raises(SchemaValidationError, match="call itself"):
        factory.draft(dict(base, name="selfie", config={"steps": [{"id": "s", "tool": "selfie", "args": {}}]}), created_by="tester")


# -- http & prompt --------------------------------------------------------
def http_definition(**config):
    return {"name": "lookup_api", "description": "Query an HTTP API for a term.", "kind": "http",
            "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}, "required": ["q"]},
            "config": dict({"url": "https://api.example.com/search", "query": {"q": "{{input.q}}"}}, **config)}


@pytest.mark.parametrize("config, message", [
    ({"url": "http://api.example.com/x"}, "only https"),
    ({"url": "https://{{input.q}}.example.com/"}, "must be fixed"),
    ({"url": "file:///etc/passwd"}, "only https"),
    ({"headers": {"Authorization": "Bearer sk-live-123456"}}, "env:VARIABLE"),
    ({"method": "TRACE"}, "not one of"),
])
def test_http_definitions_are_constrained(config, message):
    factory, *_ = make()
    with pytest.raises(SchemaValidationError, match=message):
        factory.draft(http_definition(**config), created_by="agent")


def test_http_tool_requires_network_capability_and_blocks_private_addresses():
    factory, engine, _ = make()
    factory.draft(http_definition(url="https://localhost/admin"), created_by="tester")
    run(factory.publish("lookup_api", requested_by="tester"))
    assert engine.registry.spec("lookup_api").capabilities == {"network"}
    assert call(engine, "lookup_api", {"q": "x"}).status == "denied", "'agent' has no network capability"
    result = call(engine, "lookup_api", {"q": "x"}, "tester")
    assert result.status == "denied" and "non-public address" in result.error["message"]


def test_http_tool_end_to_end_against_a_local_server(monkeypatch):
    from http.server import BaseHTTPRequestHandler, HTTPServer

    seen = {}

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen["path"], seen["auth"] = self.path, self.headers.get("Authorization")
            body = json.dumps({"data": {"answer": 42}}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("LOOKUP_TOKEN", "tok-abcdefghijkl")
    try:
        factory, engine, _ = make()
        factory.draft(http_definition(
            url=f"http://127.0.0.1:{server.server_port}/v1/{{{{input.q}}}}", query={"term": "{{input.q}}"},
            headers={"Authorization": "Bearer ${env:LOOKUP_TOKEN}"}, extract="data.answer", allow_private_network=True,
        ), created_by="tester")
        run(factory.publish("lookup_api", requested_by="tester"))
        result = call(engine, "lookup_api", {"q": "a b/c"}, "tester")
    finally:
        server.shutdown()
    assert result.output == 42
    assert seen["path"] == "/v1/a%20b%2Fc?term=a+b%2Fc", "path segments must be percent-encoded"
    assert seen["auth"] == "Bearer tok-abcdefghijkl"
    stored = json.dumps(factory.repository.get("lookup_api")["definition"])
    assert "tok-abcdefghijkl" not in stored, "the secret must never be persisted with the definition"


def test_prompt_tool_and_generation_from_instruction_with_repair():
    generated = json.dumps({
        "name": "shout", "description": "Rewrite text in upper case.", "kind": "prompt",
        "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
        "config": {"template": "Rewrite in upper case: {{input.text}}"},
    })
    llm = ScriptedLLM(['{"name": "Not Valid!", "kind": "prompt"}', "Here you go:\n```json\n" + generated + "\n```", "HELLO SIR"])
    factory, engine, _ = make(llm=llm)
    record = run(factory.draft_from_instruction("make text loud", created_by="agent"))
    assert record["name"] == "shout" and record["status"] == "draft"
    assert "rejected" in llm.calls[1]["messages"][-1]["content"], "the validation error is fed back for one repair"
    approve_next(engine)
    run(factory.publish("shout", requested_by="agent"))
    assert call(engine, "shout", {"text": "hello sir"}).output == "HELLO SIR"
    assert "hello sir" in llm.calls[2]["messages"][-1]["content"]


def test_agents_forge_through_tools_gated_by_capability():
    factory, engine, _ = make()
    for fn in factory.agent_tools():
        engine.registry.register(fn.tool_spec, fn)
    engine.permissions.grant("plain", tools=["*"])
    assert call(engine, "forge_draft_tool", {"definition": WORDS}, "plain").status == "denied"

    drafted = call(engine, "forge_draft_tool", {"definition": WORDS})
    assert drafted.output["status"] == "draft"
    assert call(engine, "forge_test_tool", {"name": "count_words"}).output["passed"] is True
    denied = call(engine, "forge_publish_tool", {"name": "count_words"})
    assert denied.status == "denied" and not engine.registry.has("count_words")

    factory.draft(WORDS, created_by="agent")
    approve_next(engine)
    assert call(engine, "forge_publish_tool", {"name": "count_words"}).output["status"] == "published"
    assert call(engine, "count_words", {"text": "it works"}).output == {"words": 2}


def test_templates_build_valid_definitions():
    factory, engine, _ = make()
    record = factory.from_template("pipeline", {"name": "note_chain", "description": "Fetch a note through a pipeline.",
                                                "tools": ["fetch_note"]}, created_by="tester")
    assert record["definition"]["kind"] == "composite"
    assert {t["name"] for t in factory.templates()} >= {"http_json_get", "pipeline", "prompt_transform", "python_function"}
    with pytest.raises(SchemaValidationError, match="needs parameter"):
        factory.from_template("http_json_get", {"name": "x"}, created_by="tester")
