import asyncio
import threading

import pytest

from jarvis_core.config import build_config, load_config
from jarvis_core.db import Database
from jarvis_core.errors import ConfigError, SchemaValidationError
from jarvis_core.events import EventBus
from jarvis_core.redaction import REDACTED, Redactor
from jarvis_core.schema import check_schema, validate
from jarvis_core.tracing import ExecutionTraceRepository, Observability
from tests.conftest import run


# -- config ---------------------------------------------------------------
def test_defaults_preserve_legacy_behaviour():
    config = build_config()
    assert config.llm.model == "jarvis:1b-new"
    assert config.memory.recent_turns == 3


def test_file_and_env_layering(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"loop": {"max_iterations": 3}, "tools": {"max_concurrency": 2}}')
    config = load_config(str(path), env={"JARVIS__LOOP__MAX_ITERATIONS": "9", "JARVIS_HOME": str(tmp_path)})
    assert config.loop.max_iterations == 9  # env wins over file
    assert config.tools.max_concurrency == 2
    assert config.home == str(tmp_path)


@pytest.mark.parametrize("data", [
    {"loop": {"max_iteratons": 3}},        # typo in a safety bound must not pass silently
    {"lop": {}},
    {"loop": {"max_iterations": 0}},
    {"loop": {"strategy": "yolo"}},
    {"loop": {"verify": "maybe"}},
    {"version": 99},
])
def test_invalid_config_is_rejected(data):
    with pytest.raises(ConfigError):
        build_config(data)


# -- schema ---------------------------------------------------------------
SCHEMA = {
    "type": "object",
    "required": ["city"],
    "properties": {
        "city": {"type": "string", "minLength": 1},
        "days": {"type": "integer", "minimum": 1, "maximum": 7, "default": 1},
        "units": {"enum": ["c", "f"]},
    },
    "additionalProperties": False,
}


def test_schema_defaults_and_coercion():
    assert validate({"city": "Paris", "days": "3"}, SCHEMA, coerce=True) == {"city": "Paris", "days": 3}
    assert validate({"city": "Paris"}, SCHEMA)["days"] == 1


@pytest.mark.parametrize("value", [
    {}, {"city": ""}, {"city": "x", "days": 9}, {"city": "x", "units": "k"}, {"city": "x", "extra": 1}, {"city": 3},
])
def test_schema_rejects(value):
    with pytest.raises(SchemaValidationError):
        validate(value, SCHEMA)


def test_check_schema_rejects_malformed():
    with pytest.raises(SchemaValidationError):
        check_schema({"type": "object", "properties": []})
    with pytest.raises(SchemaValidationError):
        check_schema({"type": "string", "pattern": "("})


# -- database -------------------------------------------------------------
def test_migrations_are_incremental_and_transactions_roll_back(tmp_path):
    db = Database(str(tmp_path / "x.db"))
    assert db.migrate("t", ["CREATE TABLE a (v INTEGER)"]) == 1
    assert db.migrate("t", ["CREATE TABLE a (v INTEGER)", "ALTER TABLE a ADD COLUMN w TEXT"]) == 2
    with pytest.raises(RuntimeError):
        with db.transaction():
            db.execute("INSERT INTO a(v) VALUES (1)")
            raise RuntimeError("boom")
    assert db.query("SELECT * FROM a") == []
    db.close()
    reopened = Database(str(tmp_path / "x.db"))
    assert reopened.migrate("t", ["x", "y"]) == 2  # already applied: statements are not re-run


# -- events ---------------------------------------------------------------
def test_bus_prefix_filter_and_unsubscribe():
    bus = EventBus()
    seen = []
    sub = bus.subscribe(seen.append, ["tool"])
    bus.publish("tool.start")
    bus.publish("toolbox.other")
    bus.publish("agent.state")
    sub.close()
    bus.publish("tool.end")
    assert [e.type for e in seen] == ["tool.start"]
    assert bus.subscriber_count == 0


def test_bus_survives_failing_subscriber():
    bus = EventBus()
    seen = []
    bus.subscribe(lambda e: 1 / 0)
    bus.subscribe(seen.append)
    bus.publish("x")
    assert len(seen) == 1


def test_stream_replays_then_follows_and_releases_subscription():
    async def scenario():
        bus = EventBus()
        bus.publish("a")
        got = []

        async def consume():
            async for event in bus.stream(since_seq=0):
                got.append(event.type)
                if len(got) == 3:
                    break

        task = asyncio.ensure_future(consume())
        await asyncio.sleep(0.01)
        threading.Thread(target=lambda: (bus.publish("b"), bus.publish("c"))).start()  # cross-thread publish
        await asyncio.wait_for(task, 2)
        await asyncio.sleep(0)
        return got, bus.subscriber_count

    got, subscribers = run(scenario())
    assert got == ["a", "b", "c"]
    assert subscribers == 0


def test_slow_stream_consumer_drops_oldest_instead_of_blocking():
    async def scenario():
        bus = EventBus()
        stream = bus.stream(maxsize=5)
        first = asyncio.ensure_future(stream.__anext__())
        await asyncio.sleep(0)
        for i in range(50):
            bus.publish("n", {"i": i})
        await first
        await asyncio.sleep(0.01)
        nxt = await stream.__anext__()
        await stream.aclose()
        return bus.dropped, nxt.data["i"]

    dropped, value = run(scenario())
    assert dropped > 0 and value > 1


# -- tracing --------------------------------------------------------------
def test_parallel_children_share_parent_and_inherit_agent():
    async def scenario():
        obs = Observability()

        async def child(i):
            with obs.span(f"tool{i}", "tool") as scope:
                await asyncio.sleep(0.01)
                return scope.span

        with obs.span("turn", "turn", agent_id="jarvis") as root:
            spans = await asyncio.gather(*(child(i) for i in range(4)))
        return obs, root.span, spans

    obs, root, spans = run(scenario())
    assert {s.parent_id for s in spans} == {root.span_id}
    assert {s.agent_id for s in spans} == {"jarvis"}
    tree = obs.traces.tree(root.trace_id)
    assert len(tree) == 1 and len(tree[0]["children"]) == 4
    assert obs.metrics.snapshot()["counters"]["tool.ok"] == 4


def test_span_records_errors_and_persists(tmp_path):
    db = Database(str(tmp_path / "t.db"))
    obs = Observability(traces=ExecutionTraceRepository(db))
    with pytest.raises(ValueError):
        with obs.span("bad", "tool") as scope:
            raise ValueError("nope")
    trace_id = scope.span.trace_id
    fresh = ExecutionTraceRepository(db)  # nothing cached: must come from SQLite
    [stored] = fresh.get_trace(trace_id)
    assert stored["status"] == "error" and "nope" in stored["error"]
    assert fresh.purge(older_than_s=-1) == 1


def test_trace_store_is_bounded():
    repo = ExecutionTraceRepository(max_traces=3)
    obs = Observability(traces=repo)
    for i in range(10):
        with obs.span(f"t{i}", "turn", new_trace=True):
            pass
    assert len(repo.list_traces(limit=50)) == 3


def test_redaction_masks_secrets_everywhere():
    redactor = Redactor(("token", "password", "api_key"), max_chars=50)
    out = redactor.redact({
        "api_key": "abc", "nested": {"Password": "p", "ok": "fine"},
        "header": "Authorization: Bearer abcdefghijklmnop", "long": "x" * 200, "list": [{"auth_token": "t"}],
    })
    assert out["api_key"] == REDACTED and out["nested"]["Password"] == REDACTED
    assert out["nested"]["ok"] == "fine"
    assert "abcdefghijklmnop" not in out["header"]
    assert len(out["long"]) < 120
    assert out["list"][0]["auth_token"] == REDACTED


def test_span_attributes_are_redacted():
    obs = Observability()
    with obs.span("call", "tool", args={"password": "hunter2"}) as scope:
        pass
    assert scope.span.attrs["args"]["password"] == REDACTED
