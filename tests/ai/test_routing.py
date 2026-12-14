"""Model routing: profiles, per-agent slots, fit, language, and versioned operator-only assignments."""

import asyncio

import pytest

from jarvis_ai.routing import TaskClassifier, parse_ref
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError
from tests.ai.helpers import FakeSmi, OPERATOR, gpu, make_ai, model

ASK = [{"role": "user", "content": "Tell me about the harbour."}]


def setup(tmp_path, **kwargs):
    rt, ai, events = make_ai(tmp_path, **kwargs)
    ai.registry.register(model("tiny", size_mb=2000, quality=0.4), by=OPERATOR)
    ai.registry.register(model("huge", size_mb=16000, quality=0.9), by=OPERATOR)
    return rt, ai, events


def order(route, *, skip=()):
    return [c.manifest.id for c in route.candidates if c.manifest.id not in skip]


def test_references_and_classification():
    assert parse_ref("@agent/athena#fast") == {"agent": "athena", "slot": "fast"}
    assert parse_ref("@workload/code") == {"workload": "code"} and parse_ref("@default") == {} and parse_ref("m") == {"model": "m"}
    classify = TaskClassifier().classify
    assert classify([{"role": "user", "content": "Fix this bug:\n```py\nx=1\n```"}]) == "code"
    assert classify([{"role": "user", "content": "Übersetze das bitte"}]) == "translation"
    assert classify(ASK, purpose="plan") == "reasoning" and classify(ASK, purpose="verify") == "evaluation"
    assert classify(ASK, agent="hephaestus") == "code" and classify([{"role": "user", "content": "hi"}]) == "fast"
    assert classify([{"role": "user", "content": "Compare the trade-offs of both designs and analyse the root cause of the regression we saw."}]) == "reasoning"


def test_profiles_weigh_quality_speed_and_memory(tmp_path):
    rt, ai, _ = setup(tmp_path)
    default = ai.default_model
    assert order(ai.router.route("@default", messages=ASK))[0] == default  # nothing assigned: the configured model, as before
    for profile, first in (("quality", "huge"), ("performance", "tiny"), ("memory_constrained", "tiny")):
        ai.configure({"profile": profile}, by=OPERATOR)
        assert order(ai.router.route("@default", messages=ASK), skip=(default,))[0] == first, profile
    with pytest.raises(SchemaValidationError):
        ai.configure({"profile": "reckless"}, by=OPERATOR)
    # A benchmark replaces the size-based guess about speed.
    ai.configure({"profile": "performance"}, by=OPERATOR)
    ai.registry.record_benchmark("huge", "generation", {"tokens_per_s": 140.0})
    ai.registry.record_benchmark("tiny", "generation", {"tokens_per_s": 9.0})
    assert order(ai.router.route("@default", messages=ASK), skip=(default,))[0] == "huge"


def test_models_that_cannot_fit_are_not_offered(tmp_path):
    rt, ai, _ = setup(tmp_path, smi=FakeSmi(gpu(total=12000, used=500)))
    route = ai.router.route("@default", messages=ASK)
    assert "huge" not in order(route) and "larger than any device" in route.rejected["huge"]
    assert ai.router.route("huge", messages=ASK).candidates[0].manifest.id != "huge"  # asked for by name: a model that fits answers


def test_agent_slots_and_fallback(tmp_path):
    rt, ai, _ = setup(tmp_path)
    ai.assignments.set_agent("athena", {"primary": "huge", "fast": "tiny", "fallback": "tiny", "max_tokens": 900,
                                        "parameters": {"temperature": 0.3}}, by=OPERATOR)
    route = ai.router.route("@agent/athena", messages=ASK)
    assert order(route)[:2] == ["huge", "tiny"] and route.candidates[0].source == "agent:primary" and route.agent == "athena"
    assert route.candidates[0].parameters == {"temperature": 0.3, "max_tokens": 900}
    assert order(ai.router.route("@agent/athena", messages=ASK, purpose="wrap_up"))[0] == "tiny"  # a quick turn uses the fast slot
    assert order(ai.router.route("@agent/athena#fast", messages=ASK))[0] == "tiny"
    assert order(ai.router.route("@agent/hera", messages=ASK))[0] == ai.default_model  # unassigned agents are unaffected
    ai.registry.quarantine("huge", "checksum mismatch", by=OPERATOR)
    route = ai.router.route("@agent/athena", messages=ASK)
    assert order(route)[0] == "tiny" and route.rejected["huge"] == "is quarantined"
    # The loop's principal is enough to find the agent's models, even when the template names the default model.
    ai.registry.release("huge", by=OPERATOR)
    assert order(ai.router.route(rt.model, messages=ASK, agent="athena"))[0] == "huge"


def test_language_and_category_filters(tmp_path):
    rt, ai, _ = make_ai(tmp_path)
    ai.registry.register(model("whisper-en", category="asr", languages=["en"]), by=OPERATOR)
    ai.registry.register(model("whisper-multi", category="asr", languages=["hu", "de", "en"]), by=OPERATOR)
    route = ai.router.route("@workload/asr", language="hu-HU")
    assert order(route) == ["whisper-multi"] and "hu-HU" in route.rejected["whisper-en"]
    assert set(order(ai.router.route("@workload/asr", language="en"))) == {"whisper-en", "whisper-multi"}
    assert ai.router.route("@workload/tts").candidates == []
    with pytest.raises(SchemaValidationError):
        ai.router.route("@workload/telepathy")


def test_assignments_are_validated_versioned_and_operator_only(tmp_path):
    rt, ai, events = setup(tmp_path)
    ai.registry.register(model("embedder", category="embedding"), by=OPERATOR)
    with pytest.raises(PermissionDenied):
        ai.assignments.set_workload("code", {"model": "huge"}, by="hephaestus")
    with pytest.raises(NotFound):
        ai.assignments.set_workload("code", {"model": "ghost"}, by=OPERATOR)
    with pytest.raises(SchemaValidationError):
        ai.assignments.set_workload("embeddings", {"model": "huge"}, by=OPERATOR)  # wrong kind of model
    with pytest.raises(SchemaValidationError):
        ai.assignments.set_agent("zeus", {"primary": "huge", "sudo": True}, by=OPERATOR)
    first = ai.assignments.set_workload("code", {"model": "huge", "fallback": ["tiny"]}, by=OPERATOR)
    second = ai.assignments.set_agent("demeter", {"primary": "tiny", "embedding": "embedder"}, by=OPERATOR)
    assert second == first + 1 and order(ai.router.route("@workload/code"))[:2] == ["huge", "tiny"]
    assert order(ai.router.route("@agent/demeter", category="embedding")) == ["embedder"]
    ai.assignments.rollback(first, by=OPERATOR)
    assert ai.assignments.get() == {"workloads": {"code": {"model": "huge", "fallback": ["tiny"]}}, "agents": {}}
    assert len(ai.assignments.history()) == 3 and [d["by"] for t, d in events if t == "ai.settings.changed"] == [OPERATOR] * 3


def test_recommendations_are_a_starting_point_not_a_hardcoded_map(tmp_path):
    rt, ai, _ = setup(tmp_path)
    ai.registry.register(model("qwen-coder", size_mb=8000, quality=0.7), by=OPERATOR)
    ai.registry.quarantine(ai.default_model, "not part of this test", by=OPERATOR)
    plan = ai.router.recommend(rt.pantheon.registry.ids())
    assert set(plan["agents"]) == set(rt.pantheon.registry.ids()) and len(plan["agents"]) == 10
    assert plan["agents"]["athena"]["primary"] == "huge" and plan["agents"]["zeus"] == {"primary": "tiny", "fast": "tiny", "fallback": "huge", "secondary": "huge"}
    assert plan["agents"]["hephaestus"]["primary"] == "qwen-coder" and plan["workloads"]["fast"]["model"] == "tiny"
    assert ai.assignments.get() == {"workloads": {}, "agents": {}}  # nothing is applied until the operator applies it
