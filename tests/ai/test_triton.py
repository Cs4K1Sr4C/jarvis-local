"""The native Triton adapter against a loopback stand-in for tritonserver's HTTP protocol."""

import asyncio

import pytest

from jarvis_ai.contracts import ModelManifest, RuntimeFailure
from jarvis_ai.providers.triton import TritonProvider, render_prompt
from tests.ai.fake_triton import FakeTriton
from tests.ai.helpers import OPERATOR, collect, make_ai

TALK = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hello"}]


def words(*parts, key="text_output"):
    return lambda body: [{"model_name": "m", key: part} for part in parts]


def test_prompt_formats():
    assert render_prompt(TALK, "chatml") == "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n"
    assert render_prompt(TALK, "llama3").endswith("<|start_header_id|>user<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    assert render_prompt(TALK + [{"role": "assistant", "content": "Hi"}, {"role": "user", "content": "Bye"}], "mistral") == \
        "<s>[INST] Be brief.\n\nHello [/INST] Hi</s>[INST] Bye [/INST]"
    assert render_prompt(TALK, "plain") == "System: Be brief.\nUser: Hello\nAssistant:"
    with pytest.raises(RuntimeFailure):
        render_prompt(TALK, "alpaca")


def test_a_triton_model_is_synced_loaded_streamed_and_unloaded_through_the_gateway(tmp_path):
    async def go():
        server = FakeTriton({
            "ensemble": {"reply": words("Guten", " Tag", "!")},
            "cold": {"reply": words("Guten", "Guten Morgen", "Guten Morgen."), "state": "UNAVAILABLE",
                     "inputs": [{"name": "text_input", "datatype": "BYTES", "shape": [-1]},
                                {"name": "sampling_param_max_tokens", "datatype": "INT32", "shape": [-1]}]},
            "e5-embed": {"inputs": [{"name": "text", "datatype": "BYTES", "shape": [-1, 1]}],
                         "outputs": [{"name": "embedding", "datatype": "FP32", "shape": [-1, 3]}]}})
        rt, ai, events = make_ai(tmp_path)
        await rt.start()
        ai.add_runtime("tri", "triton-kserve", server.endpoint, by=OPERATOR)
        synced = await ai.sync_runtime("tri", by=OPERATOR)
        assert synced["added"] == ["tri/ensemble", "tri/cold", "tri/e5-embed"]  # the repository, not only what is loaded
        assert ai.registry.get("tri/e5-embed").category == "embedding"
        health = next(r for r in await ai.health() if r["name"] == "tri")
        assert health["ok"] and health["models"] == ["e5-embed", "ensemble"]

        text, _, used = await collect(ai.gateway.chat(TALK, model="tri/ensemble", options={"max_tokens": 32, "temperature": 0.2, "top_k": 5,
                                                                                         "stop": "###"}))
        assert (text, used) == ("Guten Tag!", "tri/ensemble")
        sent = server.posts("/v2/models/ensemble/generate_stream")[0]
        assert sent["text_input"].endswith("<|im_start|>assistant\n") and sent["stream"] is True
        assert (sent["max_tokens"], sent["temperature"], sent["stop_words"]) == (32, 0.2, ["###"]) and "top_k" not in sent  # not an input

        ai.registry.update("tri/cold", {"runtime": dict(ai.registry.get("tri/cold").runtime, promptFormat="plain")}, by=OPERATOR)
        text, _, _ = await collect(ai.gateway.chat(TALK, model="tri/cold", options={"max_tokens": 8}))
        assert text == "Guten Morgen."  # this model repeats the whole text in every event; only the new part is passed on
        assert server.posts("/v2/repository/models/cold/load") == [{}]
        sent = server.posts("/v2/models/cold/generate_stream")[0]
        assert sent == {"text_input": "System: Be brief.\nUser: Hello\nAssistant:", "sampling_param_max_tokens": 8}
        assert ai.registry.get("tri/cold").status in ("idle", "loaded")
        await ai.unload("tri/cold", by=OPERATOR)
        assert server.models["cold"]["state"] == "UNAVAILABLE" and ai.registry.get("tri/cold").status == "available"

        vectors = await ai.gateway.embed(["ab", "abcd"], model="tri/e5-embed")
        assert vectors["vectors"] == [[2.0, 1.0, 0.5], [4.0, 1.0, 0.5]]
        assert server.posts("/v2/models/e5-embed/infer")[0]["inputs"][0] == {"name": "text", "shape": [2, 1], "datatype": "BYTES", "data": ["ab", "abcd"]}
        stats = await ai.gateway.providers["tri"].statistics(ai.registry.get("tri/ensemble"))
        assert stats == {"inferences": 4, "executions": 2, "queue_ms": 2.0, "compute_ms": 100.0, "failures": 1}
        await rt.close()
        server.close()

    asyncio.run(go())


def test_triton_errors_are_reported_as_they_are(tmp_path):
    async def go():
        server = FakeTriton({"late": {"reply": lambda body: [{"text_output": "half"}, {"error": "CUDA out of memory"}]},
                             "absent": {"reply": words("x"), "state": "UNAVAILABLE"},
                             "classifier": {"inputs": [{"name": "pixels", "datatype": "FP32", "shape": [-1, 3]}]}}, explicit=False)
        provider = TritonProvider("tri", server.endpoint)
        manifest = lambda name: ModelManifest.from_dict({"id": name, "name": name, "category": "llm", "format": "served",  # noqa: E731
                                                         "runtime": {"backend": "triton-kserve", "served_name": name}})
        from jarvis_ai.contracts import GenerationRequest

        await provider.load_model(manifest("late"))
        with pytest.raises(RuntimeFailure) as failed:  # HTTP 200, then an error event
            [c async for c in provider.stream(GenerationRequest(model="late", messages=TALK, parameters={}, timeout_s=5))]
        assert failed.value.oom
        with pytest.raises(RuntimeFailure, match="model-control-mode=explicit"):
            await provider.load_model(manifest("absent"))
        assert provider.explicit_control is False
        await provider.unload_model(manifest("late"))  # refused by a polling server: not an error, the model simply stays
        assert server.models["late"]["state"] == "READY"
        with pytest.raises(RuntimeFailure, match="not an embedding model"):
            await provider.embed(manifest("classifier"), ["a"])
        down = TritonProvider("gone", "http://127.0.0.1:9")
        assert (await down.health()).ok is False
        server.close()

    asyncio.run(go())
