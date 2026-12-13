"""Run the dashboard against a runtime with a scripted stand-in for the language model.

For looking at the operations surface without Ollama, a microphone or a GPU:

    python -m jarvis_ops.demo            # prints the dashboard URL
    python -m jarvis_ops.demo --port 8766

Everything except the model is the real runtime: agents, tasks, the tool
engine, workflows, memory and approvals behave as they do in production. The
"model" delegates a research goal to three sub-agents, each of which makes a
(simulated, slow) tool call. Data lives in a temporary directory.
"""

import argparse
import asyncio
import json
import tempfile

from jarvis_agents.llm import LLMChunk
from jarvis_agents.runtime import OPERATOR, JarvisRuntime
from jarvis_core.config import build_config
from jarvis_ops.server import OpsServer
from jarvis_tools.contracts import ToolSpec

TOPICS = ("battery chemistry", "charging networks", "grid storage")


class DemoModel:
    """A deterministic LLMClient: enough behaviour to exercise the mesh."""

    def __init__(self, think_s: float = 0.6):
        self.think_s = think_s

    async def tool_protocol(self, model: str) -> str:
        return "native"

    def _reply(self, messages, tools):
        # The current request is the last user message; earlier ones are remembered context.
        last = max(i for i, m in enumerate(messages) if m["role"] == "user")
        goal = messages[last]["content"]
        results = [m["content"] for m in messages[last:] if m["role"] == "tool"]
        if "delegate_task" in tools and "research" in goal.lower():
            if results:
                found = [json.loads(r).get("result", "") for r in results if r.startswith("{")]
                return "Summary of the three briefings: " + " ".join(found)
            return [("delegate_task", {"role": "researcher", "goal": f"Brief me on {topic}"}) for topic in TOPICS]
        if "mcp__demo__lookup" in tools and goal.startswith("Brief me on"):
            if results:
                return f"{goal[12:].capitalize()}: three sources agree the field grew about 12 percent this year."
            return [("mcp__demo__lookup", {"q": goal[12:]})]
        if "send_note" in tools and "note" in goal.lower() and not results:
            return [("send_note", {"text": goal})]
        if results:
            return "Done, sir. " + results[-1][:160]
        return "At your service, sir. Ask me to research electric vehicles to see the mesh at work."

    async def chat(self, messages, *, model, tools=None, protocol="none", options=None):
        await asyncio.sleep(self.think_s)
        reply = self._reply(messages, [t["function"]["name"] for t in tools or []])
        if isinstance(reply, str):
            for start in range(0, len(reply), 12):
                yield LLMChunk(text=reply[start:start + 12])
                await asyncio.sleep(0.02)
            yield LLMChunk(done=True)
        else:
            calls = [{"id": f"call_{id(messages) % 9973}_{i}", "name": name, "args": args} for i, (name, args) in enumerate(reply)]
            yield LLMChunk(tool_calls=calls, done=True)

    async def complete(self, prompt: str, *, model: str, system=None) -> str:
        return "".join([c.text async for c in self.chat([{"role": "user", "content": prompt}], model=model)])


def build_runtime(home: str, *, think_s: float = 0.6, tool_s: float = 2.5) -> JarvisRuntime:
    config = build_config({"home": home, "mesh": {"assistant_can_delegate": True}, "loop": {"deadline_s": 120},
                           "llm": {"model": "demo-model"}})
    runtime = JarvisRuntime(config, llm=DemoModel(think_s))

    async def lookup(q: str):
        await asyncio.sleep(tool_s + (len(q) % 5) * 0.3)
        return {"query": q, "sources": 3, "finding": f"{q}: about 12 percent growth"}

    async def send_note(text: str):
        return {"sent": True, "chars": len(text)}

    runtime.registry.register(ToolSpec("mcp__demo__lookup", "Look something up (simulated, slow).", {
        "type": "object", "required": ["q"], "properties": {"q": {"type": "string"}}}, source="mcp"), lookup)
    runtime.registry.register(ToolSpec("send_note", "Send a note to the user's phone (simulated; needs approval).", {
        "type": "object", "required": ["text"], "properties": {"text": {"type": "string"}}}, side_effects="external"), send_note)
    return runtime


async def seed(runtime: JarvisRuntime) -> None:
    """A little standing state so every dashboard section has something real in it."""
    runtime.mesh.spawn("analyst", by=OPERATOR, name="analyst", group="research")
    runtime.mesh.spawn("validator", by=OPERATOR, name="validator", group="research")
    runtime.workflows.repository.save({
        "name": "daily_brief", "description": "Two lookups in parallel, then an analyst combines them.",
        "inputs": {"type": "object", "properties": {"topic": {"type": "string", "default": "solar"}}},
        "steps": [{"id": "news", "tool": "mcp__demo__lookup", "args": {"q": "{{inputs.topic}} news"}},
                  {"id": "prices", "tool": "mcp__demo__lookup", "args": {"q": "{{inputs.topic}} prices"}},
                  {"id": "brief", "agent": "analyst", "goal": "Combine: {{news.finding}} / {{prices.finding}}"}],
    }, created_by=OPERATOR)
    runtime.forge.draft({
        "name": "double_it", "description": "Double a number.", "kind": "composite",
        "input_schema": {"type": "object", "required": ["n"], "properties": {"n": {"type": "number"}}},
        "config": {"steps": [{"id": "s", "tool": "calculate", "args": {"expression": "{{input.n}} * 2"}}], "output": {"$ref": "s.value"}},
        "tests": [{"args": {"n": 2}, "expect": {"equals": 4}}],
    }, created_by=OPERATOR)
    if runtime.memory is not None:
        await runtime.memory.remember("The user prefers metric units.", kind="constraint", scope="global", importance=0.8)
        await runtime.memory.remember("Decision: the weekly brief goes out on Mondays.", kind="decision", scope="global", importance=0.8)


async def main(port: int) -> None:
    with tempfile.TemporaryDirectory(prefix="jarvis-demo-") as home:
        runtime = build_runtime(home)
        await runtime.start()
        await seed(runtime)
        server = OpsServer(runtime, port=port)
        print(f"Dashboard: {server.start()}", flush=True)
        print("Scripted model — try: “research electric vehicles”, or “send me a note about lunch”. Ctrl+C to stop.", flush=True)
        try:
            await asyncio.Event().wait()
        finally:
            server.stop()
            await runtime.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", type=int, default=8766)
    try:
        asyncio.run(main(parser.parse_args().port))
    except KeyboardInterrupt:
        pass
