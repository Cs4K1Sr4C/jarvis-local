"""The agentic execution loop.

One loop implementation serves the voice assistant, delegated sub-agents and
workflow steps. Per run it is given a :class:`LoopPolicy` that bounds it:

* ``max_iterations`` model turns, ``max_tool_calls`` tool invocations,
* a ``token_budget`` and a wall-clock ``deadline_s``,
* ``max_consecutive_errors`` failed rounds before giving up,
* ``max_identical_calls`` repeats of the same call (name + arguments) —
  the usual shape of a runaway loop.

Three strategies share that machinery:

``direct``        one model call, no tools (the original JARVIS behaviour);
``react``         model ⇄ tools until the model answers without calling one;
``plan_execute``  the model writes a dependency graph of tool steps, the
                  scheduler runs it in parallel, failures trigger a bounded
                  replan, and a final call synthesises the answer.

The loop yields :class:`LoopEvent` objects. Model text, tool calls, tool
results and the final validated answer are distinct event types, so consumers
never have to guess which is which. Only the model's *output* is surfaced —
there is no attempt to extract or display hidden reasoning.
"""

import asyncio
import json
import time
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Any, AsyncIterator, Optional

from jarvis_agents.control import ExecutionControl
from jarvis_agents.llm import LLMClient, LLMError, estimate_tokens, extract_json, messages_tokens
from jarvis_core.errors import Cancelled, SchemaValidationError
from jarvis_core.ids import new_id
from jarvis_core.schema import validate
from jarvis_core.tracing import Observability
from jarvis_tools.contracts import ToolCall, ToolResult, args_digest
from jarvis_tools.engine import ToolExecutionEngine
from jarvis_tools.scheduler import build_graph, execution_levels


@dataclass(frozen=True)
class LoopPolicy:
    strategy: str = "react"
    max_iterations: int = 6
    max_tool_calls: int = 12
    token_budget: int = 16000
    deadline_s: float = 90.0
    max_consecutive_errors: int = 2
    max_identical_calls: int = 2
    verify: bool = False
    max_replans: int = 2
    max_result_chars: int = 6000

    @classmethod
    def from_config(cls, loop_config, tools_config=None) -> "LoopPolicy":
        fields = {f: getattr(loop_config, f) for f in (
            "strategy", "max_iterations", "max_tool_calls", "token_budget", "deadline_s",
            "max_consecutive_errors", "max_identical_calls", "verify", "max_replans")}
        if tools_config is not None:
            fields["max_result_chars"] = tools_config.max_result_chars
        return cls(**fields)

    def scaled(self, fraction: float) -> "LoopPolicy":
        """A proportionally smaller policy for a delegated child (never larger than this one)."""
        fraction = min(1.0, max(0.05, fraction))
        return replace(
            self,
            max_iterations=max(1, int(self.max_iterations * fraction)),
            max_tool_calls=max(1, int(self.max_tool_calls * fraction)),
            token_budget=max(256, int(self.token_budget * fraction)),
            deadline_s=max(1.0, self.deadline_s * fraction),
        )


@dataclass
class LoopEvent:
    type: str  # status | text | plan | tool_calls | tool_result | verification | final
    data: dict = field(default_factory=dict)


@dataclass
class LoopResult:
    text: str = ""
    stop_reason: str = "completed"
    iterations: int = 0
    tool_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    results: list = field(default_factory=list)  # ToolResult dicts, in execution order
    verified: Optional[bool] = None
    duration_ms: float = 0.0

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def to_dict(self) -> dict:
        return {
            "text": self.text, "stop_reason": self.stop_reason, "iterations": self.iterations,
            "tool_calls": self.tool_calls, "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens, "tokens": self.tokens,
            "results": self.results, "verified": self.verified, "duration_ms": self.duration_ms,
        }


_PLAN_SCHEMA = {
    "type": "object",
    "required": ["steps"],
    "properties": {
        "steps": {
            "type": "array",
            "maxItems": 24,
            "items": {
                "type": "object",
                "required": ["id", "tool"],
                "properties": {
                    "id": {"type": "string", "pattern": "^[A-Za-z0-9_-]{1,32}$"},
                    "tool": {"type": "string"},
                    "args": {"type": "object", "default": {}},
                    "depends_on": {"type": "array", "items": {"type": "string"}, "default": []},
                    "why": {"type": "string", "default": ""},
                },
            },
        }
    },
}

_PLAN_PROMPT = (
    "Plan how to accomplish the user's request with the available tools.\n"
    "Reply with JSON only: {{\"steps\": [{{\"id\": \"s1\", \"tool\": \"<tool name>\", \"args\": {{...}}, "
    "\"depends_on\": [], \"why\": \"<short purpose>\"}}]}}\n"
    "Rules: use only these tools; steps that do not depend on each other must not list each other in "
    "depends_on (they will run in parallel); to use an earlier step's output in args write "
    "{{\"$ref\": \"<step id>.<field>\"}}; use an empty steps list if no tool is needed.\n"
    "Tools:\n{tools}"
)

_VERIFY_PROMPT = (
    "You check answers. Given a request, the evidence gathered and a draft answer, decide whether the "
    "draft fully and correctly answers the request using only the evidence.\n"
    "Reply with JSON only: {\"complete\": true|false, \"issues\": [\"...\"]}"
)

_WRAP_UP = (
    "You have run out of {what}. Answer the user now using only what you already know from this "
    "conversation, and say briefly what you could not finish. Do not call tools."
)


class _Stop(Exception):
    def __init__(self, reason: str):
        self.reason = reason


class _Run:
    """Mutable state of one loop run."""

    def __init__(self, policy: LoopPolicy, control: ExecutionControl, inbox=None):
        self.policy = policy
        self.control = control
        self.inbox = inbox
        self.started = time.monotonic()
        self.deadline = self.started + policy.deadline_s
        self.result = LoopResult()
        self.seen: Counter = Counter()
        self.consecutive_errors = 0
        self.last: tuple = ("", [])  # (text, tool calls) of the latest model turn
        self.principal: Optional[str] = None

    def remaining_tokens(self) -> int:
        return self.policy.token_budget - self.result.tokens

    async def guard(self, messages: list) -> None:
        """Checkpoint + limit checks before a model call."""
        await self.control.checkpoint()
        if self.inbox is not None:
            # Messages from a supervisor or peer join the conversation at a
            # turn boundary, never in the middle of a tool exchange.
            for note in self.inbox():
                messages.append({"role": "user", "content": note})
        if time.monotonic() >= self.deadline:
            raise _Stop("deadline")
        if self.result.iterations >= self.policy.max_iterations:
            raise _Stop("max_iterations")
        if messages_tokens(messages) >= self.remaining_tokens():
            raise _Stop("token_budget")


class AgentLoop:
    def __init__(self, llm: LLMClient, engine: ToolExecutionEngine, obs: Observability):
        self.llm = llm
        self.engine = engine
        self.obs = obs

    async def run(
        self,
        messages: list,
        *,
        principal: str,
        model: str,
        policy: LoopPolicy,
        control: Optional[ExecutionControl] = None,
        depth: int = 0,
        inbox=None,
    ) -> AsyncIterator[LoopEvent]:
        """Run to completion, yielding events; the last event is always ``final``.

        ``messages`` is extended in place with the assistant/tool turns the
        loop produces, so a caller can checkpoint or resume a conversation.
        ``inbox`` is a callable returning messages that arrived for this agent
        since the last model turn.
        """
        control = control or ExecutionControl()
        run = _Run(policy, control, inbox)
        run.principal = principal
        strategy = policy.strategy
        protocol = "none"
        with self.obs.span("agent-loop", "loop", strategy=strategy, model=model, principal=principal) as scope:
            try:
                if strategy != "direct":
                    protocol = await self.llm.tool_protocol(model)
                tools = self.engine.visible_tools(principal) if protocol != "none" else []
                if not tools:
                    strategy = "direct"
                scope.set(strategy=strategy, protocol=protocol, tools=len(tools))
                runner = {"direct": self._direct, "react": self._react, "plan_execute": self._plan_execute}[strategy]
                async for event in runner(run, messages, principal, model, protocol, tools, depth):
                    yield event
            except _Stop as stop:
                run.result.stop_reason = stop.reason
                async for event in self._wrap_up(run, messages, model, stop.reason):
                    yield event
            except Cancelled as exc:
                run.result.stop_reason = "stopped"
                run.result.text = run.result.text or ""
                scope.set(stop_detail=str(exc))
            except LLMError as exc:
                run.result.stop_reason = "llm_error"
                scope.fail(str(exc))
                self.obs.emit("loop.error", {"error": exc.to_dict()})
            run.result.duration_ms = round((time.monotonic() - run.started) * 1000.0, 3)
            scope.set(**{k: v for k, v in run.result.to_dict().items() if k not in ("text", "results")})
            self.obs.metrics.incr(f"loop.stop.{run.result.stop_reason}")
            self.obs.metrics.incr("loop.tokens", run.result.tokens)
            yield LoopEvent("final", run.result.to_dict())

    # -- model calls ------------------------------------------------------
    async def _model_turn(self, run: _Run, messages: list, model: str, protocol: str, tools: list,
                          *, stream_text: bool, count_iteration: bool = True, purpose: str = "respond"):
        """One streamed model call. Yields text events; leaves ``(text, calls)`` in ``run.last``."""
        schemas = [t.to_llm_schema() for t in tools] if tools else None
        text_parts, calls, usage = [], [], None
        with self.obs.span(f"llm:{purpose}", "llm", model=model, messages=len(messages), tools=len(tools)) as scope:
            self.obs.emit("llm.start", {"purpose": purpose, "model": model})
            first = None
            started = time.monotonic()
            extra = {"context": {"purpose": purpose, "principal": run.principal}} if getattr(self.llm, "accepts_context", False) else {}
            async for chunk in self.llm.chat(messages, model=model, tools=schemas, protocol=protocol, **extra):
                if getattr(chunk, "model", None):
                    scope.set(served_by=chunk.model)
                if chunk.text:
                    if first is None:
                        first = round((time.monotonic() - started) * 1000.0, 1)
                    text_parts.append(chunk.text)
                    if stream_text:
                        yield LoopEvent("text", {"delta": chunk.text})
                calls.extend(chunk.tool_calls)
                usage = chunk.usage or usage
                if run.control.stopped:
                    raise Cancelled(run.control.stop_reason or "stopped")
            text = "".join(text_parts)
            prompt = (usage or {}).get("prompt_tokens") or messages_tokens(messages)
            completion = (usage or {}).get("completion_tokens") or estimate_tokens(text + json.dumps(calls, default=str))
            run.result.prompt_tokens += prompt
            run.result.completion_tokens += completion
            if count_iteration:
                run.result.iterations += 1
            scope.set(prompt_tokens=prompt, completion_tokens=completion, first_token_ms=first, tool_calls=len(calls))
            self.obs.emit("llm.end", {"purpose": purpose, "prompt_tokens": prompt, "completion_tokens": completion,
                                      "first_token_ms": first, "tool_calls": len(calls)})
        run.last = (text, calls)

    async def _complete(self, run: _Run, messages: list, model: str, purpose: str) -> str:
        async for _ in self._model_turn(run, messages, model, "none", [], stream_text=False,
                                        count_iteration=False, purpose=purpose):
            pass
        return run.last[0]

    # -- strategies -------------------------------------------------------
    async def _direct(self, run, messages, principal, model, protocol, tools, depth):
        await run.guard(messages)
        yield LoopEvent("status", {"phase": "responding"})
        async for event in self._model_turn(run, messages, model, "none", [], stream_text=True):
            yield event
        run.result.text = run.last[0]
        messages.append({"role": "assistant", "content": run.result.text})

    async def _react(self, run, messages, principal, model, protocol, tools, depth):
        policy = run.policy
        while True:
            await run.guard(messages)
            self._compress_history(run, messages)
            yield LoopEvent("status", {"phase": "thinking", "iteration": run.result.iterations + 1})
            async for event in self._model_turn(run, messages, model, protocol, tools, stream_text=not policy.verify):
                yield event
            text, raw_calls = run.last

            if not raw_calls:
                if policy.verify and run.result.results:
                    verdict = await self._verify(run, messages, model, text)
                    yield LoopEvent("verification", verdict)
                    run.result.verified = verdict["complete"]
                    if not verdict["complete"] and run.result.iterations < policy.max_iterations:
                        messages.append({"role": "assistant", "content": text})
                        messages.append({"role": "user", "content": "A reviewer found problems with that answer: "
                                         + "; ".join(verdict["issues"]) + ". Fix them, using tools if needed."})
                        continue
                if policy.verify:
                    yield LoopEvent("text", {"delta": text})
                run.result.text = text
                messages.append({"role": "assistant", "content": text})
                return

            group = new_id("grp")
            calls = [ToolCall(c.get("id") or new_id("call"), c["name"], c.get("args") or {}, group=group)
                     for c in raw_calls]
            messages.append({
                "role": "assistant", "content": text,
                "tool_calls": [{"function": {"name": c.name, "arguments": c.args}} for c in calls],
            })
            results = {}
            async for event, result in self._act(run, calls, principal, depth):
                if result is not None:
                    results[result.call_id] = result
                yield event
            for call in calls:  # tool turns go back in call order, whatever order they finished in
                messages.append({"role": "tool", "tool_name": call.name,
                                 "content": results[call.id].text(policy.max_result_chars)})
            if all(not r.ok for r in results.values()):
                run.consecutive_errors += 1
                if run.consecutive_errors >= policy.max_consecutive_errors:
                    raise _Stop("too_many_errors")
            else:
                run.consecutive_errors = 0

    async def _act(self, run: _Run, calls: list, principal: str, depth: int):
        """Execute a batch within the run's limits; yields ``(event, result | None)``."""
        policy = run.policy
        runnable, rejected = [], []
        for call in calls:
            key = (call.name, args_digest(call.args))
            run.seen[key] += 1
            if run.result.tool_calls + len(runnable) >= policy.max_tool_calls:
                rejected.append((call, "tool_budget_exhausted", "the tool-call budget for this task is used up"))
            elif run.seen[key] > policy.max_identical_calls:
                rejected.append((call, "repeated_call", "this exact call was already made; use its earlier result "
                                 "or change the arguments"))
            else:
                runnable.append(call)
        yield LoopEvent("tool_calls", {
            "group": calls[0].group if calls else None, "calls": [c.to_dict() for c in calls],
            "levels": execution_levels(build_graph(runnable)) if runnable else [],
        }), None
        yield LoopEvent("status", {"phase": "acting", "calls": len(runnable)}), None
        for call, code, message in rejected:
            now = time.time()
            result = ToolResult(call.id, call.name, "denied", error={"code": code, "message": message},
                                started=now, ended=now)
            run.result.results.append(result.to_dict())
            yield LoopEvent("tool_result", result.to_dict()), result
        if runnable:
            async for result in self.engine.run_batch(runnable, principal, cancel=run.control.cancel_event,
                                                      deadline=run.deadline, depth=depth):
                run.result.tool_calls += 1
                run.result.results.append(result.to_dict())
                yield LoopEvent("tool_result", result.to_dict()), result
        if run.control.stopped:
            raise Cancelled(run.control.stop_reason or "stopped")

    async def _plan_execute(self, run, messages, principal, model, protocol, tools, depth):
        policy = run.policy
        catalog = "\n".join(f"- {t.name}: {t.description} args={json.dumps(t.input_schema.get('properties', {}))}" for t in tools)
        known = {t.name for t in tools}
        evidence: list = []
        feedback = ""
        for attempt in range(policy.max_replans + 1):
            await run.guard(messages)
            yield LoopEvent("status", {"phase": "planning", "attempt": attempt + 1})
            planning = messages + [{"role": "system", "content": _PLAN_PROMPT.format(tools=catalog) + feedback}]
            async for _ in self._model_turn(run, planning, model, "none", [], stream_text=False, purpose="plan"):
                pass
            try:
                plan = validate(extract_json(run.last[0]), _PLAN_SCHEMA, path="plan")
                unknown = sorted({s["tool"] for s in plan["steps"]} - known)
                if unknown:
                    raise SchemaValidationError(f"plan uses unavailable tool(s) {unknown}")
                calls = [ToolCall(s["id"], s["tool"], s["args"], tuple(s["depends_on"])) for s in plan["steps"]]
                levels = execution_levels(build_graph(calls))
            except (ValueError, SchemaValidationError) as exc:
                # The model could not produce a usable plan: react handles the task instead.
                self.obs.emit("loop.plan_invalid", {"error": str(exc), "attempt": attempt + 1})
                async for event in self._react(run, messages, principal, model, protocol, tools, depth):
                    yield event
                return
            yield LoopEvent("plan", {"attempt": attempt + 1, "steps": plan["steps"], "levels": levels})
            if not calls:
                break
            group = new_id("grp")
            calls = [ToolCall(c.id, c.name, c.args, c.depends_on, group=group) for c in calls]
            results = {}
            async for event, result in self._act(run, calls, principal, depth):
                if result is not None:
                    results[result.call_id] = result
                yield event
            evidence.extend(
                f"[{c.id}] {c.name}({json.dumps(c.args, default=str)}) → {results[c.id].text(policy.max_result_chars)}"
                for c in calls
            )
            failed = [c.id for c in calls if not results[c.id].ok]
            if not failed or run.result.tool_calls >= policy.max_tool_calls:
                break
            feedback = ("\nA previous plan was executed. Results so far:\n" + "\n".join(evidence)
                        + f"\nSteps {failed} did not succeed. Plan only what is still needed; do not repeat steps that succeeded.")
        await run.guard(messages)
        yield LoopEvent("status", {"phase": "synthesising"})
        if evidence:
            messages.append({"role": "system", "content": "Tool results gathered for this request:\n" + "\n".join(evidence)
                             + "\nAnswer the user from these results; mention anything that failed."})
        async for event in self._model_turn(run, messages, model, "none", [], stream_text=not policy.verify, purpose="synthesise"):
            yield event
        text = run.last[0]
        if policy.verify and evidence:
            verdict = await self._verify(run, messages, model, text)
            run.result.verified = verdict["complete"]
            yield LoopEvent("verification", verdict)
        if policy.verify:
            yield LoopEvent("text", {"delta": text})
        run.result.text = text
        messages.append({"role": "assistant", "content": text})

    # -- helpers ----------------------------------------------------------
    async def _verify(self, run: _Run, messages: list, model: str, draft: str) -> dict:
        request = next((m["content"] for m in reversed(messages) if m.get("role") == "user"), "")
        evidence = "\n".join(f"{r['name']}: {ToolResult(**{k: r[k] for k in ('call_id', 'name', 'status', 'output', 'error')}).text(800)}"
                             for r in run.result.results[-8:])
        prompt = [{"role": "system", "content": _VERIFY_PROMPT},
                  {"role": "user", "content": f"Request:\n{request}\n\nEvidence:\n{evidence}\n\nDraft answer:\n{draft}"}]
        if messages_tokens(prompt) >= run.remaining_tokens():
            return {"complete": True, "issues": [], "skipped": "token budget"}
        try:
            raw = await self._complete(run, prompt, model, "verify")
            verdict = extract_json(raw)
            issues = [str(i) for i in (verdict.get("issues") or [])][:5]
            return {"complete": bool(verdict.get("complete", True)) or not issues, "issues": issues}
        except (ValueError, AttributeError):
            # An unparseable verdict is not evidence of a problem.
            return {"complete": True, "issues": [], "skipped": "verifier output was not JSON"}

    def _compress_history(self, run: _Run, messages: list) -> None:
        """Shrink old tool outputs once the prompt eats most of the remaining budget."""
        if messages_tokens(messages) < 0.6 * max(1, run.remaining_tokens()):
            return
        tool_turns = [m for m in messages if m.get("role") == "tool"]
        for message in tool_turns[:-2]:  # keep the latest results intact
            content = message.get("content") or ""
            if len(content) > 400:
                message["content"] = content[:400] + f"… [{len(content) - 400} chars dropped to fit the context budget]"

    async def _wrap_up(self, run: _Run, messages: list, model: str, reason: str) -> AsyncIterator[LoopEvent]:
        """After hitting a limit, give the model one tool-free turn to answer with what it has."""
        what = {"max_iterations": "reasoning steps", "too_many_errors": "attempts (the tools keep failing)",
                "token_budget": "context budget", "deadline": "time"}.get(reason, "budget")
        yield LoopEvent("status", {"phase": "wrapping_up", "reason": reason})
        if reason in ("deadline", "token_budget") or run.control.stopped:
            return  # nothing left to spend; the caller reports the stop reason
        try:
            closing = messages + [{"role": "system", "content": _WRAP_UP.format(what=what)}]
            async for event in self._model_turn(run, closing, model, "none", [], stream_text=True,
                                                count_iteration=False, purpose="wrap_up"):
                yield event
            run.result.text = run.last[0]
            messages.append({"role": "assistant", "content": run.result.text})
        except (LLMError, Cancelled):
            pass
