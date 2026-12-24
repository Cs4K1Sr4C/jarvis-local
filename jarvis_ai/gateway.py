"""The inference gateway: the one way anything in the application reaches a model.

Agents, the planner, memory and speech call the gateway with a *logical*
model (``@agent/athena``, ``@workload/code``, a registry id); the gateway
routes, checks policy and integrity, takes a slot from the GPU resource
manager, streams from the runtime adapter, and records what happened. No
caller touches a runtime, a CUDA context or GPU memory.

Failure handling is local by construction: when a model cannot serve a
request the next *registered* candidate is tried; when none can, the request
fails. There is no code path from here to an external provider.
"""

import asyncio
import contextlib
import time
from collections import deque
from typing import Any, AsyncIterator, Callable, Dict, List, Optional

from jarvis_agents.llm import LLMChunk, bracket_tool_prompt, estimate_tokens, messages_tokens, parse_bracket_calls, to_bracket_messages
from jarvis_ai.contracts import (
    AIError, GenerationRequest, InsufficientResources, ModelManifest, ModelUnavailable, OfflineViolation, RuntimeFailure, supports,
)
from jarvis_ai.providers.ollama import LLMClientProvider
from jarvis_ai.providers.openai_compat import OpenAICompatProvider
from jarvis_ai.routing import Candidate, Route
from jarvis_core.errors import BudgetExceeded, Cancelled, JarvisError
from jarvis_core.ids import new_id

_MAX_CANDIDATES = 3
_OPERATIONS = {"embedding": "embed", "reranker": "rerank", "asr": "transcribe", "tts": "synthesize", "vision": "describe",
               "multimodal": "describe", "image-generation": "generate_image", "audio": "describe_audio", "classification": "classify"}


class InferenceGateway:
    accepts_context = True  # the agent loop passes {"purpose", "principal"} alongside each call

    def __init__(self, registry, router, resources, policy, escalation, config, obs, *, default_client=None,
                 audit: Optional[Callable[[dict], None]] = None):
        self.registry, self.router, self.resources, self.policy, self.escalation = registry, router, resources, policy, escalation
        self.config, self._obs, self.audit = config, obs, audit
        self.providers: Dict[str, Any] = {}
        self._endpoint_providers: Dict[str, Any] = {}
        self._default_client = default_client
        self.active: Dict[str, dict] = {}
        self.recent: deque = deque(maxlen=300)
        self.stats: Dict[str, dict] = {}
        self.totals = {"requests": 0, "errors": 0, "fallbacks": 0, "escalations": 0, "cancelled": 0, "blocked": 0}
        self.agent_of: Callable[[Optional[str]], Optional[str]] = lambda principal: None  # principal → canonical agent

    def __getattr__(self, name: str):
        # The gateway stands where the plain client stood; anything it does not define is the client's.
        client = self.__dict__.get("_default_client")
        if client is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(client, name)

    # -- providers -------------------------------------------------------
    def add_provider(self, provider) -> None:
        self.providers[provider.name] = provider

    def provider_for(self, manifest: ModelManifest):
        runtime = manifest.runtime
        backend = runtime.get("backend", "")
        if runtime.get("provider") in self.providers:
            return self.providers[runtime["provider"]]
        if backend in self.providers:
            return self.providers[backend]
        if runtime.get("endpoint"):
            endpoint = runtime["endpoint"].rstrip("/")
            if endpoint not in self._endpoint_providers:
                self._endpoint_providers[endpoint] = OpenAICompatProvider(
                    f"{backend or 'runtime'}@{endpoint.split('//')[-1]}", endpoint, backend=backend or "openai-compat",
                    policy=self.policy, timeout_s=self.config.request_timeout_s)
            return self._endpoint_providers[endpoint]
        by_backend = [p for p in self.providers.values() if p.backend == backend]
        if by_backend:
            return by_backend[0]
        if manifest.format == "safetensors" and manifest.files.get("kind") == "directory" and "transformers" in self.providers \
                and backend in ("vllm", "transformers", ""):
            return self.providers["transformers"]  # no server is serving these weights: run them in-process
        if manifest.format in ("unregistered", "ollama") and "default" in self.providers:
            return self.providers["default"]
        raise ModelUnavailable(f"no runtime is configured for backend '{backend}' (model {manifest.id}); "
                               "register a runtime endpoint or start one")

    # -- bookkeeping -----------------------------------------------------
    def _begin(self, kind: str, manifest: ModelManifest, provider, meta: dict) -> dict:
        record = {"id": new_id("inf"), "kind": kind, "model": manifest.id, "backend": getattr(provider, "backend", "?"),
                  "runtime": provider.name, "agent": meta.get("agent"), "principal": meta.get("principal"),
                  "purpose": meta.get("purpose"), "workload": meta.get("workload"), "source": meta.get("source"),
                  "started": time.time(), "status": "running", "cancel": False}
        self.active[record["id"]] = record
        self.totals["requests"] += 1
        self._obs.emit("ai.inference.start", {k: record[k] for k in ("id", "kind", "model", "agent", "purpose", "workload", "runtime")})
        return record

    def _end(self, record: dict, status: str, *, error: Optional[str] = None, **facts) -> None:
        self.active.pop(record["id"], None)
        record.update(facts, status=status, error=error, ms=round((time.time() - record["started"]) * 1000, 1))
        record.pop("cancel", None)
        self.recent.append(record)
        stat = self.stats.setdefault(record["model"], {"requests": 0, "errors": 0, "tokens": 0, "ttft_ms": None, "tokens_per_s": None})
        stat["requests"] += 1
        if status == "ok":
            stat["tokens"] += facts.get("completion_tokens") or 0
            for key in ("ttft_ms", "tokens_per_s"):
                if facts.get(key) is not None:  # exponential moving average: recent behaviour matters most
                    stat[key] = round(facts[key] if stat[key] is None else 0.7 * stat[key] + 0.3 * facts[key], 2)
        else:
            stat["errors"] += 1
            self.totals["cancelled" if status == "cancelled" else "errors"] += 1
        self._obs.emit("ai.inference.end", {k: record.get(k) for k in ("id", "kind", "model", "agent", "status", "ms", "ttft_ms",
                                                                    "tokens_per_s", "completion_tokens", "error")})
        if self.audit is not None:
            # What ran, for whom, where — never the prompt or the output.
            self.audit({k: record.get(k) for k in ("id", "kind", "model", "runtime", "agent", "principal", "purpose", "status",
                                                   "ms", "prompt_tokens", "completion_tokens", "scope")})

    def cancel(self, request_id: str) -> bool:
        record = self.active.get(request_id)
        if record is None:
            return False
        record["cancel"] = True
        return True

    def _meta(self, context: Optional[dict], route: Route) -> dict:
        context = context or {}
        principal = context.get("principal")
        return {"principal": principal, "agent": route.agent or context.get("agent") or self.agent_of(principal),
                "purpose": context.get("purpose"), "workload": route.workload}

    async def _admit(self, candidate: Candidate):
        """Policy, integrity and runtime checks for one candidate. Returns its provider."""
        manifest = candidate.manifest
        registered = candidate.source != "unregistered"
        self.policy.check_model(manifest, registered=registered)
        provider = self.provider_for(manifest)
        self.policy.check_endpoint(getattr(provider, "endpoint", None))
        if registered and manifest.status == "available" and manifest.files.get("path"):
            problem = await asyncio.get_running_loop().run_in_executor(None, self.registry.validate, manifest.id)
            if problem:
                raise ModelUnavailable(f"{manifest.id} failed its integrity check: {problem}")
        return provider

    @contextlib.asynccontextmanager
    async def _lease(self, candidate: Candidate, provider, priority: str = "normal"):
        if candidate.source == "unregistered":  # nothing is known about it, so nothing can be scheduled: the runtime decides
            yield None
            return
        async with self.resources.lease(candidate.manifest, provider, priority=priority) as slot:
            yield slot

    def _route(self, model: str, messages: Optional[list], context: Optional[dict], **kwargs) -> Route:
        context = context or {}
        agent = context.get("agent") or self.agent_of(context.get("principal"))
        route = self.router.route(model, messages=messages, purpose=context.get("purpose"), agent=agent, **kwargs)
        if not route.candidates:
            why = "; ".join(f"{k} {v}" for k, v in list(route.rejected.items())[:4]) or "no model of that kind is registered"
            raise ModelUnavailable(f"no local {route.category} model can serve this ({route.workload}): {why}")
        return route

    # -- text generation (LLMClient interface) ----------------------------
    async def tool_protocol(self, model: str) -> str:
        try:
            candidate = self._route(model, None, None).candidates[0]
            return await self.provider_for(candidate.manifest).tool_protocol(candidate.manifest)
        except AIError:
            return "none"

    async def chat(self, messages: list, *, model: str, tools: Optional[list] = None, protocol: str = "none",
                   options: Optional[dict] = None, context: Optional[dict] = None, exclude: tuple = ()) -> AsyncIterator[LLMChunk]:
        """Stream a completion from the best available local model for this request."""
        needed = messages_tokens(messages)
        requires = ("vision",) if any(isinstance(m.get("content"), list) for m in messages) else ()
        route = self._route(model, messages, context, context_tokens=needed, requires=requires, exclude=exclude)
        meta = self._meta(context, route)
        errors: List[str] = []
        blocked = False
        for index, candidate in enumerate(route.candidates[:_MAX_CANDIDATES]):
            manifest, started_output = candidate.manifest, False
            try:
                provider = await self._admit(candidate)
            except AIError as exc:  # refused or unusable: the next candidate is tried, and it passes the same checks
                blocked = blocked or isinstance(exc, OfflineViolation)
                self.totals["blocked"] += isinstance(exc, OfflineViolation)
                errors.append(f"{manifest.id}: {exc}")
                continue
            record = self._begin("generate", manifest, provider, dict(meta, source=candidate.source))
            record["scope"] = "in-process" if not getattr(provider, "endpoint", None) else "loopback"
            try:
                async for chunk in self._stream(candidate, provider, messages, tools, protocol, options or {}, record):
                    started_output = started_output or bool(chunk.text or chunk.tool_calls)
                    chunk.model = manifest.id  # which model actually answered
                    yield chunk
                return
            except (asyncio.CancelledError, GeneratorExit):
                self._end(record, "cancelled")
                raise
            except Cancelled:
                self._end(record, "cancelled")
                raise
            except OfflineViolation as exc:
                self._end(record, "blocked", error=str(exc))
                self.totals["blocked"] += 1
                raise
            except (JarvisError, asyncio.TimeoutError) as exc:
                message = "timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc)
                self._end(record, "error", error=message)
                if isinstance(exc, RuntimeFailure) and exc.oom:
                    await self.resources.report_oom(manifest.id)
                if started_output or isinstance(exc, BudgetExceeded):
                    raise  # half an answer was already delivered, or the caller is over budget: do not start over
                errors.append(f"{manifest.id}: {message}")
                if index + 1 < len(route.candidates[:_MAX_CANDIDATES]):
                    self.totals["fallbacks"] += 1
                    self._obs.emit("ai.inference.fallback", {"from": manifest.id, "to": route.candidates[index + 1].manifest.id,
                                                             "reason": message})
        raise (OfflineViolation if blocked else ModelUnavailable)("no local model could serve the request: " + " | ".join(errors))

    async def _stream(self, candidate: Candidate, provider, messages, tools, protocol, options, record) -> AsyncIterator[LLMChunk]:
        manifest = candidate.manifest
        defaults = dict(manifest.configuration.get("defaultParameters") or {})
        if manifest.configuration.get("temperature") is not None:
            defaults["temperature"] = manifest.configuration["temperature"]
        parameters = {**defaults, **candidate.parameters, **{k: v for k, v in options.items() if v is not None and k != "priority"}}
        timeout = float(parameters.pop("timeout_s", None) or self.config.request_timeout_s)
        own_bracket = isinstance(provider, LLMClientProvider)  # that client implements the bracket convention itself
        use = protocol
        if tools and protocol != "none":
            use = await provider.tool_protocol(manifest)
        emulate = bool(tools) and use == "bracket" and not own_bracket
        sent = messages
        if emulate:
            sent = [{"role": "system", "content": bracket_tool_prompt(tools)}] + to_bracket_messages(messages)
        elif use != "native" and not own_bracket:
            sent = to_bracket_messages(messages)
        request = GenerationRequest(model=provider.served(manifest) if hasattr(provider, "served") else manifest.name, messages=sent,
                                    tools=tools if use == "native" or own_bracket else None, protocol=use, parameters=parameters,
                                    timeout_s=timeout, request_id=record["id"])
        deadline = time.monotonic() + timeout
        first, text_len, usage, finish, calls = None, 0, None, None, []
        held, holding, decided = "", False, not emulate
        started = time.monotonic()
        async with self._lease(candidate, provider, options.get("priority", "normal")):
            stream = provider.stream(request)
            async with contextlib.aclosing(stream):
                iterator = stream.__aiter__()
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise asyncio.TimeoutError()
                    stall = float(getattr(self.config, "stall_timeout_s", 0) or 0)
                    try:
                        chunk = await asyncio.wait_for(iterator.__anext__(), min(remaining, stall) if stall else remaining)
                    except StopAsyncIteration:
                        break
                    except asyncio.TimeoutError:
                        if not stall or deadline - time.monotonic() <= 0:
                            raise
                        self.totals["unresponsive"] = self.totals.get("unresponsive", 0) + 1
                        self._obs.emit("ai.runtime.unresponsive", {"runtime": provider.name, "model": manifest.id, "silent_s": stall,
                                                                   "request": record["id"], "after_output": first is not None})
                        raise RuntimeFailure(f"{provider.name} produced nothing for {stall:.0f} s while running {manifest.id}") from None
                    if record.get("cancel"):
                        raise Cancelled("inference cancelled")
                    text = chunk.text
                    if not decided:  # a bracket-protocol reply that starts with "[" is a tool call: never stream it as speech
                        held += text
                        if held.strip():
                            decided, holding = True, held.lstrip().startswith("[")
                            text = "" if holding else held
                        else:
                            text = ""
                    elif holding:
                        held += text
                        text = ""
                    usage, finish = chunk.usage or usage, getattr(chunk, "finish_reason", None) or finish
                    calls.extend(chunk.tool_calls)
                    if text:
                        if first is None:
                            first = round((time.monotonic() - started) * 1000, 1)
                        text_len += len(text)
                        yield LLMChunk(text=text)
        tail = ""
        if holding:
            parsed = parse_bracket_calls(held)
            calls, tail = (parsed, "") if parsed else (calls, held)
            text_len += len(tail)
        elapsed = time.monotonic() - started
        completion = (usage or {}).get("completion_tokens") or estimate_tokens("x" * text_len)
        generating = max(1e-6, elapsed - (first or 0) / 1000)
        self._end(record, "ok", ttft_ms=first, prompt_tokens=(usage or {}).get("prompt_tokens") or messages_tokens(messages),
                  completion_tokens=completion, tokens_per_s=round(completion / generating, 1) if text_len else None, finish_reason=finish)
        final = LLMChunk(text=tail, tool_calls=calls, done=True, usage=usage)
        final.finish_reason = finish
        yield final

    async def complete(self, prompt: str, *, model: str, system: Optional[str] = None, context: Optional[dict] = None) -> str:
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return "".join([chunk.text async for chunk in self.chat(messages, model=model, context=context)])

    # -- generation with validation and escalation ------------------------
    async def generate(self, messages: list, *, model: str = "@default", expect: Optional[dict] = None, tools: Optional[list] = None,
                       options: Optional[dict] = None, context: Optional[dict] = None,
                       evaluate: Optional[Callable[[str], Any]] = None) -> dict:
        """One complete answer, checked. If the checks fail and a stronger local model exists, it is asked once more.

        ``evaluate`` is an optional independent judge (for example APOLLO):
        ``async (text) -> list of problems``. A model's own statement of
        confidence is never consulted.
        """
        protocol = await self.tool_protocol(model) if tools else "none"

        async def attempt(msgs, target, exclude=()):
            text, calls, used, finish = [], [], None, None
            async for chunk in self.chat(msgs, model=target, tools=tools, protocol=protocol, options=options, context=context, exclude=exclude):
                text.append(chunk.text)
                calls.extend(chunk.tool_calls)
                used, finish = getattr(chunk, "model", used), getattr(chunk, "finish_reason", None) or finish
            body = "".join(text)
            problems = self.escalation.issues(body, finish_reason=finish, expect=expect, tool_calls=calls, tools=tools)
            if evaluate is not None and not problems:
                judged = evaluate(body)
                problems += list((await judged) if asyncio.iscoroutine(judged) else judged or [])
            return {"model": used, "text": body, "tool_calls": calls, "issues": problems}

        first = await attempt(messages, model)
        attempts, best = [first], first
        route = self._route(model, messages, context)
        workload = route.workload
        tries = 0
        while best["issues"] and self.config.escalation and tries < self.config.max_escalations:
            tries += 1
            current = self.registry.get(best["model"]) if self.registry.has(best["model"]) else route.candidates[0].manifest
            stronger = self.escalation.stronger(route, current, lambda m: self.router._quality(m, workload))
            if stronger is None:
                break
            self.totals["escalations"] += 1
            self._obs.emit("ai.inference.escalated", {"from": current.id, "to": stronger.manifest.id, "issues": best["issues"], "workload": workload})
            try:
                second = await attempt(self.escalation.compact(messages, best["text"], best["issues"]), stronger.manifest.id)
            except AIError as exc:
                attempts.append({"model": stronger.manifest.id, "text": "", "tool_calls": [], "issues": [f"failed: {exc}"]})
                break
            attempts.append(second)
            if len(second["issues"]) < len(best["issues"]):  # compare the two results; keep the one with fewer problems
                self.escalation.record(workload, current.id, False)
                self.escalation.record(workload, second["model"], not second["issues"], escalated_to=True)
                best = second
            else:
                self.escalation.record(workload, second["model"], False)
        if len(attempts) == 1 and first["model"]:
            self.escalation.record(workload, first["model"], not first["issues"])
        return {"text": best["text"], "tool_calls": best["tool_calls"], "model": best["model"], "issues": best["issues"],
                "escalated": best is not first, "attempts": [{"model": a["model"], "issues": a["issues"]} for a in attempts],
                "workload": workload}

    # -- other modalities -------------------------------------------------
    async def invoke(self, operation: str, *args, model: Optional[str] = None, category: Optional[str] = None,
                     workload: Optional[str] = None, context: Optional[dict] = None, language: Optional[str] = None, **kwargs):
        """Run a non-text operation (embed, rerank, transcribe, synthesize, describe, describe_audio, generate_image) on a local model.

        Returns ``(result, model_id)``.
        """
        route = self._route(model or "@default", None, context, category=category, workload=workload, language=language)
        meta = self._meta(context, route)
        errors, blocked = [], False
        if operation == "transcribe":
            kwargs["language"] = language  # the engine needs it too, not only the router
        for candidate in route.candidates[:_MAX_CANDIDATES]:
            manifest = candidate.manifest
            try:
                provider = await self._admit(candidate)
                if not supports(provider, operation):
                    raise ModelUnavailable(f"runtime {provider.name} does not implement {operation}")
            except AIError as exc:
                blocked = blocked or isinstance(exc, OfflineViolation)
                self.totals["blocked"] += isinstance(exc, OfflineViolation)
                errors.append(f"{manifest.id}: {exc}")
                continue
            record = self._begin(operation, manifest, provider, dict(meta, source=candidate.source))
            record["scope"] = "in-process" if not getattr(provider, "endpoint", None) else "loopback"
            try:
                async with self._lease(candidate, provider):
                    result = await asyncio.wait_for(getattr(provider, operation)(manifest, *args, **kwargs),
                                                    self.config.request_timeout_s * (3 if operation == "generate_image" else 1))
                self._end(record, "ok")
                return result, manifest.id
            except asyncio.CancelledError:
                self._end(record, "cancelled")
                raise
            except OfflineViolation as exc:
                self._end(record, "blocked", error=str(exc))
                raise
            except (JarvisError, asyncio.TimeoutError) as exc:
                message = "timed out" if isinstance(exc, asyncio.TimeoutError) else str(exc)
                self._end(record, "error", error=message)
                if isinstance(exc, RuntimeFailure) and exc.oom:
                    await self.resources.report_oom(manifest.id)
                errors.append(f"{manifest.id}: {message}")
        raise (OfflineViolation if blocked else ModelUnavailable)(f"no local model could {operation}: " + " | ".join(errors))

    async def embed(self, texts: List[str], *, model: Optional[str] = None, context: Optional[dict] = None) -> dict:
        vectors, used = await self.invoke("embed", list(texts), model=model, category="embedding", context=context)
        return {"vectors": vectors, "model": used}

    async def rerank(self, query: str, documents: List[str], *, top_n: Optional[int] = None, model: Optional[str] = None) -> dict:
        rows, used = await self.invoke("rerank", query, list(documents), top_n, model=model, category="reranker")
        return {"results": rows, "model": used}

    async def transcribe(self, audio: bytes, *, language: Optional[str] = None, timestamps: bool = False, model: Optional[str] = None) -> dict:
        result, used = await self.invoke("transcribe", audio, model=model, category="asr", language=language, timestamps=timestamps)
        return dict(result, model=used)

    async def synthesize(self, text: str, *, voice: Optional[str] = None, speed: float = 1.0, format: str = "wav",
                         language: Optional[str] = None, model: Optional[str] = None) -> dict:
        audio, used = await self.invoke("synthesize", text, model=model, category="tts", language=language, voice=voice, speed=speed, format=format)
        return {"audio": audio, "model": used, "format": format}

    async def describe(self, images: List[bytes], prompt: str, *, model: Optional[str] = None, parameters: Optional[dict] = None) -> dict:
        text, used = await self.invoke("describe", list(images), prompt, model=model, category="multimodal", parameters=parameters)
        return {"text": text, "model": used}

    async def describe_audio(self, audio: bytes, prompt: str, *, model: Optional[str] = None, parameters: Optional[dict] = None) -> dict:
        text, used = await self.invoke("describe_audio", audio, prompt, model=model, category="audio", parameters=parameters)
        return {"text": text, "model": used}

    async def classify(self, texts: List[str], *, model: Optional[str] = None, top_k: int = 3) -> dict:
        rows, used = await self.invoke("classify", list(texts), model=model, category="classification", top_k=top_k)
        return {"results": rows, "model": used}

    async def generate_image(self, prompt: str, *, model: Optional[str] = None, parameters: Optional[dict] = None,
                             init_image: Optional[bytes] = None, mask: Optional[bytes] = None) -> dict:
        images, used = await self.invoke("generate_image", prompt, model=model, category="image-generation", parameters=parameters,
                                         init_image=init_image, mask=mask)
        return {"images": images, "model": used}

    # -- views -----------------------------------------------------------
    def snapshot(self) -> dict:
        now = time.time()
        return {"active": [dict({k: v for k, v in r.items() if k != "cancel"}, running_ms=round((now - r["started"]) * 1000)) for r in self.active.values()],
                "recent": list(self.recent)[-60:], "models": self.stats, "totals": dict(self.totals)}
