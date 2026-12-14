"""Dynamic tool forging: create, test, publish, version and retire tools at runtime.

A forged tool is a validated, serialisable *definition* — never a live Python
object — stored in :class:`ToolRepository`. A *provider* turns a definition of
its kind into an executor:

``composite``  a dependency graph of existing tools (no code at all);
``http``       a declarative HTTPS request template;
``prompt``     a model call with a fixed template;
``python``     a ``run(args)`` function executed in the sandbox subprocess.

Lifecycle::

    draft ──test──▶ draft (with report) ──publish + approval──▶ published
                                                   │                │
                                              rejected     deactivate / rollback

Nothing a definition describes can run before it is published, publishing an
agent's draft always needs a human decision, and a forged tool never widens
what its caller may do: composite steps are authorised against the *caller*,
and a tool's declared capabilities must be held by whoever invokes it.
"""

import asyncio
import ipaddress
import json
import os
import re
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Optional, Protocol

from jarvis_core.errors import JarvisError, NotFound, PermissionDenied, SchemaValidationError, ToolExecutionError
from jarvis_core.schema import check_schema, validate
from jarvis_core.tracing import Observability
from jarvis_tools.contracts import ToolCall, ToolSpec
from jarvis_tools.engine import ToolContext, ToolExecutionEngine
from jarvis_tools.permissions import ApprovalBroker
from jarvis_tools.registry import tool
from jarvis_tools.repository import ToolRepository
from jarvis_tools.sandbox import check_code, run_sandboxed, sandbox_interpreter
from jarvis_tools.scheduler import _TEMPLATE, build_graph, rename_refs, resolve_refs

KINDS = ("composite", "http", "prompt", "python")

DEFINITION_SCHEMA = {
    "type": "object",
    "required": ["name", "description", "kind", "config"],
    "additionalProperties": False,
    "properties": {
        "name": {"type": "string", "pattern": "^[a-z][a-z0-9_]{2,47}$"},
        "description": {"type": "string", "minLength": 8, "maxLength": 600},
        "kind": {"enum": list(KINDS)},
        "input_schema": {"type": "object", "default": {"type": "object", "properties": {}}},
        "output_schema": {"type": ["object", "null"], "default": None},
        "side_effects": {"enum": ["none", "read", "write", "external"]},
        "capabilities": {"type": "array", "items": {"type": "string"}, "default": []},
        "timeout_s": {"type": "number", "minimum": 0.1, "maximum": 300},
        "config": {"type": "object"},
        "tests": {
            "type": "array",
            "maxItems": 20,
            "default": [],
            "items": {
                "type": "object",
                "required": ["args"],
                "properties": {
                    "name": {"type": "string"},
                    "args": {"type": "object"},
                    "expect": {"type": "object", "default": {}},
                },
            },
        },
        "tags": {"type": "array", "items": {"type": "string"}, "default": []},
    },
}


class ToolProvider(Protocol):
    kind: str

    def validate(self, definition: dict, factory: "DynamicToolFactory") -> None:
        """Raise SchemaValidationError if the definition's config is unusable."""

    def capabilities(self, definition: dict, factory: "DynamicToolFactory") -> set:
        """Capabilities a caller must hold, beyond those the definition declares."""

    def side_effects(self, definition: dict, factory: "DynamicToolFactory") -> str:
        """Strongest side effect the tool can have."""

    def build(self, definition: dict, factory: "DynamicToolFactory") -> Callable:
        """Return ``async executor(ctx, **args)``."""


_EFFECT_RANK = {"none": 0, "read": 1, "write": 2, "external": 3}


def _render(template: Any, args: dict, *, quote: bool = False) -> Any:
    """Fill ``{{input.x}}`` placeholders from the call arguments."""
    if isinstance(template, str) and quote:
        def sub(match: re.Match) -> str:
            if match.group(1) != "input":
                return match.group(0)
            value = resolve_refs("{{input" + match.group(2) + "}}", {"input": args})
            return urllib.parse.quote(str(value), safe="")
        return _TEMPLATE.sub(sub, template)
    return resolve_refs(template, {"input": args}, strict=False)


# -- composite -------------------------------------------------------------
class CompositeProvider:
    kind = "composite"
    _CONFIG = {
        "type": "object",
        "required": ["steps"],
        "properties": {
            "steps": {
                "type": "array", "minItems": 1, "maxItems": 16,
                "items": {
                    "type": "object", "required": ["id", "tool"],
                    "properties": {
                        "id": {"type": "string", "pattern": "^[A-Za-z][A-Za-z0-9_]{0,31}$"},
                        "tool": {"type": "string"},
                        "args": {"type": "object", "default": {}},
                        "depends_on": {"type": "array", "items": {"type": "string"}, "default": []},
                    },
                },
            },
            "output": {},
        },
    }

    def _steps(self, definition: dict) -> list:
        return validate(definition["config"], self._CONFIG, path="config")["steps"]

    def validate(self, definition: dict, factory: "DynamicToolFactory") -> None:
        steps = self._steps(definition)
        if any(s["id"] == "input" for s in steps):
            raise SchemaValidationError("config.steps: 'input' is reserved for the tool's own arguments")
        build_graph(ToolCall(s["id"], s["tool"], s["args"], tuple(s["depends_on"])) for s in steps)
        for step in steps:
            if step["tool"] == definition["name"]:
                raise SchemaValidationError(f"step '{step['id']}' makes the tool call itself")
            if not factory.engine.registry.has(step["tool"]):
                raise SchemaValidationError(f"step '{step['id']}' uses unknown tool '{step['tool']}'")
            if definition["name"] in factory.dependencies(step["tool"]):
                raise SchemaValidationError(f"step '{step['id']}' would create a cycle through '{step['tool']}'")

    def _inner_specs(self, definition: dict, factory: "DynamicToolFactory") -> list:
        return [factory.engine.registry.spec(s["tool"]) for s in self._steps(definition)
                if factory.engine.registry.has(s["tool"])]

    def capabilities(self, definition, factory) -> set:
        return set().union(*(spec.capabilities for spec in self._inner_specs(definition, factory)))

    def side_effects(self, definition, factory) -> str:
        return max((s.side_effects for s in self._inner_specs(definition, factory)), key=_EFFECT_RANK.get, default="none")

    def build(self, definition: dict, factory: "DynamicToolFactory") -> Callable:
        steps = self._steps(definition)
        output_template = definition["config"].get("output")
        engine, max_depth = factory.engine, factory.max_depth

        async def execute(ctx: ToolContext, **args: Any) -> Any:
            if ctx.depth >= max_depth:
                raise ToolExecutionError(f"composite tools are nested deeper than {max_depth} levels")
            # Step ids are namespaced by this invocation so nested and repeated
            # runs never collide in the engine's invocation history.
            ids = {s["id"]: f"{ctx.call_id}-{s['id']}" for s in steps}
            calls = [
                ToolCall(ids[s["id"]], s["tool"], rename_refs(_render(s["args"], args), ids),
                         tuple(ids[d] for d in s["depends_on"]), group=ctx.call_id)
                for s in steps
            ]
            results = {}
            # Steps run as the *caller*: composition cannot reach a tool the
            # caller is not itself authorised to use.
            async for result in engine.run_batch(calls, ctx.principal, deadline=ctx.deadline,
                                                 depth=ctx.depth + 1, dry_run=ctx.dry_run):
                results[result.call_id] = result
            failed = [(sid, results[cid]) for sid, cid in ids.items() if results[cid].status not in ("ok", "skipped")]
            if failed:
                sid, result = failed[0]
                raise ToolExecutionError(f"step '{sid}' failed: {(result.error or {}).get('message', result.status)}")
            outputs = {sid: results[cid].output for sid, cid in ids.items()}
            if output_template is None:
                return outputs[steps[-1]["id"]]
            return resolve_refs(output_template, dict(outputs, input=args), lenient=ctx.dry_run)

        return execute


# -- http ------------------------------------------------------------------
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # a redirect could lead to a host the definition never named
        return None


_ENV_REF = re.compile(r"\$\{env:([A-Z][A-Z0-9_]*)\}")


class HttpProvider:
    kind = "http"
    _CONFIG = {
        "type": "object",
        "required": ["url"],
        "additionalProperties": False,
        "properties": {
            "method": {"enum": ["GET", "POST", "PUT", "PATCH", "DELETE"], "default": "GET"},
            "url": {"type": "string", "minLength": 9},
            "query": {"type": "object", "default": {}},
            "headers": {"type": "object", "default": {}},
            "json_body": {},
            "response": {"enum": ["json", "text"], "default": "json"},
            "extract": {"type": "string"},
            "allow_private_network": {"type": "boolean", "default": False},
            "max_bytes": {"type": "integer", "minimum": 1, "maximum": 4194304, "default": 262144},
        },
    }

    def _config(self, definition: dict) -> dict:
        return validate(definition["config"], self._CONFIG, path="config")

    def validate(self, definition: dict, factory) -> None:
        config = self._config(definition)
        parts = urllib.parse.urlsplit(config["url"])
        if "{{" in (parts.scheme + parts.netloc):
            raise SchemaValidationError("config.url: scheme and host must be fixed, not templated")
        if parts.scheme != "https" and not (parts.scheme == "http" and config["allow_private_network"]):
            raise SchemaValidationError("config.url: only https URLs are allowed")
        if not parts.hostname:
            raise SchemaValidationError("config.url: missing host")
        for name, value in config["headers"].items():
            if not isinstance(value, str):
                raise SchemaValidationError(f"config.headers.{name}: must be a string")
            if re.search(r"(?i)authorization|api[-_]?key|token|cookie", name) and not _ENV_REF.search(value):
                # Credentials are referenced, never embedded: definitions are
                # stored, shown to approvers and returned by the control API.
                raise SchemaValidationError(
                    f"config.headers.{name}: secrets must be referenced as ${{env:VARIABLE}}, not written inline"
                )

    def capabilities(self, definition, factory) -> set:
        return {"network"}

    def side_effects(self, definition, factory) -> str:
        return "read" if self._config(definition)["method"] == "GET" else "external"

    @staticmethod
    def _check_host(host: str, allow_private: bool) -> None:
        try:
            addresses = {info[4][0] for info in socket.getaddrinfo(host, None)}
        except socket.gaierror as exc:
            raise ToolExecutionError(f"cannot resolve host '{host}': {exc}", retryable=True) from exc
        if allow_private:
            return
        for address in addresses:
            ip = ipaddress.ip_address(address.split("%")[0])
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_multicast or ip.is_unspecified:
                raise PermissionDenied(f"host '{host}' resolves to a non-public address ({ip})")

    def build(self, definition: dict, factory) -> Callable:
        config = self._config(definition)
        timeout = float(definition.get("timeout_s") or 15.0)
        opener = urllib.request.build_opener(_NoRedirect)

        def request(args: dict, dry_run: bool) -> Any:
            url = _render(config["url"], args, quote=True)
            query = {k: _render(v, args) for k, v in config["query"].items()}
            if query:
                url += ("&" if "?" in url else "?") + urllib.parse.urlencode(
                    {k: v if isinstance(v, str) else json.dumps(v) for k, v in query.items() if v is not None})
            body = _render(config.get("json_body"), args) if "json_body" in config else None
            if dry_run and config["method"] != "GET":
                return {"simulated": True, "method": config["method"], "url": url, "json_body": body}
            headers = {"User-Agent": "jarvis-local", "Accept": "application/json"}
            for name, value in config["headers"].items():
                def env(match: re.Match) -> str:
                    secret = os.environ.get(match.group(1))
                    if secret is None:
                        raise ToolExecutionError(f"environment variable {match.group(1)} is not set")
                    return secret
                headers[name] = _ENV_REF.sub(env, str(_render(value, args)))
            data = None
            if body is not None:
                data = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            self._check_host(urllib.parse.urlsplit(url).hostname or "", config["allow_private_network"])
            req = urllib.request.Request(url, data=data, headers=headers, method=config["method"])
            try:
                with opener.open(req, timeout=timeout) as response:  # noqa: S310 - scheme validated above
                    raw = response.read(config["max_bytes"] + 1)
            except urllib.error.HTTPError as exc:
                raise ToolExecutionError(f"HTTP {exc.code} from {urllib.parse.urlsplit(url).hostname}",
                                         retryable=exc.code >= 500) from exc
            except OSError as exc:
                raise ToolExecutionError(f"request failed: {exc}", retryable=True) from exc
            if len(raw) > config["max_bytes"]:
                raise ToolExecutionError(f"response larger than {config['max_bytes']} bytes")
            text = raw.decode("utf-8", "replace")
            if config["response"] == "text":
                return text
            try:
                value = json.loads(text)
            except ValueError as exc:
                raise ToolExecutionError("response is not valid JSON") from exc
            if config.get("extract"):
                value = resolve_refs({"$ref": "r." + config["extract"]}, {"r": value})
            return value

        async def execute(ctx: ToolContext, **args: Any) -> Any:
            return await asyncio.to_thread(request, args, ctx.dry_run)

        return execute


# -- prompt ----------------------------------------------------------------
class PromptProvider:
    kind = "prompt"
    _CONFIG = {
        "type": "object", "required": ["template"], "additionalProperties": False,
        "properties": {
            "template": {"type": "string", "minLength": 8, "maxLength": 8000},
            "system": {"type": "string", "maxLength": 4000},
            "json_output": {"type": "boolean", "default": False},
        },
    }

    def validate(self, definition, factory) -> None:
        validate(definition["config"], self._CONFIG, path="config")
        if factory.llm is None:
            raise SchemaValidationError("prompt tools need a language model, and none is configured")

    def capabilities(self, definition, factory) -> set:
        return set()

    def side_effects(self, definition, factory) -> str:
        return "none"

    def build(self, definition, factory) -> Callable:
        config = validate(definition["config"], self._CONFIG, path="config")

        async def execute(ctx: ToolContext, **args: Any) -> Any:
            prompt = _render(config["template"], args)
            text = await factory.llm.complete(str(prompt), model=factory.model, system=config.get("system"))
            if not config["json_output"]:
                return text.strip()
            from jarvis_agents.llm import extract_json

            try:
                return extract_json(text)
            except ValueError as exc:
                raise ToolExecutionError("the model did not return JSON", retryable=True) from exc

        return execute


# -- python ----------------------------------------------------------------
class PythonProvider:
    kind = "python"
    _CONFIG = {
        "type": "object", "required": ["code"], "additionalProperties": False,
        "properties": {"code": {"type": "string", "minLength": 16, "maxLength": 20000}},
    }

    def validate(self, definition, factory) -> None:
        config = validate(definition["config"], self._CONFIG, path="config")
        problems = check_code(config["code"])
        if problems:
            raise SchemaValidationError("config.code: " + "; ".join(problems[:5]))
        if sandbox_interpreter(factory.sandbox.get("interpreter")) is None:
            raise SchemaValidationError("python tools need a Python interpreter; set tools.sandbox_python")
        if not definition.get("tests"):
            raise SchemaValidationError("python tools must ship at least one test case")

    def capabilities(self, definition, factory) -> set:
        return set()  # the sandbox has no network, filesystem or process access to grant

    def side_effects(self, definition, factory) -> str:
        return "none"

    def build(self, definition, factory) -> Callable:
        code = definition["config"]["code"]
        limits = dict(factory.sandbox)

        async def execute(ctx: ToolContext, **args: Any) -> Any:
            return await run_sandboxed(code, args, **limits)

        return execute


# -- templates -------------------------------------------------------------
TEMPLATES = {
    "http_json_get": {
        "summary": "Fetch JSON from an HTTPS endpoint with one query parameter.",
        "params": {"name": "tool name", "description": "what it returns", "url": "https URL", "param": "query parameter"},
        "build": lambda p: {
            "name": p["name"], "description": p["description"], "kind": "http",
            "input_schema": {"type": "object", "properties": {p["param"]: {"type": "string"}}, "required": [p["param"]]},
            "config": {"url": p["url"], "query": {p["param"]: "{{input." + p["param"] + "}}"}},
        },
    },
    "pipeline": {
        "summary": "Run existing tools in sequence, feeding each output to the next.",
        "params": {"name": "tool name", "description": "what it does", "tools": "ordered list of tool names"},
        "build": lambda p: {
            "name": p["name"], "description": p["description"], "kind": "composite",
            "input_schema": {"type": "object", "properties": {"input": {}}},
            "config": {"steps": [
                {"id": f"s{i}", "tool": name,
                 "args": {"input": {"$ref": "input.input"}} if i == 0 else {"input": {"$ref": f"s{i - 1}"}}}
                for i, name in enumerate(p["tools"])
            ]},
        },
    },
    "prompt_transform": {
        "summary": "Transform text with a fixed instruction to the language model.",
        "params": {"name": "tool name", "description": "what it does", "instruction": "what to do with the text"},
        "build": lambda p: {
            "name": p["name"], "description": p["description"], "kind": "prompt",
            "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]},
            "config": {"template": p["instruction"] + "\n\n{{input.text}}"},
        },
    },
    "python_function": {
        "summary": "A pure function over the arguments, run in the sandbox.",
        "params": {"name": "tool name", "description": "what it computes", "code": "def run(args): ...",
                   "input_schema": "JSON schema", "tests": "list of {args, expect}"},
        "build": lambda p: {
            "name": p["name"], "description": p["description"], "kind": "python",
            "input_schema": p.get("input_schema") or {"type": "object", "properties": {}},
            "config": {"code": p["code"]}, "tests": p.get("tests") or [],
        },
    },
}

_DRAFT_PROMPT = """Design a tool for an AI assistant. Reply with ONE JSON object and nothing else.

Request: {instruction}

The JSON object has: "name" (snake_case), "description" (when to use it), "kind", "input_schema"
(JSON Schema for the arguments), "config", and "tests" (list of {{"args": {{...}}, "expect": {{"contains": ...}}}}).

Kinds and their "config":
- "composite": {{"steps": [{{"id": "s1", "tool": "<existing tool>", "args": {{...}}, "depends_on": []}}], "output": <optional>}}
  Use {{"$ref": "input.<arg>"}} for the tool's own arguments and {{"$ref": "<step id>.<field>"}} for step outputs.
- "http": {{"method": "GET", "url": "https://host/path", "query": {{"q": "{{{{input.q}}}}"}}, "extract": "optional.path"}}
- "prompt": {{"template": "instruction text with {{{{input.text}}}}"}}
- "python": {{"code": "def run(args):\\n    ..."}}  pure computation only; allowed imports: math, json, re, datetime,
  statistics, itertools, collections. Needs at least one test.

Prefer "composite" when existing tools suffice. Existing tools:
{tools}
"""


class DynamicToolFactory:
    def __init__(
        self,
        engine: ToolExecutionEngine,
        repository: ToolRepository,
        approvals: ApprovalBroker,
        obs: Observability,
        *,
        llm: Any = None,
        model: Optional[str] = None,
        sandbox: Optional[dict] = None,
        max_depth: int = 4,
    ):
        self.engine = engine
        self.repository = repository
        self.approvals = approvals
        self.obs = obs
        self.llm = llm
        self.model = model
        self.sandbox = sandbox or {}
        self.max_depth = max_depth
        self.providers: dict = {}
        for provider in (CompositeProvider(), HttpProvider(), PromptProvider(), PythonProvider()):
            self.register_provider(provider)

    def register_provider(self, provider: ToolProvider) -> None:
        """Add an implementation provider (a new ``kind``)."""
        self.providers[provider.kind] = provider

    # -- definition handling ---------------------------------------------
    def normalise(self, definition: dict) -> dict:
        """Validate a definition end to end and return it with defaults filled."""
        definition = validate(definition, DEFINITION_SCHEMA, path="definition")
        check_schema(definition["input_schema"], path="input_schema")
        if "ctx" in (definition["input_schema"].get("properties") or {}):
            raise SchemaValidationError("input_schema: 'ctx' is a reserved argument name")
        if definition["output_schema"] is not None:
            check_schema(definition["output_schema"], path="output_schema")
        registry = self.engine.registry
        if registry.has(definition["name"]) and registry.spec(definition["name"]).source != "dynamic":
            raise SchemaValidationError(f"'{definition['name']}' is a built-in or external tool and cannot be redefined")
        provider = self.providers.get(definition["kind"])
        if provider is None:
            raise SchemaValidationError(f"no provider for kind '{definition['kind']}'")
        provider.validate(definition, self)
        for index, case in enumerate(definition["tests"]):
            validate(case["args"], definition["input_schema"], path=f"tests[{index}].args", coerce=True)
        return definition

    def dependencies(self, name: str, _seen: Optional[set] = None) -> set:
        """Names of the tools ``name`` (transitively) calls, for cycle detection."""
        seen = _seen if _seen is not None else set()
        try:
            definition = self.repository.published(name)[0]["definition"]
        except IndexError:
            return seen
        if definition["kind"] == "composite":
            for step in definition["config"]["steps"]:
                if step["tool"] not in seen:
                    seen.add(step["tool"])
                    self.dependencies(step["tool"], seen)
        return seen

    def spec_for(self, definition: dict, version: int) -> ToolSpec:
        provider = self.providers[definition["kind"]]
        derived = provider.side_effects(definition, self)
        declared = definition.get("side_effects") or derived
        # A definition may declare itself *more* dangerous than derived, never less.
        effects = max(declared, derived, key=_EFFECT_RANK.get)
        return ToolSpec(
            name=definition["name"], description=definition["description"], version=version,
            input_schema=definition["input_schema"], output_schema=definition["output_schema"],
            side_effects=effects,
            capabilities=set(definition["capabilities"]) | provider.capabilities(definition, self),
            timeout_s=definition.get("timeout_s"), idempotent=effects in ("none", "read"),
            source="dynamic", tags=tuple(definition["tags"]) + (definition["kind"],),
            orchestrates=definition["kind"] == "composite",
        )

    # -- lifecycle --------------------------------------------------------
    def draft(self, definition: dict, *, created_by: str, note: Optional[str] = None) -> dict:
        """Validate and store a new version of a tool as a draft. Nothing becomes callable."""
        definition = self.normalise(definition)
        record = self.repository.add_version(definition, created_by=created_by, note=note)
        self.obs.emit("forge.draft", {"name": record["name"], "version": record["version"], "kind": definition["kind"],
                                      "created_by": created_by})
        return record

    def from_template(self, template: str, params: dict, *, created_by: str) -> dict:
        if template not in TEMPLATES:
            raise NotFound(f"unknown tool template '{template}'")
        try:
            definition = TEMPLATES[template]["build"](params)
        except KeyError as exc:
            raise SchemaValidationError(f"template '{template}' needs parameter {exc}") from exc
        return self.draft(definition, created_by=created_by, note=f"from template {template}")

    async def draft_from_instruction(self, instruction: str, *, created_by: str) -> dict:
        """Ask the model to write a definition for ``instruction``; store it as a draft.

        The model's output is treated as untrusted data: it goes through the
        same validation as a hand-written definition, with one repair attempt.
        """
        if self.llm is None:
            raise ToolExecutionError("no language model is available to draft tools")
        from jarvis_agents.llm import extract_json

        catalog = "\n".join(f"- {s.name}: {s.description}" for s in self.engine.visible_tools(created_by))
        prompt = _DRAFT_PROMPT.format(instruction=instruction, tools=catalog or "(none)")
        problem = ""
        for _ in range(2):
            raw = await self.llm.complete(prompt + problem, model=self.model)
            try:
                return self.draft(extract_json(raw), created_by=created_by, note=f"generated from: {instruction[:200]}")
            except (ValueError, JarvisError) as exc:
                problem = f"\nYour previous answer was rejected: {exc}\nReturn a corrected JSON object."
        raise ToolExecutionError(f"the model could not produce a valid tool definition ({problem.strip()})")

    async def test(self, name: str, version: Optional[int] = None, *, cases: Optional[list] = None,
                   principal: Optional[str] = None) -> dict:
        """Run a definition's test cases in simulation and store the report.

        The executor is built but not registered. Pure and read-only steps
        really run; anything with side effects is simulated by the engine.
        """
        record = self.repository.get(name, version)
        definition = record["definition"]
        executor = self.providers[definition["kind"]].build(definition, self)
        principal = principal or record["created_by"]
        timeout = float(definition.get("timeout_s") or self.engine.default_timeout_s)
        report = {"name": name, "version": record["version"], "ran_at": time.time(), "cases": []}
        for index, case in enumerate(cases if cases is not None else definition["tests"]):
            started = time.perf_counter()
            entry = {"name": case.get("name") or f"case {index + 1}", "args": case["args"], "passed": False}
            ctx = ToolContext(principal, f"test-{name}-{index}", self.obs, services=self.engine.services, dry_run=True)
            expect = case.get("expect") or {}
            try:
                args = validate(case["args"], definition["input_schema"], path="args", coerce=True)
                with self.obs.span(f"forge-test:{name}", "tool", tool=name, simulated=True):
                    output = await asyncio.wait_for(executor(ctx, **args), timeout)
                if definition["output_schema"]:
                    validate(output, definition["output_schema"], path="output")
                entry["output"] = output
                entry["passed"], entry["detail"] = self._check_expectation(output, expect)
            except Exception as exc:  # a failing case is a result, not a crash
                entry["error"] = f"{type(exc).__name__}: {exc}"
                entry["passed"] = bool(expect.get("error"))
                entry["detail"] = "failed as expected" if entry["passed"] else "raised"
            entry["duration_ms"] = round((time.perf_counter() - started) * 1000.0, 2)
            report["cases"].append(entry)
        report["passed"] = all(c["passed"] for c in report["cases"])
        report["summary"] = f"{sum(c['passed'] for c in report['cases'])}/{len(report['cases'])} cases passed"
        self.repository.set_test_report(name, record["version"], report)
        self.obs.emit("forge.test", {"name": name, "version": record["version"], "passed": report["passed"],
                                     "summary": report["summary"]})
        return report

    @staticmethod
    def _check_expectation(output: Any, expect: dict) -> tuple:
        if expect.get("error"):
            return False, "expected an error but the tool succeeded"
        if "equals" in expect and output != expect["equals"]:
            return False, f"expected {expect['equals']!r}, got {output!r}"
        if "contains" in expect:
            wanted = expect["contains"]
            if isinstance(wanted, dict):
                if not isinstance(output, dict) or any(output.get(k) != v for k, v in wanted.items()):
                    return False, f"output does not contain {wanted!r}"
            elif str(wanted) not in (output if isinstance(output, str) else json.dumps(output, default=str)):
                return False, f"output does not contain {wanted!r}"
        return True, "ok"

    async def publish(self, name: str, version: Optional[int] = None, *, requested_by: str) -> dict:
        """Make a tested draft callable. Needs approval unless the operator asks directly."""
        record = self.repository.get(name, version)
        definition = self.normalise(record["definition"])  # the registry may have changed since drafting
        report = record["test_report"]
        if definition["tests"] and report is None:
            report = await self.test(name, record["version"])
        if report is not None and not report["passed"]:
            raise ToolExecutionError(f"'{name}' v{record['version']} fails its tests ({report['summary']}); fix and re-test")
        spec = self.spec_for(definition, record["version"])
        approved_by = requested_by
        if not self.engine.permissions.is_admin(requested_by):
            decision = await self.approvals.request(
                requested_by, "tool.publish", f"{requested_by} wants to publish tool '{name}' (v{record['version']}, {definition['kind']})",
                {"definition": definition, "side_effects": spec.side_effects, "capabilities": sorted(spec.capabilities),
                 "tests": (report or {}).get("summary", "no tests")},
            )
            if decision.status != "approved":
                self.repository.set_status(name, record["version"], "rejected", note=decision.reason)
                self.obs.emit("forge.rejected", {"name": name, "version": record["version"], "reason": decision.reason})
                raise PermissionDenied(f"publishing '{name}' was not approved: {decision.reason or decision.status}")
            approved_by = decision.resolved_by or "operator"
        self._activate(record, definition, approved_by)
        return self.repository.get(name, record["version"])

    def _activate(self, record: dict, definition: dict, approved_by: Optional[str]) -> None:
        spec = self.spec_for(definition, record["version"])
        executor = self.providers[definition["kind"]].build(definition, self)
        for other in self.repository.published(record["name"]):
            if other["version"] != record["version"]:
                self.repository.set_status(other["name"], other["version"], "superseded")
        self.engine.registry.register(spec, executor, replace=True)
        self.repository.set_status(record["name"], record["version"], "published", approved_by=approved_by)
        self.obs.emit("forge.published", {"name": spec.name, "version": spec.version, "side_effects": spec.side_effects,
                                          "capabilities": sorted(spec.capabilities), "approved_by": approved_by})

    def deactivate(self, name: str, *, by: str) -> None:
        """Withdraw a published tool immediately; its definitions are kept."""
        published = self.repository.published(name)
        if not published:
            raise NotFound(f"tool '{name}' is not published")
        self.engine.registry.unregister(name)
        for record in published:
            self.repository.set_status(name, record["version"], "deactivated", note=f"deactivated by {by}")
        self.obs.emit("forge.deactivated", {"name": name, "by": by})

    def rollback(self, name: str, to_version: int, *, by: str) -> dict:
        """Re-activate an earlier version that was approved before."""
        record = self.repository.get(name, to_version)
        if record["approved_by"] is None:
            raise PermissionDenied(f"'{name}' v{to_version} was never approved and cannot be rolled back to")
        if not self.engine.permissions.is_admin(by):
            raise PermissionDenied("only the operator may roll back a tool")
        self._activate(record, self.normalise(record["definition"]), record["approved_by"])
        self.obs.emit("forge.rollback", {"name": name, "version": to_version, "by": by})
        return self.repository.get(name, to_version)

    def load_published(self) -> list:
        """Re-register published tools at start-up. A definition that no longer validates is skipped."""
        loaded, pending = [], self.repository.published()
        # Composites may depend on other dynamic tools: retry until no progress.
        while pending:
            remaining = []
            for record in pending:
                try:
                    definition = self.normalise(record["definition"])
                    spec = self.spec_for(definition, record["version"])
                    self.engine.registry.register(spec, self.providers[definition["kind"]].build(definition, self), replace=True)
                    loaded.append(record["name"])
                except JarvisError as exc:
                    remaining.append((record, exc))
            if len(remaining) == len(pending):
                for record, exc in remaining:
                    self.obs.emit("forge.load_failed", {"name": record["name"], "version": record["version"], "error": str(exc)})
                break
            pending = [record for record, _ in remaining]
        return loaded

    # -- inspection -------------------------------------------------------
    def describe(self, name: str) -> dict:
        versions = self.repository.versions(name)
        if not versions:
            raise NotFound(f"no definition for tool '{name}'")
        return {
            "name": name,
            "active_version": next((v["version"] for v in versions if v["status"] == "published"), None),
            "versions": [{k: v[k] for k in ("version", "status", "created_by", "created_at", "approved_by", "note", "test_report")}
                         for v in versions],
            "definition": versions[-1]["definition"],
        }

    def catalog(self) -> list:
        return [
            {"name": r["name"], "version": r["version"], "status": r["status"], "kind": r["definition"]["kind"],
             "description": r["definition"]["description"], "created_by": r["created_by"],
             "tests": (r["test_report"] or {}).get("summary")}
            for r in self.repository.list_latest()
        ]

    @staticmethod
    def templates() -> list:
        return [{"name": name, "summary": t["summary"], "params": t["params"]} for name, t in TEMPLATES.items()]

    # -- agent-facing tools ----------------------------------------------
    def agent_tools(self) -> list:
        """Tools that let an authorised agent forge tools (capability ``tools.forge``)."""
        factory = self

        @tool("forge_draft_tool",
              "Create a draft of a new tool, from a full definition or from a plain-language instruction. "
              "The draft cannot be called until it is tested and published.",
              {"type": "object", "properties": {
                  "instruction": {"type": "string", "description": "What the tool should do."},
                  "definition": {"type": "object", "description": "A complete tool definition (optional)."}}},
              side_effects="write", capabilities={"tools.forge"}, requires_approval=False, idempotent=False)
        async def forge_draft_tool(ctx: ToolContext, instruction: str = "", definition: Optional[dict] = None) -> dict:
            if definition:
                record = factory.draft(definition, created_by=ctx.principal)
            elif instruction:
                record = await factory.draft_from_instruction(instruction, created_by=ctx.principal)
            else:
                raise ToolExecutionError("give either a definition or an instruction")
            return {"name": record["name"], "version": record["version"], "status": record["status"],
                    "kind": record["definition"]["kind"]}

        @tool("forge_test_tool", "Run the test cases of a drafted tool in simulation and return the report.",
              {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
              side_effects="write", capabilities={"tools.forge"}, requires_approval=False)
        async def forge_test_tool(ctx: ToolContext, name: str) -> dict:
            return await factory.test(name, principal=ctx.principal)

        @tool("forge_publish_tool",
              "Ask for a tested draft tool to be published. A human reviews the definition before it becomes callable.",
              {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]},
              side_effects="write", capabilities={"tools.forge"}, requires_approval=False, idempotent=False,
              timeout_s=300.0)
        async def forge_publish_tool(ctx: ToolContext, name: str) -> dict:
            record = await factory.publish(name, requested_by=ctx.principal)
            return {"name": record["name"], "version": record["version"], "status": record["status"]}

        return [forge_draft_tool, forge_test_tool, forge_publish_tool]
