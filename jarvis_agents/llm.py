"""Model access behind one interface.

The loop talks to an :class:`LLMClient`; it never imports ``ollama``. That
keeps the reasoning code testable with a scripted client and lets another
backend be added without touching orchestration.

Two tool-calling protocols are supported:

* ``native`` — Ollama's structured ``tools`` / ``tool_calls`` API;
* ``bracket`` — the ``[function(arg=value)]`` text convention of the original
  ``jarvis-tool`` Modelfile, parsed with :func:`parse_bracket_calls`.
"""

import ast
import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Optional, Protocol

from jarvis_core.errors import JarvisError
from jarvis_core.ids import new_id

logger = logging.getLogger(__name__)


class LLMError(JarvisError):
    code = "llm_failed"


@dataclass
class LLMChunk:
    text: str = ""
    tool_calls: list = field(default_factory=list)  # [{"id", "name", "args"}]
    done: bool = False
    usage: Optional[dict] = None  # {"prompt_tokens", "completion_tokens"}


class LLMClient(Protocol):
    async def tool_protocol(self, model: str) -> str:
        """``native``, ``bracket`` or ``none`` for ``model``."""

    def chat(self, messages: list, *, model: str, tools: Optional[list] = None,
             protocol: str = "none", options: Optional[dict] = None) -> AsyncIterator[LLMChunk]:
        """Stream a completion."""


def estimate_tokens(text: str) -> int:
    """Rough token count (≈4 characters per token) for budgeting when the backend reports none."""
    return max(1, (len(text) + 3) // 4)


def messages_tokens(messages: list) -> int:
    total = 0
    for message in messages:
        total += 4 + estimate_tokens(str(message.get("content") or ""))
        if message.get("tool_calls"):
            total += estimate_tokens(json.dumps(message["tool_calls"], default=str))
    return total


# -- bracket protocol ------------------------------------------------------

def parse_bracket_calls(text: str) -> list:
    """Parse ``[tool(a=1, b="x")]`` (one or several calls) into call dicts.

    Arguments are read with :func:`ast.literal_eval`, so only literals are
    accepted — nothing in the model's output is ever evaluated as code.
    Returns ``[]`` when the text is not a tool call.
    """
    stripped = text.strip()
    start = stripped.find("[")
    end = stripped.rfind("]")
    if start == -1 or end <= start:
        return []
    try:
        tree = ast.parse(stripped[start : end + 1], mode="eval")
    except SyntaxError:
        return []
    if not isinstance(tree.body, ast.List) or not tree.body.elts:
        return []
    calls = []
    for node in tree.body.elts:
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)) or node.args:
            return []
        try:
            args = {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
        except (ValueError, SyntaxError):
            return []
        calls.append({"id": new_id("call"), "name": node.func.id, "args": args})
    return calls


def bracket_tool_prompt(tools: list) -> str:
    """System text describing ``tools`` in the format the legacy Modelfile expects."""
    functions = [
        {"name": t["function"]["name"], "description": t["function"]["description"],
         "parameters": t["function"]["parameters"]}
        for t in tools
    ]
    return (
        "You can invoke tools. If a tool is needed, respond ONLY with\n"
        "[function_name(param1=value1, param2=value2)]\n"
        "and nothing else; several calls may be listed inside one pair of brackets, separated by commas. "
        "If no tool applies, answer normally.\n"
        "Functions available right now (this list replaces any earlier one):\n"
        + json.dumps(functions, indent=1)
    )


def to_bracket_messages(messages: list) -> list:
    """Rewrite native tool-call history into plain text turns for bracket-protocol models."""
    out = []
    for message in messages:
        if message.get("role") == "tool":
            out.append({"role": "user", "content": f"Result of {message.get('tool_name') or 'tool'}: {message.get('content')}"})
        elif message.get("tool_calls"):
            rendered = ", ".join(
                f"{c['function']['name']}(" + ", ".join(f"{k}={v!r}" for k, v in c["function"]["arguments"].items()) + ")"
                for c in message["tool_calls"]
            )
            out.append({"role": "assistant", "content": f"[{rendered}]"})
        else:
            out.append({"role": message["role"], "content": message.get("content") or ""})
    return out


# -- Ollama ----------------------------------------------------------------

def get_ollama_base_url() -> str:
    """Base URL from ``OLLAMA_HOST`` (scheme optional), defaulting to localhost:11434."""
    host = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").strip()
    if "://" not in host:
        host = "http://" + host
    return host.rstrip("/")


def ollama_is_healthy(base_url: str) -> bool:
    try:
        with urllib.request.urlopen(f"{base_url}/api/tags", timeout=0.8) as response:  # noqa: S310
            return response.status == 200
    except (OSError, urllib.error.URLError, ValueError):
        return False


def ensure_ollama_running(start_if_missing: bool = True, wait_seconds: float = 10.0) -> str:
    """Make sure Ollama is reachable (optionally starting ``ollama serve``); return its base URL."""
    base_url = get_ollama_base_url()
    if ollama_is_healthy(base_url):
        return base_url
    if not start_if_missing:
        raise RuntimeError(f"Ollama not reachable at {base_url}")
    try:
        subprocess.Popen(
            ["ollama", "serve"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            "Ollama is not installed or not in PATH. Install Ollama and ensure 'ollama' is available in PATH."
        ) from exc
    deadline = time.time() + wait_seconds
    while time.time() < deadline:
        if ollama_is_healthy(base_url):
            return base_url
        time.sleep(0.25)
    raise RuntimeError(f"Started Ollama but it did not become ready at {base_url} within {wait_seconds}s")


class OllamaLLMClient:
    def __init__(self, *, autostart: bool = True, timeout_s: float = 120.0, tool_protocol: str = "auto"):
        self._autostart = autostart
        self._timeout_s = timeout_s
        self._configured_protocol = tool_protocol
        self._client = None
        self._protocols: dict = {}

    def _ensure_client(self):
        if self._client is None:
            import ollama  # lazy: keeps the package importable without the SDK

            base_url = ensure_ollama_running(start_if_missing=self._autostart)
            self._client = ollama.AsyncClient(host=base_url, timeout=self._timeout_s)
        return self._client

    async def tool_protocol(self, model: str) -> str:
        if self._configured_protocol != "auto":
            return self._configured_protocol
        if model not in self._protocols:
            protocol = "none"
            try:
                info = await self._ensure_client().show(model)
                capabilities = info.get("capabilities") or []
                system = info.get("system") or ""
                if "tools" in capabilities:
                    protocol = "native"
                elif "[function_name(" in system:
                    protocol = "bracket"  # the legacy jarvis-tool Modelfile
            except Exception as exc:  # unknown model / old server: stay conversational
                logger.info("LLM could not inspect model %s (%s); tools disabled.", model, exc)
            self._protocols[model] = protocol
        return self._protocols[model]

    async def chat(self, messages: list, *, model: str, tools: Optional[list] = None,
                   protocol: str = "none", options: Optional[dict] = None) -> AsyncIterator[LLMChunk]:
        client = self._ensure_client()
        kwargs: dict = {"model": model, "stream": True}
        if options:
            kwargs["options"] = options
        bracket = protocol == "bracket" and bool(tools)
        if bracket:
            messages = [{"role": "system", "content": bracket_tool_prompt(tools)}] + to_bracket_messages(messages)
        elif protocol == "native" and tools:
            kwargs["tools"] = tools
        elif protocol != "native":
            messages = to_bracket_messages(messages)
        try:
            stream = await client.chat(messages=messages, **kwargs)
            # A bracket-protocol reply that starts with "[" is withheld until it
            # is complete so a tool call is never streamed to the voice.
            held, holding, decided = "", False, not bracket
            async for part in stream:
                message = part.get("message") or {}
                text = message.get("content") or ""
                calls = [
                    {"id": new_id("call"), "name": c["function"]["name"], "args": dict(c["function"].get("arguments") or {})}
                    for c in (message.get("tool_calls") or [])
                ]
                usage = None
                if part.get("done"):
                    usage = {"prompt_tokens": part.get("prompt_eval_count"), "completion_tokens": part.get("eval_count")}
                if not decided:
                    held += text
                    if held.strip():
                        decided, holding = True, held.lstrip().startswith("[")
                        text = "" if holding else held
                    else:
                        text = ""
                elif holding:
                    held += text
                    text = ""
                if part.get("done") and holding:
                    calls = parse_bracket_calls(held)
                    text = "" if calls else held
                if text or calls or part.get("done"):
                    yield LLMChunk(text=text, tool_calls=calls, done=bool(part.get("done")), usage=usage)
        except JarvisError:
            raise
        except Exception as exc:
            raise LLMError(f"{type(exc).__name__}: {exc}") from exc

    async def complete(self, prompt: str, *, model: str, system: Optional[str] = None) -> str:
        """One-shot, non-streaming completion (summaries, verification, tool drafting)."""
        messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return "".join([chunk.text async for chunk in self.chat(messages, model=model)])


def extract_json(text: str) -> Any:
    """Pull the first JSON object or array out of model output (tolerates prose and code fences)."""
    decoder = json.JSONDecoder()
    for index, char in enumerate(text):
        if char in "{[":
            try:
                value, _ = decoder.raw_decode(text[index:])
                return value
            except json.JSONDecodeError:
                continue
    raise ValueError("no JSON found in model output")
