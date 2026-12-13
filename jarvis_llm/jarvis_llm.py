"""Conversation entry point for the voice loop.

This module used to contain the whole LLM integration: a blocking Ollama
call, a three-turn history list and an inline tool parser. That logic now
lives in the agentic runtime (:mod:`jarvis_agents`, :mod:`jarvis_tools`); what
remains here is the stable public surface the rest of the application — and
anyone scripting against it — already uses:

* :func:`chat_with_jarvis` — async generator of speakable sentences;
* :func:`handle_sentence_endings` — the streaming sentence splitter;
* the Ollama helpers and the legacy names (``MODEL_NAME``, ``tool_registry``…).
"""

import asyncio
import logging
from typing import AsyncIterator, Optional

from jarvis_agents.llm import (  # noqa: F401  (re-exported for backward compatibility)
    ensure_ollama_running,
    get_ollama_base_url,
    ollama_is_healthy,
    parse_bracket_calls,
)
from jarvis_agents.runtime import DEFAULT_THREAD, get_runtime
from jarvis_llm.tools.tools import get_user_info, get_weather_report, play_song

logger = logging.getLogger(__name__)

# Defaults kept for scripts that read them. The live values come from the
# runtime configuration (``llm.model``, ``memory.recent_turns``).
MODEL_NAME = "jarvis:1b-new"  # jarvis:1b, jarvis:3b, jarvis-tool
MAX_INTERACTIONS = 3

# Legacy registry consumed by :func:`detect_and_handle_tool_call`. The agentic
# loop does not use it — it goes through ``jarvis_tools.ToolRegistry``.
tool_registry = {
    "get_user_info": get_user_info,
    "get_weather_report": get_weather_report,
    "play_song": play_song,
}

TERMINATORS = {".", "!", "?"}
CLOSERS = {'"', "'", ")", "]", "}"}

ABBREV_SUFFIXES = (
    "mr.",
    "mrs.",
    "ms.",
    "dr.",
    "jr.",
    "sr.",
    "e.g.",
    "i.e.",
    "vs.",
    "etc.",
    "approx.",
)


def __getattr__(name):
    # ``conversation_history`` used to be a module-level list; expose the live
    # history of the default thread under the same name.
    if name == "conversation_history":
        history = getattr(get_runtime().context, "history", None)
        return history(DEFAULT_THREAD) if history else []
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def detect_and_handle_tool_call(response_text):
    """Legacy helper: run a ``[tool(arg=value)]`` call found in ``response_text``.

    Kept for callers of the old API. Returns the tool's return value, or
    ``None`` when the text holds no valid call or the tool fails.
    """
    calls = parse_bracket_calls(response_text)
    if not calls:
        return None
    call = calls[0]
    tool_func = tool_registry.get(call["name"])
    if not tool_func:
        logger.info("LLM Unknown tool.")
        return None
    try:
        logger.info(f"LLM Calling tool {call['name']} with params {call['args']}.")
        return tool_func(**call["args"])
    except Exception:
        logger.info(f"LLM Error while executing tool {call['name']}.")
        return None


def handle_sentence_endings(buf: str):
    """Split the first complete sentence off ``buf``.

    Returns ``(sentence, remaining)``, or ``(None, buf)`` while no sentence is
    complete. Decimals, ellipses and common abbreviations do not end a sentence.
    """
    if not buf:
        return None, buf

    n = len(buf)
    i = 0

    while i < n:
        ch = buf[i]

        if ch in TERMINATORS:
            if (
                ch == "."
                and i > 0
                and i + 1 < n
                and buf[i - 1].isdigit()
                and buf[i + 1].isdigit()
            ):
                i += 1
                continue

            if ch == "." and i + 1 < n and buf[i + 1] == ".":
                # consume the whole run of dots
                k = i + 2
                while k < n and buf[k] == ".":
                    k += 1
                i = k
                continue

            j = i + 1
            while j < n and buf[j] in CLOSERS:
                j += 1

            sentence = buf[:j].strip()

            lower = sentence.lower()
            if lower.endswith(ABBREV_SUFFIXES):
                # Not a sentence end: keep scanning. (Returning here used to
                # stall the stream for good — the abbreviation is found again
                # on every later call, so nothing after it was ever spoken.)
                i = j
                continue

            remaining = buf[j:].lstrip()
            return sentence, remaining

        i += 1

    return None, buf


async def chat_with_jarvis(input_text: str, *, thread_id: str = DEFAULT_THREAD,
                           on_event=None) -> AsyncIterator[str]:
    """Answer ``input_text``, yielding the reply sentence by sentence as it streams.

    ``on_event`` (optional) receives every loop event — tool calls, tool
    results, status changes — for interfaces that want to show activity.
    """
    runtime = get_runtime()
    buffer = ""
    first_chunk = False
    first_sentence = False
    logger.info("LLM Started inference.")
    try:
        async for event in runtime.respond(input_text, thread_id=thread_id):
            if on_event is not None:
                on_event(event)
            if event.type == "tool_calls":
                names = ", ".join(c["name"] for c in event.data["calls"])
                logger.info(f"LLM Calling tool(s): {names}.")
            elif event.type == "text":
                if not first_chunk:
                    logger.info("LLM First chunk received.")
                    first_chunk = True
                buffer += event.data["delta"]
                while True:
                    sentence, buffer = handle_sentence_endings(buffer)
                    if not sentence:
                        break
                    if not first_sentence:
                        logger.info("LLM First sentence sent.")
                        first_sentence = True
                    yield sentence
            elif event.type == "final":
                # Text that never reached a terminator used to be dropped silently.
                tail = buffer.strip()
                buffer = ""
                if tail:
                    yield tail
                logger.info("LLM Finished streaming.")
                if event.data["stop_reason"] == "llm_error":
                    print("LLM Error: the language model could not be reached.")
    except Exception as e:  # keep the voice loop alive, as before
        logger.exception("LLM turn failed")
        print(f"LLM Error: {e}")


def update_conversation_history(user_input, assistant_response, *, thread_id: str = DEFAULT_THREAD):
    """Legacy helper: append an exchange to the runtime's conversation context."""
    runtime = get_runtime()
    coro = runtime.context.record(thread_id, user_input, assistant_response, principal="jarvis")
    try:
        asyncio.get_running_loop().create_task(coro)
    except RuntimeError:
        asyncio.run(coro)


async def main():
    while True:
        user_input = input("\nYou: ")
        if user_input.lower() in ["exit", "quit"]:
            print("JARVIS: Shutting down. Goodbye!")
            break

        async for sentence in chat_with_jarvis(user_input):
            print(
                f"JARVIS: {sentence}",
            )


if __name__ == "__main__":
    asyncio.run(main())
