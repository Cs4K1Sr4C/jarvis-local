"""Shared fixtures for the Pantheon tests: a real runtime with a routed, scripted model."""

import asyncio
import re

from jarvis_agents.runtime import JarvisRuntime
from jarvis_core.config import build_config
from jarvis_core.db import Database
from tests.support import RoutedLLM, goal_of

OPERATOR = "operator"
_WHO = re.compile(r"You are ([A-Z_]+), the Pantheon agent")


def who(messages) -> str:
    """Which Pantheon agent is the model being asked to be (lower-case id), or '' for the assistant."""
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    match = _WHO.search(system)
    return match.group(1).lower() if match else ""


def echo(messages, tools):
    agent = who(messages)
    return f"{agent or 'assistant'} handled: {goal_of(messages).splitlines()[0][:60]}"


def make(tmp_path, route=echo, *, delay=0.0, db=None, **config):
    config.setdefault("tools", {}).setdefault("approval_mode", "auto")
    pantheon = config.setdefault("pantheon", {})
    pantheon.setdefault("llm_planning", False)
    pantheon.setdefault("hitl_timeout_s", 2.0)
    pantheon.setdefault("heartbeat_s", 0)
    pantheon.setdefault("message_backoff_s", 0.005)
    runtime = JarvisRuntime(build_config(dict(config, home=str(tmp_path))), llm=RoutedLLM(route, delay=delay),
                            db=db or Database(":memory:"))
    return runtime, runtime.pantheon


async def decide_when_asked(pantheon, decision="approve", **kwargs):
    """Stand in for the operator: answer the next approval request."""
    for _ in range(400):
        pending = pantheon.governance.hitl.list(pending_only=True)
        if pending:
            return pantheon.governance.hitl.resolve(pending[0]["id"], decision, by=OPERATOR, **kwargs)
        await asyncio.sleep(0.005)
    raise AssertionError("no approval was requested")


def node(id, agent, goal=None, **extra):
    return dict({"id": id, "agent": agent, "goal": goal or f"do the {id} work"}, **extra)
