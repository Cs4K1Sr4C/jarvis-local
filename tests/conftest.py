import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from jarvis_core.tracing import Observability  # noqa: E402
from tests.support import ScriptedLLM, build_engine  # noqa: E402,F401


def run(coro):
    """Run a coroutine in a fresh event loop (the suite does not depend on pytest-asyncio)."""
    return asyncio.run(coro)


@pytest.fixture
def obs():
    return Observability()
