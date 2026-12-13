import asyncio
import dataclasses

import pytest

from jarvis_core.config import MemoryConfig
from jarvis_core.db import Database
from jarvis_core.tracing import Observability
from jarvis_memory import MemoryManager


@pytest.fixture
def make_manager():
    """Factory for managers over an in-memory (or given) database."""

    def factory(db=None, **overrides):
        options = {k: overrides.pop(k) for k in ("embedder", "summarizer", "policy", "use_fts") if k in overrides}
        config = dataclasses.replace(MemoryConfig(), **overrides)
        return MemoryManager(config, db or Database(), Observability(), **options)

    return factory
