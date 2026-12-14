"""Persistent, hierarchical, scope-isolated conversation memory for JARVIS."""

from jarvis_memory.compaction import MemoryCompactionEngine
from jarvis_memory.distiller import MemoryDistiller
from jarvis_memory.embeddings import Embedder, HashingEmbedder, OllamaEmbedder
from jarvis_memory.keyword_index import KeywordIndex
from jarvis_memory.manager import MemoryManager
from jarvis_memory.models import (
    CompactionReport, ContextBundle, MemoryEntry, MemoryHit, agent_scope, thread_scope,
)
from jarvis_memory.policy import MemoryAccessPolicy
from jarvis_memory.repository import MemoryRepository
from jarvis_memory.retrieval import MemoryRetrievalManager, RetrievalQuery
from jarvis_memory.summarizer import ExtractiveSummarizer, LLMSummarizer, Summarizer
from jarvis_memory.vector_index import VectorIndexManager

__all__ = [
    "CompactionReport", "ContextBundle", "Embedder", "ExtractiveSummarizer", "HashingEmbedder",
    "KeywordIndex", "LLMSummarizer", "MemoryAccessPolicy", "MemoryCompactionEngine", "MemoryDistiller",
    "MemoryEntry", "MemoryHit", "MemoryManager", "MemoryRepository", "MemoryRetrievalManager",
    "OllamaEmbedder", "RetrievalQuery", "Summarizer", "VectorIndexManager", "agent_scope", "thread_scope",
]
