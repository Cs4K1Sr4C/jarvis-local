import time

import numpy as np

from tests.memory.helpers import converse, run
from jarvis_core.db import Database
from jarvis_memory import HashingEmbedder

CORPUS = [
    ("The Mark 42 suit uses a palladium arc reactor core.", "fact", "suits"),
    ("Pepper's birthday dinner is booked at the Italian restaurant.", "note", "personal"),
    ("The quarterly board meeting was moved to the Malibu office.", "note", "work"),
    ("Dum-E keeps spilling motor oil in the workshop.", "note", "workshop"),
    ("The satellite uplink password rotates every thirty days.", "fact", "security"),
    ("Repulsor calibration requires the gauntlet to be at room temperature.", "fact", "suits"),
    ("Happy drives the car to the airport on Thursday mornings.", "note", "personal"),
    ("The wine cellar inventory lists 240 bottles of Bordeaux.", "fact", "personal"),
]


def seed(manager):
    for content, kind, topic in CORPUS:
        run(manager.remember(content, kind=kind, topic=topic))


def test_hashing_embedder_is_deterministic_and_normalised():
    a = HashingEmbedder(128).embed(["Repulsor calibration", "repulsors calibrated", "wine cellar"])
    b = HashingEmbedder(128).embed(["Repulsor calibration"])
    assert np.allclose(a[0], b[0])  # CRC-based: stable across instances and processes
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert a[0] @ a[1] > 0.5 > a[0] @ a[2]  # inflection-tolerant, topic-sensitive
    assert not np.any(HashingEmbedder(64).embed([""]))


def test_keyword_exact_term_match(make_manager):
    manager = make_manager()
    seed(manager)
    hits = run(manager.search("palladium"))
    assert hits[0].entry.content.startswith("The Mark 42")
    assert hits[0].breakdown["keyword"] > 0
    assert hits[0].provenance["entry_id"] == hits[0].entry.id and hits[0].provenance["scope"] == "global"


def test_paraphrased_query_matches(make_manager):
    manager = make_manager()
    seed(manager)
    hits = run(manager.search("when do the satellite passwords get rotated?"))
    assert "uplink password rotates" in hits[0].entry.content
    hits = run(manager.search("who is driving to the airport"))
    assert hits[0].entry.content.startswith("Happy drives")


def test_unrelated_query_returns_nothing(make_manager):
    manager = make_manager()
    seed(manager)
    assert run(manager.search("quantum chromodynamics lecture")) == []
    assert run(manager.search("   ")) == []


def test_metadata_filters(make_manager):
    manager = make_manager()
    seed(manager)
    assert all(h.entry.topic == "suits" for h in run(manager.search("reactor suit gauntlet", topic="suits")))
    assert run(manager.search("reactor suit", topic="personal")) == []
    assert all(h.entry.kind == "note" for h in run(manager.search("workshop oil reactor", kinds=["note"])))
    future = time.time() + 60
    assert run(manager.search("palladium", since=future)) == []
    assert run(manager.search("palladium", until=future))


def test_recency_breaks_ties(make_manager):
    manager = make_manager()
    old = run(manager.remember("The garage door code is 4411."))
    new = run(manager.remember("The garage door code is 9920."))
    manager.repository.db.execute(
        "UPDATE memory_entries SET updated_at = ?, created_at = ? WHERE id = ?",
        (time.time() - 60 * 86400, time.time() - 60 * 86400, old.id),
    )
    hits = run(manager.search("garage door code", top_k=2))
    assert [h.entry.id for h in hits] == [new.id, old.id]
    assert hits[0].breakdown["recency"] > hits[1].breakdown["recency"]
    assert abs(hits[0].breakdown["relevance"] - hits[1].breakdown["relevance"]) < 0.1


def test_importance_boosts_equal_relevance(make_manager):
    manager = make_manager()
    low = run(manager.remember("Backup generator test happens in bay one.", importance=0.1))
    high = run(manager.remember("Backup generator test happens in bay two.", importance=1.0))
    assert run(manager.search("backup generator test", top_k=1))[0].entry.id == high.id
    assert low.id != high.id


def test_near_duplicates_are_suppressed(make_manager):
    manager = make_manager()
    for _ in range(3):
        run(manager.remember("The server room must stay below 20 degrees."))
    run(manager.remember("The server room door needs a new badge reader."))
    hits = run(manager.search("server room", top_k=4))
    contents = [h.entry.content for h in hits]
    assert contents.count("The server room must stay below 20 degrees.") == 1
    assert len(hits) == 2


def test_token_budget_packing(make_manager):
    manager = make_manager()
    long = run(manager.remember("Reactor maintenance log: " + "the reactor coolant loop was flushed and refilled. " * 12))
    short = run(manager.remember("Reactor maintenance is due in March."))
    unlimited = run(manager.search("reactor maintenance", top_k=2))
    assert {h.entry.id for h in unlimited} == {long.id, short.id}
    packed = run(manager.search("reactor maintenance", top_k=2, token_budget=30))
    assert [h.entry.id for h in packed] == [short.id]  # the long one is skipped, the short one still fits
    assert sum(h.entry.tokens for h in packed) <= 30


def test_bm25_fallback_gives_same_answers(make_manager):
    fts, fallback = make_manager(use_fts=True), make_manager(use_fts=False)
    assert (fts.keywords.backend, fallback.keywords.backend) == ("fts5", "bm25")
    for manager in (fts, fallback):
        seed(manager)
    for query in ("palladium", "airport on Thursday", "Bordeaux bottles in the cellar"):
        a = [h.entry.content for h in run(fts.search(query, top_k=1))]
        b = [h.entry.content for h in run(fallback.search(query, top_k=1))]
        assert a == b and a
    entry = run(fallback.remember("The observatory telescope needs realignment."))
    assert run(fallback.search("telescope realignment"))[0].breakdown["keyword"] > 0
    fallback.forget(entry_id=entry.id)
    assert run(fallback.search("telescope realignment")) == []


def test_bm25_index_is_rebuilt_from_database(tmp_path, make_manager):
    path = str(tmp_path / "m.db")
    db = Database(path)
    seed(make_manager(db, use_fts=False))
    db.close()
    reopened = make_manager(Database(path), use_fts=False)
    hit = run(reopened.search("palladium"))[0]
    assert hit.breakdown["keyword"] > 0


def test_vector_cache_tracks_writes_and_invalidation(make_manager):
    manager = make_manager()
    seed(manager)
    assert manager.vectors.stats()["cached_scopes"] == {}  # nothing loaded until the first search
    run(manager.search("palladium"))
    assert manager.vectors.stats()["cached_scopes"] == {"global": len(CORPUS), "agent:jarvis": 0}

    added = run(manager.remember("The hangar roof leaks when it rains."))  # incremental add
    assert manager.vectors.stats()["cached_scopes"]["global"] == len(CORPUS) + 1
    assert run(manager.search("hangar roof leak"))[0].entry.id == added.id

    manager.forget(entry_id=added.id)  # incremental remove
    assert manager.vectors.stats()["cached_scopes"]["global"] == len(CORPUS)
    assert run(manager.search("hangar roof leak")) == []

    manager.vectors.invalidate("global")
    assert "global" not in manager.vectors.stats()["cached_scopes"]
    assert run(manager.search("palladium"))  # reloads from SQLite
    assert manager.vectors.stats()["stored"] == len(CORPUS)


class _CountingEmbedder(HashingEmbedder):
    """A second vector space: same maths, different name, counts what it embeds."""

    def __init__(self):
        super().__init__(96)
        self.name = "counting-96"
        self.embedded = 0

    def embed(self, texts):
        self.embedded += len(texts)
        return super().embed(texts)


def test_switching_embedder_reembeds_lazily(tmp_path, make_manager):
    path = str(tmp_path / "m.db")
    db = Database(path)
    seed(make_manager(db))
    db.close()

    embedder = _CountingEmbedder()
    manager = make_manager(Database(path), embedder=embedder)
    assert embedder.embedded == 0  # opening the store embeds nothing
    assert run(manager.search("palladium"))[0].entry.content.startswith("The Mark 42")
    assert embedder.embedded == len(CORPUS) + 1  # the scope's entries once, plus the query
    run(manager.search("airport"))
    assert embedder.embedded == len(CORPUS) + 2  # cached afterwards
    rows = manager.repository.db.query("SELECT embedder, COUNT(*) AS n FROM memory_vectors GROUP BY embedder")
    assert {r["embedder"]: r["n"] for r in rows} == {"hashing-384": len(CORPUS), "counting-96": len(CORPUS)}


def test_retrieval_emits_trace_and_event(make_manager):
    manager = make_manager()
    seed(manager)
    events = []
    manager._obs.bus.subscribe(events.append, ["memory"])
    run(manager.search("palladium"))
    event = events[-1]
    assert event.type == "memory.retrieve" and event.data["hits"] and event.trace_id
    assert manager._obs.metrics.snapshot()["counters"]["memory.ok"] >= 1


def test_build_context_excludes_what_is_already_in_the_window(make_manager):
    manager = make_manager(recent_turns=2)
    run(converse(manager, "t", [
        ("The launch code phrase is blue harvest.", "Stored, sir."),
        ("What is on the calendar?", "Nothing urgent."),
    ]))
    bundle = run(manager.build_context("t", "what is the launch code phrase?"))
    assert len(bundle.recent) == 4
    assert bundle.retrieved == []  # the answer is already in the verbatim window
    assert bundle.to_messages() == bundle.recent


class _RemoteEmbedder(HashingEmbedder):
    """Behaves like a network embedder: the manager must move it off the event loop."""

    is_remote = True

    def __init__(self):
        super().__init__(128)
        self.name = "remote-128"
        self.threads = set()

    def embed(self, texts):
        import threading

        self.threads.add(threading.current_thread() is threading.main_thread())
        return super().embed(texts)


def test_remote_embedder_runs_off_the_event_loop(make_manager):
    embedder = _RemoteEmbedder()
    manager = make_manager(embedder=embedder, recent_turns=1, compact_after_turns=1)

    async def scenario():
        await converse(manager, "t", [
            ("Never deploy on Fridays.", "Understood."),
            ("The hangar roof leaks when it rains.", "I will log it."),
        ])
        await manager.remember("The cellar holds 240 bottles.")
        await manager.compact("t")
        return await manager.build_context("t", "what is wrong with the hangar roof?")

    bundle = run(scenario())
    assert embedder.threads == {False}  # never on the loop thread
    assert any("Fridays" in e.content for e in bundle.pinned)
    assert bundle.summary
