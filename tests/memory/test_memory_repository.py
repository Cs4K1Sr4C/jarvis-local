import time

import pytest

from tests.memory.helpers import converse, run
from jarvis_core.db import Database
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError
from jarvis_memory import MemoryAccessPolicy, MemoryEntry, MemoryRepository


def test_persists_across_reopen(tmp_path, make_manager):
    path = str(tmp_path / "jarvis.db")
    db = Database(path)
    manager = make_manager(db)
    run(manager.remember("The reactor access code is stored in the vault.", kind="fact", topic="security"))
    run(converse(manager, "t1", [("Never deploy on Fridays.", "Understood, sir.")]))
    manager.close()
    db.close()

    reopened = make_manager(Database(path))
    hits = run(reopened.search("reactor access code"))
    assert hits and "vault" in hits[0].entry.content
    assert hits[0].entry.topic == "security"
    bundle = run(reopened.build_context("t1", "can we deploy?"))
    assert [m["content"] for m in bundle.recent] == ["Never deploy on Fridays.", "Understood, sir."]
    assert any(e.kind == "constraint" for e in bundle.pinned)


def test_update_keeps_previous_versions(make_manager):
    manager = make_manager()
    entry = run(manager.remember("The meeting is at 10am.", kind="fact"))
    manager.repository.update(entry.id, content="The meeting is at 11am.", importance=0.9)
    manager.repository.update(entry.id, content="The meeting is at noon.")

    current = manager.get_entry(entry.id)
    assert current["content"] == "The meeting is at noon." and current["version"] == 3
    history = manager.history(entry.id)
    assert [h["content"] for h in history] == [
        "The meeting is at 10am.", "The meeting is at 11am.", "The meeting is at noon.",
    ]
    assert [h["current"] for h in history] == [False, False, True]
    # The index follows the edit: the old wording no longer matches, the new one does.
    assert run(manager.search("meeting noon"))[0].entry.id == entry.id
    assert not run(manager.search("10am", min_score=0.3))


def test_rejects_invalid_entries(make_manager):
    manager = make_manager()
    with pytest.raises(SchemaValidationError):
        run(manager.remember("x", kind="gossip"))
    with pytest.raises(SchemaValidationError):
        run(manager.remember("   "))
    with pytest.raises(NotFound):
        manager.get_entry("mem_missing")
    with pytest.raises(SchemaValidationError):
        manager.forget()


def test_scope_isolation_between_agents(make_manager):
    policy = MemoryAccessPolicy()
    policy.grant("researcher", read=["shared:project"], write=["shared:project"])
    manager = make_manager(policy=policy)

    run(manager.remember("Coder private note: the API key rotation is broken.", scope="agent:coder", principal="coder"))
    run(manager.remember("Shared finding: the cache layer doubles throughput.", scope="shared:project", principal="researcher"))
    run(manager.remember("Global fact: the lab is in Malibu.", scope="global"))

    # An agent finds its own private memory and what it was granted — nothing else.
    assert run(manager.search("API key rotation", principal="coder"))
    assert not run(manager.search("API key rotation", principal="researcher"))
    assert run(manager.search("cache layer throughput", principal="researcher"))
    assert not run(manager.search("cache layer throughput", principal="coder"))
    assert not run(manager.search("lab Malibu", principal="researcher"))  # no grant on global

    with pytest.raises(PermissionDenied):
        run(manager.search("anything", principal="researcher", scopes=["agent:coder"]))
    with pytest.raises(PermissionDenied):
        run(manager.remember("sneaky", scope="agent:coder", principal="researcher"))
    with pytest.raises(PermissionDenied):
        run(manager.remember("sneaky", scope="global", principal="researcher"))
    with pytest.raises(PermissionDenied):
        run(manager.add_turn("t1", "user", "hello there", principal="researcher"))
    with pytest.raises(PermissionDenied):
        run(manager.build_context("t1", "hello", principal="researcher"))
    with pytest.raises(PermissionDenied):
        manager.forget(scope="agent:coder", principal="researcher")

    # Read grants do not imply write, and can be widened explicitly.
    policy.grant("researcher", read=["agent:coder"])
    assert run(manager.search("API key rotation", principal="researcher", scopes=["agent:coder"]))
    with pytest.raises(PermissionDenied):
        run(manager.remember("still no", scope="agent:coder", principal="researcher"))


def test_delegated_thread_access_is_per_thread(make_manager):
    policy = MemoryAccessPolicy()
    policy.grant("worker", read=["thread:task-7"], write=["thread:task-7"])
    manager = make_manager(policy=policy)
    run(converse(manager, "task-7", [("Analyse the telemetry logs.", "On it.")], principal="worker"))
    run(converse(manager, "main", [("My bank PIN hint is the year of the first suit.", "Noted.")]))
    assert run(manager.build_context("task-7", "telemetry", principal="worker")).recent
    with pytest.raises(PermissionDenied):
        run(manager.build_context("main", "PIN", principal="worker"))
    assert not run(manager.search("bank PIN hint", principal="worker", thread_id="task-7"))


def test_expiry_and_forget(make_manager):
    manager = make_manager()
    temporary = run(manager.remember("The guest wifi password is tangerine.", expires_in_s=0.05))
    keep = run(manager.remember("The workshop is on the lower level."))
    assert run(manager.search("guest wifi password"))
    time.sleep(0.08)
    assert not run(manager.search("guest wifi password"))  # expired entries are never returned…
    assert manager.enforce_retention() == 1  # …and are physically removed by the purge
    assert manager.repository.get(temporary.id) is None

    assert manager.forget(entry_id=keep.id) == 1
    assert not run(manager.search("workshop lower level"))
    assert manager.forget(entry_id=keep.id) == 0

    run(converse(manager, "private", [("My sister Anna lives in Berlin.", "Lovely.")]))
    assert manager.forget(thread_id="private") >= 2
    assert manager.repository.query(scopes=["thread:private"], active_only=False) == []
    assert manager.vectors.stats()["stored"] == 0
    assert not run(manager.search("sister Anna Berlin", thread_id="private"))


def test_age_retention_is_absolute(make_manager):
    manager = make_manager(retention_days=30)
    old = run(manager.remember("An old constraint: never use the east lab.", kind="constraint", importance=1.0))
    fresh = run(manager.remember("A fresh note about the west lab."))
    manager.repository.db.execute(
        "UPDATE memory_entries SET updated_at = ? WHERE id = ?", (time.time() - 40 * 86400, old.id)
    )
    assert manager.enforce_retention() == 1
    assert manager.repository.get(old.id) is None and manager.repository.get(fresh.id) is not None


def test_capacity_eviction_spares_standing_commitments():
    repo = MemoryRepository(Database())
    base = time.time() - 1000

    def entry(i, kind, importance=0.5, archived=False):
        return MemoryEntry(id="", kind=kind, scope="thread:t", thread_id="t", content=f"{kind} number {i}",
                           importance=importance, created_at=base + i, archived=archived)

    # The commitments are the *oldest* rows, so plain age-based eviction would drop them first.
    repo.add_many([entry(0, "constraint", 0.9), entry(1, "decision", 0.8), entry(2, "task", 0.7)])
    repo.add_many([entry(10 + i, "message", archived=i < 5) for i in range(10)])
    repo.add_many([entry(30, "fact"), entry(31, "note")])

    assert repo.enforce_retention(retention_days=None, max_entries=8) == 7
    kinds = [e.kind for e in repo.query(active_only=False)]
    assert kinds.count("message") == 3 and not any(e.archived for e in repo.query(active_only=False))
    assert repo.enforce_retention(retention_days=None, max_entries=3) == 5
    assert sorted(e.kind for e in repo.query(active_only=False)) == ["constraint", "decision", "task"]
    assert repo.enforce_retention(retention_days=None, max_entries=3) == 0
