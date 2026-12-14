import asyncio
from datetime import datetime

from tests.memory.helpers import converse, run
from jarvis_memory import ExtractiveSummarizer, LLMSummarizer
from jarvis_memory.extraction import extract, resolve_dates
from jarvis_memory.text import estimate_tokens

KEY_TURNS = [
    ("Call me Tony from now on.", "Certainly, Tony."),
    ("We decided to use PostgreSQL for the inventory service.", "A sensible choice."),
    ("Never deploy on Fridays.", "Understood, no Friday deployments."),
    ("I need to call the dentist tomorrow.", "I will keep that in mind."),
    ("The budget for the workshop refit is 5000 dollars.", "Noted."),
]


def filler(i):
    return (
        f"Tell me something about arc reactor revision {i} and how its plasma containment behaves under load.",
        f"Revision {i} holds the plasma with a toroidal field and vents excess heat through the housing, sir.",
    )


def test_date_resolution_is_relative_to_the_message():
    tuesday = datetime(2026, 3, 10, 12).timestamp()
    resolved = dict(resolve_dates(
        "tomorrow, yesterday, next week, on Friday, in two weeks, in 3 days, March 5, 3rd of April 2027, "
        "2026-05-01, next month, day after tomorrow", tuesday))
    assert resolved == {
        "tomorrow": "2026-03-11", "yesterday": "2026-03-09", "next week": "2026-03-16",
        "on Friday": "2026-03-13", "in two weeks": "2026-03-24", "in 3 days": "2026-03-13",
        "March 5": "2027-03-05", "3rd of April 2027": "2027-04-03", "2026-05-01": "2026-05-01",
        "next month": "2026-04-01", "day after tomorrow": "2026-03-12",
    }
    assert resolve_dates("February 30", tuesday) == []


def test_extraction_classifies_and_skips_questions():
    ts = datetime(2026, 3, 10, 12).timestamp()
    items = extract(
        "Never deploy on Fridays. Should we never test? We decided to use PostgreSQL. "
        "I need to call the dentist tomorrow. My favourite color is red. Pepper is my assistant. "
        "The launch is on March 20.", "user", ts)
    by_kind = {}
    for item in items:
        by_kind.setdefault(item.kind, []).append(item)
    assert [i.content for i in by_kind["constraint"]] == ["Never deploy on Fridays."]
    assert [i.content for i in by_kind["decision"]] == ["We decided to use PostgreSQL."]
    task = by_kind["task"][0]
    assert task.metadata["dates"] == ["2026-03-11"] and task.metadata["status"] == "open"
    assert "tomorrow = 2026-03-11" in task.content
    facts = {i.content: i.metadata for i in by_kind["fact"]}
    assert facts["My favourite color is red."]["slot"] == "favourite:color"
    assert facts["The launch is on March 20. (resolved: March 20 = 2026-03-20)"]["category"] == "temporal"
    assert by_kind["relation"][0].metadata == {"subject": "user", "predicate": "assistant", "object": "Pepper"}
    assert {"Pepper", "PostgreSQL"} <= {i.content for i in by_kind["entity"]}
    # The assistant cannot create constraints or tasks for the user.
    assert [i.kind for i in extract("You must never deploy on Fridays. I need to call him.", "assistant", ts)] == []


def test_compaction_preserves_commitments_and_shrinks_context(make_manager):
    manager = make_manager()
    turns = KEY_TURNS + [filler(i) for i in range(30)]

    async def scenario():
        reports = []
        for user, assistant in turns:
            await manager.add_turn("t", "user", user)
            await manager.add_turn("t", "assistant", assistant)
            report = await manager.maybe_compact("t")
            if report:
                reports.append(report)
        return reports, await manager.build_context("t", "what did we agree about deployments?")

    reports, bundle = run(scenario())
    assert reports and all(r.tokens_after < r.tokens_before for r in reports)

    full_history = sum(estimate_tokens(text) for turn in turns for text in turn)
    assert bundle.token_estimate < full_history * 0.4
    assert len(bundle.recent) == 6 and bundle.recent[-1]["content"] == filler(29)[1]
    assert bundle.summary

    pinned = {e.kind: e for e in bundle.pinned}
    contents = [e.content for e in bundle.pinned]
    assert "Call me Tony from now on." in contents
    assert "We decided to use PostgreSQL for the inventory service." in contents
    assert "Never deploy on Fridays." in contents
    assert any("5000 dollars" in c for c in contents)
    assert pinned["task"].metadata["dates"] and "(resolved: tomorrow = " in pinned["task"].content

    block = bundle.to_messages()[0]
    assert block["role"] == "system" and block["content"].startswith("[MEMORY]")
    assert all(f"[{e.id}]" in block["content"] for e in bundle.pinned)
    assert bundle.to_messages()[1:] == bundle.recent


def test_compaction_is_idempotent(make_manager):
    manager = make_manager(recent_turns=1, compact_after_turns=2)
    run(converse(manager, "t", [filler(i) for i in range(4)]))
    first = run(manager.compact("t"))
    assert first and first.entries_archived == 6
    assert run(manager.compact("t")) is None
    assert run(manager.maybe_compact("t")) is None
    assert len(manager.repository.query(scopes=["thread:t"], kinds=["summary"])) == 1


def test_not_due_until_threshold(make_manager):
    manager = make_manager(recent_turns=2, compact_after_turns=3)
    run(converse(manager, "t", [filler(i) for i in range(4)]))  # 2 turns beyond the window
    assert run(manager.maybe_compact("t")) is None
    run(converse(manager, "t", [filler(4)]))  # now 3
    report = run(manager.maybe_compact("t"))
    assert report.entries_archived == 6 and report.max_level == 1


def test_hierarchical_rollup_and_reconstruction(make_manager):
    manager = make_manager(recent_turns=1, compact_after_turns=2, summary_fanout=2)

    async def scenario():
        for i in range(11):
            await converse(manager, "t", [filler(i)])
            await manager.maybe_compact("t")

    run(scenario())
    tree = manager.hierarchy("t")
    levels = [s["level"] for s in tree["summaries"]]
    assert max(levels) >= 2
    assert all(levels.count(level) < 2 for level in set(levels))  # fan-out of 2 is never reached at rest
    assert levels == sorted(levels, reverse=True)  # oldest material sits at the highest level
    top = max(tree["summaries"], key=lambda s: s["level"])
    assert all(child["kind"] == "summary" and child["archived"] for child in top["children"])

    def leaves(node):
        if node["kind"] != "summary":
            return [node]
        return [leaf for child in node["children"] for leaf in leaves(child)]

    # Every archived message is reachable from exactly one active summary, in order.
    reconstructed = [leaf["content"] for s in tree["summaries"] for leaf in leaves(s)]
    originals = [text for i in range(11) for text in filler(i)]
    assert reconstructed + [m["content"] for m in tree["recent"]] == originals

    # Selective reconstruction through retrieval: a summary hit can be expanded to its sources…
    hits = run(manager.search("plasma containment toroidal field", thread_id="t", kinds=["summary"], expand=True))
    assert hits and hits[0].children and all(c.archived for c in hits[0].children)
    # …and a detail the summaries dropped is still recallable from the archived turn itself.
    hits = run(manager.search("arc reactor revision 3", thread_id="t", kinds=["message"], top_k=2))
    assert any("revision 3 " in h.entry.content.lower() + " " and h.entry.archived for h in hits)


def test_summary_and_its_own_sources_are_not_both_returned(make_manager):
    manager = make_manager(recent_turns=0, compact_after_turns=1)
    run(converse(manager, "t", [("The vault combination is 7 14 21 after the upgrade.", "Recorded, sir.")]))
    run(manager.compact("t"))
    hits = run(manager.search("vault combination upgrade", thread_id="t", top_k=4))
    ids = {h.entry.id for h in hits}
    assert hits and not any(h.entry.parent_id in ids for h in hits)


def test_restating_merges_and_new_value_supersedes(make_manager):
    manager = make_manager()

    async def scenario():
        await manager.add_turn("t", "user", "Call me Sir.")
        await manager.add_turn("t", "user", "Never deploy on Fridays.")
        await manager.add_turn("t", "user", "Never deploy on Fridays.")
        await manager.add_turn("t", "user", "Call me Tony.")
        await manager.add_turn("t", "user", "I like espresso in the morning.")
        await manager.add_turn("t", "user", "I don't like espresso in the morning.")
        return await manager.build_context("t", "how should I address you?")

    bundle = run(scenario())
    constraints = manager.repository.query(scopes=["thread:t"], kinds=["constraint"])
    fridays = [c for c in constraints if "Fridays" in c.content]
    assert len(fridays) == 1 and len(fridays[0].source_ids) == 2 and fridays[0].importance > 0.85

    names = [c for c in constraints if c.metadata.get("slot") == "address_as"]
    assert [c.content for c in names] == ["Call me Tony."] and names[0].version == 2
    history = manager.history(names[0].id)
    assert [h["content"] for h in history] == ["Call me Sir.", "Call me Tony."]
    assert [h["current"] for h in history] == [False, True]
    assert "Call me Sir." not in [e.content for e in bundle.pinned]
    assert run(manager.search("call me Sir", thread_id="t", kinds=["constraint"]))[0].entry.content == "Call me Tony."

    likes = manager.repository.query(scopes=["thread:t"], kinds=["fact"])
    assert [f.content for f in likes] == ["I don't like espresso in the morning."]


def test_reported_completion_closes_the_task(make_manager):
    manager = make_manager()

    async def scenario():
        await manager.add_turn("t", "user", "I need to call the dentist tomorrow.")
        await manager.add_turn("t", "user", "Remind me to renew the passport.")
        await manager.add_turn("t", "user", "Done.")  # says nothing about *what* is done
        before = [e.content for e in (await manager.build_context("t", "")).pinned]
        await manager.add_turn("t", "user", "I already called the dentist.")
        after = [e.content for e in (await manager.build_context("t", "")).pinned]
        return before, after

    before, after = run(scenario())
    assert len(before) == 2
    assert len(after) == 1 and "passport" in after[0]
    done = [e for e in manager.repository.query(scopes=["thread:t"], kinds=["task"], active_only=False) if e.archived]
    assert done[0].metadata["status"] == "done" and done[0].content.endswith("[done]")


def test_tool_results_are_digested_and_folded(make_manager):
    manager = make_manager(recent_turns=1, compact_after_turns=1)

    async def scenario():
        await manager.add_turn("t", "user", "Check the weather in Malibu please.")
        entry = await manager.record_tool_result(
            "t", "get_weather_report", {"city": "Malibu", "api_key": "sk-secret-value-123456789"},
            {"forecast": "sunny " * 2000, "high": 24}, provenance={"tool_call_id": "tool_abc"})
        await manager.add_turn("t", "assistant", "It is sunny in Malibu, sir.")
        await converse(manager, "t", [filler(1)])
        return entry, await manager.compact("t")

    entry, report = run(scenario())
    assert entry.tokens < 250 and "chars omitted" in entry.content
    assert entry.metadata["args"]["api_key"] == "[REDACTED]" and "sk-secret" not in entry.content
    assert entry.metadata["output_chars"] > 12000 and entry.provenance["tool_call_id"] == "tool_abc"
    stored = manager.repository.get(entry.id)
    assert report and stored.archived and stored.parent_id == report.summaries_created[0]


def test_extractive_summarizer_keeps_whole_marked_sentences():
    texts = [
        "User: Hello there. We decided to ship version 2.4 on March 3. How are you today?",
        "Assistant: Very well, sir. The weather is pleasant and the birds are singing in the garden.",
        "User: Never restart the reactor without Pepper's approval. Thanks.",
        "Assistant: Of course. I shall not restart it without her approval under any circumstances.",
        "User: Tell me a story about a robot who learned to paint landscapes in the countryside.",
        "Assistant: Once upon a time a small robot found a set of brushes behind the old barn.",
    ]
    summary = ExtractiveSummarizer(max_chars=200).summarize_sync(texts)
    assert len(summary) < sum(map(len, texts)) * 0.5
    assert "We decided to ship version 2.4 on March 3." in summary
    assert "Never restart the reactor without Pepper's approval." in summary
    assert summary.index("decided") < summary.index("Never restart")  # original order kept
    assert ExtractiveSummarizer().summarize_sync([]) == ""
    assert ExtractiveSummarizer().summarize_sync(["User: Short."]) == "User: Short."


def test_llm_summarizer_guard_rails():
    texts = ["User: " + "We talked at length about the garden and the weather. " * 6,
             "User: Never deploy on Fridays."]
    must_keep = ["Never deploy on Fridays."]

    async def lossy(prompt):
        assert "Never deploy on Fridays." in prompt
        return "They talked about the garden."

    async def faithful(prompt):
        return "Garden chat. Rule: never deploy on Fridays."

    async def broken(prompt):
        raise RuntimeError("model offline")

    async def empty(prompt):
        return "  "

    async def verbose(prompt):
        return "blah " * 500

    def go(fn):
        return run(LLMSummarizer(fn).summarize(texts, instruction="Summarise.", must_keep=must_keep))

    assert go(lossy) == "They talked about the garden.\nKey points:\n- Never deploy on Fridays."
    assert go(faithful) == "Garden chat. Rule: never deploy on Fridays."
    for failing in (broken, empty, verbose):
        fallback = go(failing)
        assert "Never deploy on Fridays." in fallback and len(fallback) < len("\n".join(texts))


def test_manager_uses_injected_summarizer(make_manager):
    calls = []

    async def complete(prompt):
        calls.append(prompt)
        return "Compact model summary."

    manager = make_manager(recent_turns=1, compact_after_turns=1, summarizer=LLMSummarizer(complete))
    run(converse(manager, "t", [("Never deploy on Fridays.", "Understood."), filler(1)]))
    assert run(manager.maybe_compact("t"))
    bundle = run(manager.build_context("t", ""))
    assert bundle.summary.startswith("Compact model summary.")
    assert "Never deploy on Fridays." in bundle.summary  # dropped by the model, re-attached verbatim
    assert len(calls) == 1 and "User: Never deploy on Fridays." in calls[0]


def test_forget_during_summarisation_discards_the_summary(make_manager):
    holder = {}

    async def complete(prompt):
        holder["manager"].forget(thread_id="t")  # the user erases the thread while the model is busy
        return "A summary that would preserve erased content."

    manager = holder["manager"] = make_manager(recent_turns=0, compact_after_turns=1,
                                               summarizer=LLMSummarizer(complete))
    run(converse(manager, "t", [("My secret project is codenamed Veronica.", "Understood.")]))
    assert run(manager.compact("t")) is None
    assert manager.repository.query(scopes=["thread:t"], active_only=False) == []


def test_concurrent_turns_and_compaction_stay_consistent(make_manager):
    async def slow(prompt):
        await asyncio.sleep(0.01)  # yield, so writers interleave with the summariser
        return "Summary of a block of turns."

    manager = make_manager(recent_turns=1, compact_after_turns=2, summary_fanout=3,
                           summarizer=LLMSummarizer(slow))

    async def writer():
        for i in range(30):
            await manager.add_turn("t", "user", f"User message number {i} about subsystem {i}.")
            await manager.add_turn("t", "assistant", f"Assistant reply number {i}.")
            await asyncio.sleep(0)

    async def compactor():
        for _ in range(25):
            await manager.maybe_compact("t")
            await asyncio.sleep(0.002)

    async def scenario():
        await asyncio.gather(writer(), compactor(), compactor(), compactor())
        await manager.compact("t")

    run(scenario())
    everything = manager.repository.query(scopes=["thread:t"], kinds=["message"], active_only=False)
    assert len(everything) == 60
    active = [m for m in everything if not m.archived]
    assert [m.content for m in active] == ["User message number 29 about subsystem 29.", "Assistant reply number 29."]

    summaries = {s.id: s for s in manager.repository.query(scopes=["thread:t"], kinds=["summary"], active_only=False)}
    archived = [m for m in everything if m.archived]
    assert all(m.parent_id in summaries for m in archived)  # none lost, none orphaned
    claimed = [sid for s in summaries.values() if s.level == 1 for sid in s.source_ids]
    assert len(claimed) == len(set(claimed)) == len(archived)  # each turn summarised exactly once
    assert all(s.parent_id in summaries for s in summaries.values() if s.archived)
    per_level = {}
    for s in summaries.values():
        if not s.archived:
            per_level[s.level] = per_level.get(s.level, 0) + 1
    assert all(count < 3 for count in per_level.values())  # roll-up kept every level under the fan-out
