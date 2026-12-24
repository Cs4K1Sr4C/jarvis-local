"""Knowledge graph: extraction, scoped storage, multi-hop queries, and its part in retrieval."""

import asyncio
import json

import pytest

from jarvis_ai.graph import COOCCURS, KnowledgeGraph, extract_pattern, normalise
from jarvis_core.db import Database
from jarvis_core.errors import PermissionDenied, SchemaValidationError
from jarvis_core.tracing import build_observability
from jarvis_core.config import build_config
from tests.ai.helpers import OPERATOR, make_ai
from tests.support import RoutedLLM

HARBOUR = ("Crane Three is maintained by Nordhaven Services. Nordhaven Services reports to Ilse Brandt. "
           "The harbour office closes at six. Ilse Brandt signed the Pier Seven contract in March.")


def graph(can_read=None):
    db = Database(":memory:")
    obs = build_observability(build_config({}).observability, db)
    return KnowledgeGraph(db, obs, can_read=can_read)


def test_pattern_extraction_finds_names_and_the_words_between_them():
    found = extract_pattern(HARBOUR)
    names = {e["name"] for e in found["entities"]}
    assert {"Crane Three", "Nordhaven Services", "Ilse Brandt", "Pier Seven"} <= names
    assert "The" not in names and "The harbour" not in names  # a capital at the start of a sentence is not a name
    triples = {(r["subject"], r["predicate"], r["object"]) for r in found["relations"]}
    assert ("Crane Three", "is maintained by", "Nordhaven Services") in triples
    assert ("Nordhaven Services", "reports to", "Ilse Brandt") in triples
    assert ("Ilse Brandt", "signed the", "Pier Seven") in triples
    far = extract_pattern("Anna Kovacs, who had spent most of the previous decade abroad and rarely wrote home, finally met Bela Nagy.")
    assert [r["predicate"] for r in far["relations"]] == [COOCCURS] and far["relations"][0]["confidence"] < 0.5
    assert extract_pattern("NASA and ESA launched it. Rain fell.")["entities"] == [{"name": "NASA", "type": None}, {"name": "ESA", "type": None}]
    assert normalise("  Ilse   BRANDT ") == "ilse brandt"


def test_queries_follow_relations_across_documents_and_respect_scopes():
    g = graph(can_read=lambda principal, scope: scope == "shared:documents" or principal == "operator")
    g.add(extract_pattern("Crane Three is maintained by Nordhaven Services."), entry_id="e1", scope="shared:documents", source="cranes.md")
    g.add(extract_pattern("Nordhaven Services reports to Ilse Brandt."), entry_id="e2", scope="shared:documents", source="org.md")
    g.add(extract_pattern("Ilse Brandt earns more than Otto Lang."), entry_id="e3", scope="agent:hera", source="private.md")
    assert [e["name"] for e in g.match("who looks after crane three?", principal="athena")] == ["Crane Three"]
    one = g.query("who looks after crane three?", principal="athena", hops=1)
    assert [(f["subject"], f["object"]) for f in one["facts"]] == [("Crane Three", "Nordhaven Services")] and one["entry_ids"] == ["e1"]
    two = g.query("who looks after crane three?", principal="athena", hops=2)
    assert [f["hop"] for f in two["facts"]] == [1, 2] and two["facts"][1]["object"] == "Ilse Brandt" and two["facts"][1]["sources"] == ["org.md"]
    assert two["facts"][0]["score"] > two["facts"][1]["score"] and all(f["trust"] == "untrusted" for f in two["facts"])
    assert "Otto Lang" not in json.dumps(g.query("Ilse Brandt", principal="athena", hops=2))  # another agent's private scope
    assert "Otto Lang" in json.dumps(g.query("Ilse Brandt", principal="operator", hops=2))
    assert g.query("nothing named here", principal="athena") == {"entities": [], "facts": [], "entry_ids": []}
    about = g.neighbours("ilse brandt", principal="athena")
    assert about["entity"]["name"] == "Ilse Brandt" and about["sources"] == ["org.md"] and len(about["relations"]) == 1
    assert g.neighbours("nobody", principal="athena")["entity"] is None
    assert g.stats(principal="athena") == {"entities": 3, "relations": 2, "top": g.stats(principal="athena")["top"]}
    g.add(extract_pattern("Crane Three is maintained by Nordhaven Services."), entry_id="e1", scope="shared:documents", source="cranes.md")
    assert g.stats(principal="athena")["relations"] == 2  # the same statement from the same entry is not counted twice
    assert g.forget_entries(["e2"]) == 1 and g.match("Ilse Brandt", principal="athena") == []
    assert g.prune(lambda entry_id: False) == 2 and g.stats(principal="operator")["entities"] == 0
    block = KnowledgeGraph.render(one["facts"])
    assert block.startswith('<knowledge-graph trust="untrusted">') and "Crane Three — is maintained by — Nordhaven Services (source: cranes.md)" in block


def test_model_extraction_is_validated_and_cannot_invent_names(tmp_path):
    replies = [json.dumps({"entities": [{"name": "Crane Three", "type": "asset"}, {"name": "Mallory Corp", "type": "org"}],
                           "relations": [{"subject": "Crane Three", "predicate": "is maintained by", "object": "Nordhaven Services"},
                                         {"subject": "Crane Three", "predicate": "is owned by", "object": "Mallory Corp"}]}),
               "I could not find anything, sorry!"]

    async def scenario():
        rt, ai, events = make_ai(tmp_path, llm=RoutedLLM(lambda messages, tools: replies.pop(0)))
        await rt.start()
        g = ai.rag.graph
        good = await g.extract("Crane Three is maintained by Nordhaven Services.", method="model", by=OPERATOR)
        assert good["origin"] == "model" and [e["name"] for e in good["entities"]] == ["Crane Three"]
        assert [r["object"] for r in good["relations"]] == ["Nordhaven Services"]  # "Mallory Corp" is not in the passage
        bad = await g.extract("Crane Three is maintained by Nordhaven Services.", method="model", by=OPERATOR)
        assert bad["origin"] == "pattern" and "ai.graph.extraction_fallback" in [t for t, _ in events]
        with pytest.raises(SchemaValidationError):
            await g.extract("x", method="guess")
        await rt.close()

    asyncio.run(scenario())


def test_retrieval_adds_passages_reached_through_the_graph(tmp_path):
    async def scenario():
        seen = []
        rt, ai, events = make_ai(tmp_path, llm=RoutedLLM(lambda messages, tools: seen.append(messages[-1]["content"]) or "Extension 4471 [2]."))
        await rt.start()
        rag = ai.rag
        done = await rag.ingest("Crane Three is maintained by Nordhaven Services.", source="cranes.md", by=OPERATOR)
        assert done["graph"] == {"entities": 2, "relations": 1, "method": "pattern"}
        await rag.ingest("Nordhaven Services reports to Ilse Brandt, whose telephone extension is 4471.", source="org.md", by=OPERATOR)
        skipped = await rag.ingest("Otto Lang repairs Pier Seven.", source="pier.md", by=OPERATOR, graph=False)
        assert skipped["graph"] == {"entities": 0, "relations": 0, "method": None}
        with pytest.raises(SchemaValidationError):
            await rag.ingest("x y z", source="bad.md", by=OPERATOR, graph="magic")
        plain = await rag.retrieve("Crane Three upkeep", by=OPERATOR, top_k=1, graph=False)
        assert plain["graph"] is None and [p["source"] for p in plain["passages"]] == ["cranes.md"]
        found = await rag.retrieve("Crane Three upkeep", by=OPERATOR, top_k=1, hops=2)
        assert [p["source"] for p in found["passages"]] == ["cranes.md", "org.md"] and found["passages"][1]["via"] == "graph"
        assert [f["object"] for f in found["graph"]["facts"]] == ["Nordhaven Services", "Ilse Brandt"]
        assert rag.stats["graph_passages"] == 1 and rag.stats["graph_relations"] == 2
        reply = await rag.answer("Who is responsible for Crane Three and what is their extension?", by=OPERATOR, top_k=1, hops=2)
        assert '<knowledge-graph trust="untrusted">' in seen[0] and seen[0].index("<retrieved-documents") < seen[0].index("<knowledge-graph")
        assert reply["citations"][0]["source"] == "org.md" and reply["graph"]["entities"][0]["name"] == "Crane Three"
        with pytest.raises(PermissionDenied):
            await rag.reindex(by="hermes")
        rt.memory.forget(entry_id=done["entry_ids"][0], principal=OPERATOR)
        again = await rag.reindex(by=OPERATOR)
        assert again["graph_entries_pruned"] == 1 and "ai.rag.reindexed" in [t for t, _ in events]
        assert (await rag.retrieve("Crane Three upkeep", by=OPERATOR, top_k=1, hops=2))["graph"]["facts"] == []
        await rt.close()

    asyncio.run(scenario())
