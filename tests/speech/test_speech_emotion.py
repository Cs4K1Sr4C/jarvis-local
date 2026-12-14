import pytest

from jarvis_speech.emotion import (
    DimensionEstimate,
    EmotionAnalysisEngine,
    EmotionEstimate,
    INTENTS,
    TONES,
)


@pytest.fixture
def engine():
    return EmotionAnalysisEngine()


def top(weights):
    return max(weights, key=weights.get)


def test_tone_is_multi_label(engine):
    est = engine.analyze("Unfortunately the reactor is unstable, which is obviously a delightful surprise.")
    assert set(est.tones) == set(TONES)
    assert est.tones["concern"] > 0.4 and est.tones["dry_wit"] > 0.4
    assert all(0.0 <= w <= 1.0 for w in est.tones.values())
    assert len(est.top_tones(3)) >= 2


def test_distinct_registers(engine):
    alarm = engine.analyze("Warning, sir: the reactor is failing. Evacuate immediately!")
    assert top(alarm.tones) == "alarm" and alarm.style == "urgent" and alarm.urgency > 0.6
    assert top(alarm.intents) == "warn"
    explain = engine.analyze("This works because the arc reactor essentially converts the output, which means "
                             "the suit draws its power directly from the core.")
    assert explain.style == "explanatory" and top(explain.intents) == "explain"
    instruct = engine.analyze("First, open the panel and press the red button.")
    assert instruct.style == "instructional" and top(instruct.intents) == "instruct"
    casual = engine.analyze("Yeah, okay, that's cool.")
    assert casual.style == "casual" and casual.formality < 0.5
    formal = engine.analyze("However, sir, I would therefore advise against it.")
    assert formal.formality > 0.5
    assert set(alarm.intents) == set(INTENTS)


def test_negation_flips_the_cue(engine):
    worried = engine.analyze("I am worried about the reactor.")
    calm = engine.analyze("I am not worried about the reactor.")
    assert worried.tones["concern"] > 0.5
    assert calm.tones["concern"] < 0.05 and calm.tones["calm"] > 0.2


def test_intensifiers_and_downtoners_scale_weights(engine):
    plain = engine.analyze("That is dangerous for everyone here.").tones["alarm"]
    strong = engine.analyze("That is extremely dangerous for everyone here.").tones["alarm"]
    mild = engine.analyze("That is slightly dangerous for everyone here.").tones["alarm"]
    assert mild < plain < strong


def test_user_context_shapes_the_reply_estimate(engine):
    reply = "Certainly, sir. I will see to it."
    neutral = engine.analyze(reply)
    rushed = engine.analyze(reply, user_text="HURRY! I need it now, it's an emergency!")
    assert rushed.urgency > neutral.urgency + 0.3
    comforting = engine.analyze("I am here if you want to talk.", user_text="My dog died and I feel so sad and lonely.")
    assert comforting.tones["empathy"] > 0.4 and comforting.style == "empathetic"
    assert engine.analyze("I am here if you want to talk.").tones["empathy"] < comforting.tones["empathy"]


def test_sentence_level_variation_with_mild_carry_over(engine):
    first = "Warning: the core is in critical danger!"
    second = "The weather tomorrow is sunny."
    alone = engine.analyze(second)
    after = engine.analyze(second, previous=[first])
    assert engine.analyze(first).tones["alarm"] > 0.8
    # The second sentence keeps its own (mild) reading, tinted but not dominated by the first.
    assert alone.tones["alarm"] < after.tones["alarm"] < 0.5


def test_emphasis_targets(engine):
    est = engine.analyze("Do NOT touch the *red* wire, it carries 4000 volts and is extremely hot.")
    words = {e.word: e.reason for e in est.emphasis}
    assert words.get("NOT") == "capitals" and words.get("red") == "marked"
    assert "hot" in words or "4000" in words
    assert all(est.emphasis[i].start < est.emphasis[i + 1].start for i in range(len(est.emphasis) - 1))
    assert len(est.emphasis) <= 4


def test_prosodic_cues(engine):
    est = engine.analyze("Shall I bring the red, the gold (your favourite), or the silver one?")
    assert est.cues["question"] and est.cues["list"] and est.cues["parenthetical"]
    assert engine.analyze("Well, I suppose...").cues["trailing_off"]


def test_estimates_are_uncertain_and_decay_toward_neutral(engine):
    vague = engine.analyze("The weather is 21 degrees.")
    assert vague.certainty < 0.3 and vague.style == "neutral"
    strong = engine.analyze("Warning, sir: the reactor is failing. Evacuate immediately!")
    assert strong.certainty > vague.certainty
    for est in (vague, strong):
        tempered = est.tempered()
        assert all(tempered.tones[k] <= est.tones[k] for k in est.tones)
        assert tempered.urgency <= est.urgency
        assert abs(tempered.formality - 0.5) <= abs(est.formality - 0.5)
    low = EmotionEstimate(tones={"alarm": 0.9}, style="urgent", urgency=0.9, formality=1.0,
                          confidences={"tone": 0.1, "style": 0.1, "urgency": 0.1, "formality": 0.1})
    tempered = low.tempered()
    assert tempered.tones["alarm"] == pytest.approx(0.09) and tempered.style == "neutral"
    assert tempered.urgency == pytest.approx(0.09) and tempered.formality == pytest.approx(0.55)


def test_hedged_versus_assertive(engine):
    assert engine.analyze("Perhaps it might possibly work, I think.").assertiveness < 0.3
    assert engine.analyze("It will definitely work, absolutely.").assertiveness > 0.7


def test_analyzer_registry_enable_disable_and_plugin(engine):
    names = [a["name"] for a in engine.analyzers()]
    assert "lexicon_tone" in names and all(a["enabled"] for a in engine.analyzers())
    engine.set_enabled("lexicon_tone", False)
    assert engine.analyze("Danger! Evacuate immediately!").tones == {}
    engine.set_enabled("lexicon_tone", True)
    with pytest.raises(KeyError):
        engine.set_enabled("nope", True)

    class ConfidentModel:
        """Stands in for a trained classifier plugged in beside the lexicon."""
        name = "ml_tone"
        dimension = "tone"

        def analyze(self, ctx):
            return DimensionEstimate("tone", {"joy": 1.0}, 0.9)

    engine.register(ConfidentModel())
    fused = engine.analyze("The weather is 21 degrees.")
    # Confidence-weighted fusion: the confident plug-in dominates the unsure lexicon.
    assert fused.tones["joy"] > 0.8 and fused.confidence("tone") == pytest.approx(0.9)
    engine.unregister("ml_tone")
    assert engine.analyze("The weather is 21 degrees.").tones["joy"] < 0.1


def test_to_dict_is_json_safe(engine):
    import json
    json.dumps(engine.analyze("Do NOT panic, sir!", user_text="help!").to_dict())
