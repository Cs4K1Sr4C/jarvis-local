import dataclasses

import pytest

from jarvis_core.db import Database
from jarvis_core.errors import NotFound, PermissionDenied, SchemaValidationError
from jarvis_speech.chunking import chunk_text
from jarvis_speech.emotion import EmotionAnalysisEngine
from jarvis_speech.profiles import PRESETS, VoiceProfile, VoiceProfileManager
from jarvis_speech.prosody import GAIN_LIMITS, MAX_STEP, PITCH_LIMITS, RATE_LIMITS, ProsodyPlanner


def test_presets_exist_and_are_immutable():
    manager = VoiceProfileManager()
    assert {p.name for p in PRESETS} == {"jarvis", "explanatory", "instructional", "casual", "urgent",
                                         "reflective", "empathetic"}
    assert manager.get("urgent").rate > manager.get("jarvis").rate > manager.get("reflective").rate
    for action in (lambda: manager.update("jarvis", rate=1.2), lambda: manager.delete("jarvis"),
                   lambda: manager.rollback("jarvis", 1)):
        with pytest.raises(PermissionDenied):
            action()
    with pytest.raises(SchemaValidationError):
        manager.create(VoiceProfile("jarvis"))


def test_validation_rejects_out_of_range_and_malformed():
    manager = VoiceProfileManager()
    for bad in (dict(rate=2.0), dict(pitch_semitones=-9), dict(expressiveness=1.5), dict(gain_db=float("nan")),
                dict(rate="fast"), dict(providers=("",)), dict(filters=({"cutoff_hz": 70},))):
        with pytest.raises(SchemaValidationError):
            manager.create(VoiceProfile("mine", **bad))
    with pytest.raises(SchemaValidationError):
        manager.create(VoiceProfile("bad name!"))
    with pytest.raises(SchemaValidationError):
        VoiceProfile.from_dict({"name": "x", "speed": 2})
    assert not manager.exists("mine")


def test_crud_versioning_and_rollback():
    manager = VoiceProfileManager()
    v1 = manager.clone("jarvis", "butler", description="mine")
    assert v1.version == 1 and not v1.preset and v1.filters == manager.get("jarvis").filters
    v2 = manager.update("butler", rate=1.1, pitch_semitones=-1.0)
    v3 = manager.update("butler", rate=0.9)
    assert (v2.version, v3.version) == (2, 3) and manager.get("butler").rate == 0.9
    assert manager.get("butler", 2).rate == 1.1 and manager.get("butler", 1).rate == 1.0
    with pytest.raises(SchemaValidationError):
        manager.update("butler", rate=9)
    with pytest.raises(SchemaValidationError):
        manager.update("butler", name="other")
    assert manager.get("butler").version == 3  # failed updates leave nothing behind
    rolled = manager.rollback("butler", 2)
    assert rolled.version == 4 and rolled.rate == 1.1 and rolled.pitch_semitones == -1.0
    assert [p.version for p in manager.history("butler")] == [1, 2, 3, 4]
    with pytest.raises(NotFound):
        manager.get("butler", 99)
    manager.delete("butler")
    with pytest.raises(NotFound):
        manager.get("butler")
    assert "butler" not in [p.name for p in manager.list()]


def test_profiles_persist_across_restarts(tmp_path):
    path = str(tmp_path / "jarvis.db")
    first = VoiceProfileManager(Database(path))
    first.clone("casual", "weekend", providers=["pocket_tts"], voice_sample="/v/a.wav")
    first.update("weekend", rate=1.2)
    second = VoiceProfileManager(Database(path))
    loaded = second.get("weekend")
    assert loaded.rate == 1.2 and loaded.version == 2 and loaded.providers == ("pocket_tts",)
    assert loaded.voice_sample == "/v/a.wav" and second.get("weekend", 1).rate == 1.05
    second.delete("weekend")
    assert not VoiceProfileManager(Database(path)).exists("weekend")


def test_compose_blends_numeric_parameters():
    manager = VoiceProfileManager()
    emp, ref = manager.get("empathetic"), manager.get("reflective")
    blend = manager.compose({"empathetic": 0.6, "reflective": 0.4})
    assert blend.rate == pytest.approx(0.6 * emp.rate + 0.4 * ref.rate, abs=1e-3)
    assert blend.pause_scale == pytest.approx(0.6 * emp.pause_scale + 0.4 * ref.pause_scale, abs=1e-3)
    assert blend.name == "composed" and not blend.preset and blend.filters == emp.filters
    assert manager.compose({"urgent": 3, "jarvis": 1}).rate == pytest.approx(0.75 * 1.16 + 0.25 * 1.0, abs=1e-3)
    saved = manager.create(dataclasses.replace(blend, name="soft"))
    assert manager.get("soft") == saved
    with pytest.raises(SchemaValidationError):
        manager.compose({})
    with pytest.raises(NotFound):
        manager.compose({"nope": 1})


# -- prosody -----------------------------------------------------------------

def plans_for(text, user_text=None, profile="jarvis", smoothing=0.6, manager=None):
    manager, engine = manager or VoiceProfileManager(), EmotionAnalysisEngine()
    planner = ProsodyPlanner(manager, smoothing=smoothing)
    return [
        planner.plan(c, engine.analyze(c.display_text, user_text=user_text), manager.get(profile))
        for c in chunk_text(text)
    ]


def test_contexts_get_distinct_plans():
    neutral = plans_for("The weather is 21 degrees today.")[0]
    urgent = plans_for("Warning, sir: the reactor is failing. Evacuate immediately!")[0]
    empathetic = plans_for("I'm very sorry to hear that. It is understandable to feel that way.",
                           user_text="my dog died and I feel so sad")[0]
    explanatory = plans_for("This works because the arc reactor essentially converts the output, which means "
                            "the suit draws its power directly from the core.")[0]
    assert urgent.rate > neutral.rate + 0.08 and urgent.gain_db > 1.0 and urgent.pitch_semitones > 0.3
    assert empathetic.rate < neutral.rate - 0.03 and empathetic.gain_db < -0.5 and empathetic.pitch_semitones < 0
    assert explanatory.rate < neutral.rate
    assert urgent.pause_after_ms < empathetic.pause_after_ms
    assert (urgent.style, empathetic.style, explanatory.style) == ("urgent", "empathetic", "explanatory")
    assert "tone:alarm" in urgent.contributions and "tone:empathy" in empathetic.contributions
    assert neutral.rate == pytest.approx(1.0, abs=0.02) and abs(neutral.gain_db) < 0.3


def test_questions_rise_and_emphasis_maps_to_text_fractions():
    plan = plans_for("Shall I prepare the suit?")[0]
    assert plan.contour == "rising"
    emphatic = plans_for("Do NOT touch the red wire under any circumstances.")[0]
    start, end, strength = emphatic.emphasis[0]
    text = "Do NOT touch the red wire under any circumstances."
    assert text[round(start * len(text)):round(end * len(text))] == "NOT" and 0 < strength <= 1


def test_consecutive_chunks_change_smoothly():
    text = ("The weather is fine and everything is calm. Warning! Danger! The reactor is failing, evacuate "
            "immediately! Hurry, hurry, it is critical! I am so sorry, sadly it is lost. It is a tragic loss.")
    plans = plans_for(text)
    assert len(plans) >= 4
    for before, after in zip(plans, plans[1:]):
        assert abs(after.rate - before.rate) <= MAX_STEP["rate"] + 1e-9
        assert abs(after.pitch_semitones - before.pitch_semitones) <= MAX_STEP["pitch_semitones"] + 1e-9
        assert abs(after.gain_db - before.gain_db) <= MAX_STEP["gain_db"] + 1e-9
    assert max(p.rate for p in plans) > min(p.rate for p in plans)  # it does move, just not abruptly

    # Without smoothing state (fresh utterance) the same sentence jumps straight to its target.
    direct = plans_for("Warning! Danger! The reactor is failing, evacuate immediately!")[0]
    assert direct.rate > plans[1].rate


def test_reset_starts_each_utterance_fresh():
    manager, engine = VoiceProfileManager(), EmotionAnalysisEngine()
    planner = ProsodyPlanner(manager)
    calm = chunk_text("Everything is calm and steady.")[0]
    alarm = chunk_text("Danger! Evacuate immediately, it is critical!")[0]
    profile = manager.get("jarvis")
    fresh = planner.plan(alarm, engine.analyze(alarm.display_text), profile)
    planner.reset()
    planner.plan(calm, engine.analyze(calm.display_text), profile)
    carried = planner.plan(alarm, engine.analyze(alarm.display_text), profile)
    planner.reset()
    again = planner.plan(alarm, engine.analyze(alarm.display_text), profile)
    assert carried.rate < fresh.rate and again == fresh


def test_safety_clamps_hold_for_extreme_profiles():
    manager = VoiceProfileManager()
    manager.create(VoiceProfile("extreme", rate=1.4, pitch_semitones=4.0, gain_db=6.0, expressiveness=1.0,
                                intonation_range=2.0, intensity=1.0, rhythm_variability=1.0))
    for plan in plans_for("DANGER! Evacuate immediately, hurry, it is extremely critical!!", profile="extreme",
                          user_text="HELP NOW!!!", manager=manager):
        assert RATE_LIMITS[0] <= plan.rate <= RATE_LIMITS[1]
        assert PITCH_LIMITS[0] <= plan.pitch_semitones <= PITCH_LIMITS[1]
        assert GAIN_LIMITS[0] <= plan.gain_db <= GAIN_LIMITS[1]


def test_disabled_planner_returns_the_plain_profile():
    manager = VoiceProfileManager()
    planner = ProsodyPlanner(manager, enabled=False)
    chunk = chunk_text("Danger! Evacuate immediately!")[0]
    plan = planner.plan(chunk, EmotionAnalysisEngine().analyze(chunk.display_text), manager.get("reflective"))
    assert plan.rate == manager.get("reflective").rate and plan.emphasis == () and plan.expressiveness == 0.0
    assert planner.plan(chunk, None, manager.get("jarvis")).rate == 1.0
