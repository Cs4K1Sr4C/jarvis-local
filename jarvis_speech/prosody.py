"""From expressive context to concrete voice parameters.

:class:`ProsodyPlanner` turns an :class:`~jarvis_speech.emotion.EmotionEstimate`
plus chunk metadata into a :class:`ProsodyPlan` for one chunk. The mapping is a
weighted sum: every tone, intent and scalar dimension pushes each parameter by
``effect × weight × confidence``, on top of a blend between the active profile
and the preset matching the detected speaking style.

Two guards keep the result listenable:

* **Smoothing.** Consecutive chunks of one utterance are exponentially smoothed
  and their per-chunk change is clamped, so the voice glides between registers
  instead of jumping.
* **Safety clamps.** Whatever the scoring says, rate, pitch and gain stay inside
  a range where speech remains intelligible.
"""

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from jarvis_speech.chunking import SpeechChunk
from jarvis_speech.emotion import EmotionEstimate
from jarvis_speech.profiles import VoiceProfile, VoiceProfileManager

# Hard intelligibility limits (applied after everything else).
RATE_LIMITS = (0.8, 1.3)
PITCH_LIMITS = (-3.0, 3.0)
GAIN_LIMITS = (-6.0, 6.0)
# Largest change allowed between consecutive chunks.
MAX_STEP = {"rate": 0.08, "pitch_semitones": 0.75, "gain_db": 1.5}

# Additive effect of a fully-weighted, fully-trusted label. Units: rate
# (fraction), pitch (semitones), gain (dB), pause (fraction of pause length).
_TONE_EFFECTS: Dict[str, Dict[str, float]] = {
    "joy": {"rate": 0.05, "pitch": 0.7, "gain": 0.8, "pause": -0.10},
    "amusement": {"rate": 0.03, "pitch": 0.5, "gain": 0.3, "pause": -0.05},
    "calm": {"rate": -0.03, "pitch": -0.2, "gain": -0.5, "pause": 0.10},
    "concern": {"rate": -0.03, "pitch": -0.3, "gain": 0.0, "pause": 0.12},
    "empathy": {"rate": -0.07, "pitch": -0.5, "gain": -1.2, "pause": 0.25},
    "alarm": {"rate": 0.13, "pitch": 0.9, "gain": 2.0, "pause": -0.35},
    "frustration": {"rate": 0.04, "pitch": -0.2, "gain": 1.0, "pause": -0.10},
    "sadness": {"rate": -0.09, "pitch": -0.8, "gain": -1.5, "pause": 0.30},
    "curiosity": {"rate": 0.0, "pitch": 0.5, "gain": 0.0, "pause": 0.05},
    "assurance": {"rate": 0.02, "pitch": -0.2, "gain": 0.6, "pause": -0.05},
    "dry_wit": {"rate": -0.04, "pitch": -0.4, "gain": -0.3, "pause": 0.20},
}
_INTENT_EFFECTS: Dict[str, Dict[str, float]] = {
    "explain": {"rate": -0.03, "pause": 0.12},
    "instruct": {"rate": -0.05, "pause": 0.20, "gain": 0.3},
    "warn": {"rate": 0.04, "gain": 1.2, "pitch": 0.3, "pause": -0.10},
    "apologise": {"rate": -0.04, "gain": -0.6, "pitch": -0.2, "pause": 0.10},
    "greet": {"pitch": 0.4, "gain": 0.3},
    "joke": {"rate": -0.02, "pause": 0.15},
    "ask": {"pitch": 0.3},
}


@dataclass(frozen=True)
class ProsodyPlan:
    """Voice parameters for one chunk. All values are final (smoothed and clamped)."""

    rate: float = 1.0
    pitch_semitones: float = 0.0
    gain_db: float = 0.0
    pause_before_ms: int = 0
    pause_after_ms: int = 0
    # (start_fraction, end_fraction, strength 0..1) over the chunk's spoken text
    emphasis: Tuple[Tuple[float, float, float], ...] = ()
    expressiveness: float = 0.5
    intensity: float = 0.5
    contour: str = "falling"  # falling | rising | emphatic | level
    profile: str = ""
    style: str = "neutral"
    contributions: Dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "rate": round(self.rate, 4), "pitch_semitones": round(self.pitch_semitones, 3),
            "gain_db": round(self.gain_db, 3), "pause_before_ms": self.pause_before_ms,
            "pause_after_ms": self.pause_after_ms,
            "emphasis": [[round(a, 3), round(b, 3), round(s, 3)] for a, b, s in self.emphasis],
            "expressiveness": round(self.expressiveness, 3), "intensity": round(self.intensity, 3),
            "contour": self.contour, "profile": self.profile, "style": self.style,
            "contributions": {k: round(v, 3) for k, v in self.contributions.items()},
        }


def _clamp(value: float, limits: Tuple[float, float]) -> float:
    return max(limits[0], min(limits[1], value))


class ProsodyPlanner:
    def __init__(self, profiles: VoiceProfileManager, *, smoothing: float = 0.6, enabled: bool = True,
                 style_blend: float = 0.6):
        self._profiles = profiles
        self.smoothing = max(0.0, min(0.95, smoothing))
        self.enabled = enabled
        self.style_blend = style_blend
        self._previous: Optional[ProsodyPlan] = None

    def reset(self) -> None:
        """Forget the previous chunk (call at the start of each utterance)."""
        self._previous = None

    def plan(self, chunk: SpeechChunk, estimate: Optional[EmotionEstimate], profile: VoiceProfile) -> ProsodyPlan:
        if not self.enabled or estimate is None:
            plan = ProsodyPlan(
                rate=_clamp(profile.rate, RATE_LIMITS),
                pitch_semitones=_clamp(profile.pitch_semitones, PITCH_LIMITS),
                gain_db=_clamp(profile.gain_db, GAIN_LIMITS),
                pause_after_ms=int(chunk.pause_after_ms * profile.pause_scale),
                expressiveness=0.0, intensity=profile.intensity,
                contour="rising" if chunk.is_question else "falling", profile=profile.name,
            )
            self._previous = plan
            return plan

        est = estimate.tempered()
        base = self._style_blended(profile, est)
        expr = base["expressiveness"]

        deltas = {"rate": 0.0, "pitch": 0.0, "gain": 0.0, "pause": 0.0}
        contributions: Dict[str, float] = {}

        def push(source: str, effects: Dict[str, float], weight: float) -> None:
            if weight < 0.03:
                return
            contributions[source] = weight
            for key, amount in effects.items():
                deltas[key] += amount * weight

        for label, weight in est.tones.items():
            push(f"tone:{label}", _TONE_EFFECTS.get(label, {}), weight)
        for label, weight in est.intents.items():
            push(f"intent:{label}", _INTENT_EFFECTS.get(label, {}), weight)
        push("urgency", {"rate": 0.10, "gain": 1.2, "pause": -0.30, "pitch": 0.3}, est.urgency)
        push("formality", {"rate": -0.02, "pause": 0.08}, max(0.0, est.formality - 0.5) * 2)
        push("hedged", {"rate": -0.03, "pitch": 0.2, "pause": 0.10}, max(0.0, 0.5 - est.assertiveness) * 2)
        push("assertive", {"gain": 0.5, "pitch": -0.2}, max(0.0, est.assertiveness - 0.5) * 2)

        if chunk.is_exclamation:
            deltas["gain"] += 0.8
        if chunk.is_question:
            deltas["pitch"] += 0.4

        target = {
            "rate": base["rate"] * (1.0 + deltas["rate"] * expr * (0.5 + base["rhythm_variability"])),
            "pitch_semitones": base["pitch_semitones"] + deltas["pitch"] * expr * base["intonation_range"],
            "gain_db": base["gain_db"] + deltas["gain"] * expr * (0.5 + base["intensity"]),
        }

        prev = self._previous
        if prev is not None:
            for key, step in MAX_STEP.items():
                before = getattr(prev, key)
                smoothed = self.smoothing * before + (1.0 - self.smoothing) * target[key]
                target[key] = before + max(-step, min(step, smoothed - before))

        pause_factor = max(0.3, base["pause_scale"] * (1.0 + deltas["pause"] * expr))
        pause_after = int(round(chunk.pause_after_ms * pause_factor))
        # A beat of silence before a soft or reflective reply reads as consideration.
        pause_before = 0
        if chunk.is_first and deltas["pause"] > 0.1:
            pause_before = int(min(250, 600 * deltas["pause"] * expr))

        if chunk.is_question:
            contour = "rising"
        elif chunk.is_exclamation or est.urgency > 0.5:
            contour = "emphatic"
        elif est.cues.get("trailing_off"):
            contour = "level"
        else:
            contour = "falling"

        plan = ProsodyPlan(
            rate=_clamp(target["rate"], RATE_LIMITS),
            pitch_semitones=_clamp(target["pitch_semitones"], PITCH_LIMITS),
            gain_db=_clamp(target["gain_db"], GAIN_LIMITS),
            pause_before_ms=pause_before,
            pause_after_ms=max(0, min(1200, pause_after)),
            emphasis=_emphasis_spans(chunk, est, base["emphasis_strength"]),
            expressiveness=expr,
            intensity=base["intensity"],
            contour=contour,
            profile=profile.name,
            style=est.style,
            contributions=contributions,
        )
        self._previous = plan
        return plan

    def _style_blended(self, profile: VoiceProfile, est: EmotionEstimate) -> Dict[str, float]:
        """Blend the active profile toward the preset for the detected speaking style."""
        names = ("rate", "pitch_semitones", "intonation_range", "gain_db", "pause_scale",
                 "emphasis_strength", "rhythm_variability", "expressiveness", "intensity")
        base = {n: float(getattr(profile, n)) for n in names}
        if est.style == "neutral" or est.style == profile.name or not self._profiles.exists(est.style):
            return base
        # The active profile is the voice's identity; the style preset only
        # contributes its *offset from neutral*, scaled by how sure we are.
        weight = self.style_blend * est.confidence("style")
        style = self._profiles.get(est.style)
        neutral = VoiceProfile("neutral")
        for n in names:
            base[n] += weight * (float(getattr(style, n)) - float(getattr(neutral, n)))
        base["expressiveness"] = max(0.0, min(1.0, base["expressiveness"]))
        base["intensity"] = max(0.0, min(1.0, base["intensity"]))
        base["pause_scale"] = max(0.3, base["pause_scale"])
        return base


def _emphasis_spans(chunk: SpeechChunk, est: EmotionEstimate, strength: float) -> Tuple[Tuple[float, float, float], ...]:
    """Locate emphasis words in the spoken text as fractions of its length.

    The audio position of a word is not known to the planner; a word's share
    of the characters is used as a proxy for its share of the duration.
    """
    spoken = chunk.speech_text
    if not spoken or strength <= 0:
        return ()
    spans = []
    cursor = 0
    lowered = spoken.lower()
    for target in est.emphasis:
        pos = lowered.find(target.word.lower(), cursor)
        if pos < 0:
            pos = lowered.find(target.word.lower())
        if pos < 0 or target.strength * strength < 0.05:
            continue
        end = pos + len(target.word)
        cursor = end
        spans.append((pos / len(spoken), end / len(spoken), min(1.0, target.strength * strength * 2)))
    return tuple(spans)
