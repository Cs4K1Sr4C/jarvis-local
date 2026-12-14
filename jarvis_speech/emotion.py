"""Expressive-context estimation for speech synthesis.

This module estimates how a piece of *text* reads — its tone, intent, style,
formality, urgency, assertiveness and which words carry stress — so the
prosody planner can pick fitting voice parameters. It is deliberately modest
about what that means:

* The output is an inference about wording, not a statement about anyone's
  internal state. Every dimension carries a confidence, and
  :meth:`EmotionEstimate.tempered` shrinks low-confidence signals toward
  neutral before they influence the voice.
* Tone is multi-label: a sentence can be both concerned and dryly amused, and
  both weights are reported.
* The built-in analyzers are deterministic lexicon/rule models with no ML
  dependencies. Each analyzer is an independent object behind the
  :class:`Analyzer` protocol, so a trained classifier can be registered next to
  (or instead of) a built-in; estimates for the same dimension are fused by
  confidence.
"""

import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence, Tuple

TONES = (
    "joy", "amusement", "calm", "concern", "empathy", "alarm",
    "frustration", "sadness", "curiosity", "assurance", "dry_wit",
)
INTENTS = ("inform", "explain", "instruct", "confirm", "ask", "warn", "apologise", "greet", "farewell", "joke")
STYLES = ("neutral", "explanatory", "instructional", "casual", "urgent", "reflective", "empathetic")

_WORD = re.compile(r"[A-Za-z][A-Za-z'’-]*|\d+(?:[.,]\d+)*%?")

_NEGATORS = frozenset("not no never none nothing neither nor without hardly barely scarcely cannot".split())
_INTENSIFIERS = {
    "very": 1.5, "extremely": 1.8, "really": 1.4, "so": 1.3, "absolutely": 1.7, "utterly": 1.7,
    "incredibly": 1.7, "highly": 1.4, "deeply": 1.5, "terribly": 1.6, "truly": 1.4, "most": 1.3,
    "quite": 1.2, "rather": 1.1, "strongly": 1.5, "critically": 1.8, "completely": 1.5,
}
_DOWNTONERS = {"slightly": 0.6, "somewhat": 0.7, "a_bit": 0.6, "mildly": 0.6, "fairly": 0.8, "marginally": 0.5}

_TONE_LEXICON: Dict[str, Dict[str, float]] = {
    "joy": {
        "great": 0.6, "wonderful": 0.9, "excellent": 0.8, "delighted": 1.0, "glad": 0.7, "happy": 0.8,
        "congratulations": 1.0, "fantastic": 0.9, "splendid": 0.9, "pleased": 0.7, "perfect": 0.6,
        "marvelous": 0.9, "brilliant": 0.7, "success": 0.6, "celebrate": 0.8, "pleasure": 0.6, "love": 0.7,
    },
    "amusement": {
        "haha": 1.0, "funny": 0.8, "joke": 0.7, "amusing": 0.8, "hilarious": 1.0, "laugh": 0.7,
        "kidding": 0.8, "witty": 0.6, "cheeky": 0.6, "lol": 0.9,
    },
    "calm": {
        "calm": 0.8, "steady": 0.6, "stable": 0.6, "nominal": 0.7, "fine": 0.4, "relax": 0.8,
        "peaceful": 0.8, "normal": 0.4, "smoothly": 0.6, "gently": 0.6, "quiet": 0.5, "secure": 0.5,
    },
    "concern": {
        "worried": 0.9, "concern": 0.8, "concerned": 0.9, "afraid": 0.7, "risk": 0.6, "risky": 0.7,
        "careful": 0.6, "caution": 0.8, "unfortunately": 0.7, "problem": 0.5, "issue": 0.4,
        "trouble": 0.6, "unstable": 0.7, "unsafe": 0.8, "advise": 0.4, "recommend": 0.3, "inadvisable": 0.8,
    },
    "empathy": {
        "sorry": 0.8, "understand": 0.6, "understandable": 0.7, "condolences": 1.0, "difficult": 0.5,
        "tough": 0.5, "hard": 0.3, "here": 0.15, "support": 0.5, "sympathies": 1.0, "regret": 0.6,
        "apologies": 0.6, "apologize": 0.6, "apologise": 0.6, "comfort": 0.7,
    },
    "alarm": {
        "warning": 0.9, "danger": 1.0, "dangerous": 1.0, "emergency": 1.0, "immediately": 0.8,
        "critical": 0.9, "urgent": 1.0, "alert": 0.8, "evacuate": 1.0, "now": 0.25, "hurry": 0.9,
        "breach": 0.8, "failure": 0.7, "failing": 0.8, "fire": 0.7, "imminent": 0.9, "quickly": 0.6,
    },
    "frustration": {
        "annoying": 0.8, "frustrating": 0.9, "again": 0.25, "ridiculous": 0.7, "useless": 0.8,
        "broken": 0.5, "enough": 0.4, "ugh": 0.9, "damn": 0.8, "seriously": 0.5, "unacceptable": 0.8,
    },
    "sadness": {
        "sad": 0.9, "sadly": 0.8, "loss": 0.7, "lost": 0.4, "died": 0.9, "miss": 0.5, "grief": 1.0,
        "lonely": 0.8, "heartbroken": 1.0, "unhappy": 0.8, "disappointing": 0.6, "disappointed": 0.7,
        "painful": 0.7, "tragic": 0.9,
    },
    "curiosity": {
        "curious": 0.9, "wonder": 0.8, "interesting": 0.7, "intriguing": 0.9, "fascinating": 0.9,
        "perhaps": 0.3, "explore": 0.5, "investigate": 0.5, "strange": 0.5, "odd": 0.5,
    },
    "assurance": {
        "certainly": 0.8, "definitely": 0.8, "absolutely": 0.7, "indeed": 0.6, "sure": 0.5,
        "confident": 0.9, "guarantee": 0.8, "clearly": 0.5, "undoubtedly": 0.9, "precisely": 0.6,
        "course": 0.3, "always": 0.3, "will": 0.15, "done": 0.4, "complete": 0.4,
    },
    "dry_wit": {
        "obviously": 0.6, "naturally": 0.5, "shocking": 0.6, "surprise": 0.3, "apparently": 0.5,
        "allegedly": 0.6, "technically": 0.5, "dare": 0.5, "suppose": 0.4, "delightful": 0.4,
        "riveting": 0.8, "thrilling": 0.4, "bold": 0.3, "as_always": 0.6, "if_you_insist": 0.8,
        "what_could_go_wrong": 1.0, "how_reassuring": 0.9,
    },
}
# What a negated cue suggests instead ("not worried" reads as calm).
_NEGATION_FLIP = {
    "joy": "sadness", "calm": "concern", "concern": "calm", "alarm": "calm",
    "sadness": "calm", "assurance": "concern", "frustration": "calm",
}
_PHRASES = ("a bit", "as always", "if you insist", "what could go wrong", "how reassuring")

_HEDGES = frozenset(
    "maybe perhaps possibly probably might could seems appears likely unsure uncertain roughly "
    "approximately guess think believe suspect presumably somewhat arguably".split()
)
_ASSERTIVES = frozenset(
    "certainly definitely absolutely always never must will clearly undoubtedly precisely exactly "
    "confirmed verified guaranteed indeed".split()
)
_CONTRACTIONS = re.compile(r"\b\w+(?:'|’)(?:s|re|ve|ll|d|t|m)\b", re.I)
_CASUAL = frozenset("yeah yep nope hey hi ok okay cool gonna wanna kinda sorta stuff guys awesome sure thing lol".split())
_FORMAL = frozenset(
    "sir madam therefore however furthermore regarding shall accordingly consequently nevertheless "
    "pursuant kindly hereby moreover whilst indeed recommend advise".split()
)
_URGENT = frozenset(
    "urgent urgently now immediately hurry asap emergency quick quickly fast critical danger help "
    "warning alert evacuate seconds".split()
)
_DISTRESS = frozenset(
    "sad lost died death grief lonely scared afraid hurt pain tired exhausted depressed anxious "
    "stressed overwhelmed crying worried failed fired".split()
)
_CONTRAST = frozenset("but however instead rather not never only".split())
_EXPLAIN = frozenset("because therefore since means meaning essentially basically reason which thus hence so".split())
_STEP = re.compile(r"^\s*(?:\d+[.)]|step\s+\d+|first|second|third|next|then|finally|lastly)\b", re.I)
_IMPERATIVE = frozenset(
    "open close press click run install set turn go take put add remove select type enter check make "
    "use try start stop hold place connect restart save choose keep wait".split()
)
_REFLECT = frozenset("perhaps wonder suppose consider ponder reflect imagine sometimes meaning life remember".split())


@dataclass(frozen=True)
class EmphasisTarget:
    word: str
    start: int  # character offsets into the analysed text
    end: int
    strength: float  # 0..1
    reason: str


@dataclass(frozen=True)
class DimensionEstimate:
    """One analyzer's output: a value for a dimension plus how much to trust it."""

    dimension: str
    value: Any
    confidence: float


@dataclass(frozen=True)
class AnalysisContext:
    text: str
    tokens: Tuple[str, ...]
    user_text: str = ""
    previous: Tuple[str, ...] = ()
    is_question: bool = False
    is_exclamation: bool = False


class Analyzer(Protocol):
    """Plug-in point: implement this to add or replace a dimension estimator."""

    name: str
    dimension: str

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate: ...


@dataclass(frozen=True)
class EmotionEstimate:
    """Multi-dimensional, explicitly uncertain reading of a text span."""

    tones: Dict[str, float] = field(default_factory=dict)
    intents: Dict[str, float] = field(default_factory=dict)
    style: str = "neutral"
    formality: float = 0.5  # 0 casual … 1 formal
    urgency: float = 0.0
    assertiveness: float = 0.5  # 0 hedged … 1 assertive
    emphasis: Tuple[EmphasisTarget, ...] = ()
    cues: Dict[str, bool] = field(default_factory=dict)
    confidences: Dict[str, float] = field(default_factory=dict)
    certainty: float = 0.0

    def confidence(self, dimension: str) -> float:
        return self.confidences.get(dimension, 0.0)

    def top_tones(self, n: int = 3, threshold: float = 0.1) -> List[Tuple[str, float]]:
        ranked = sorted(self.tones.items(), key=lambda kv: -kv[1])
        return [(k, round(v, 3)) for k, v in ranked[:n] if v >= threshold]

    def tempered(self) -> "EmotionEstimate":
        """Shrink every signal toward neutral in proportion to its uncertainty.

        A weight of 0.8 held with confidence 0.3 becomes 0.24: weak evidence
        may tint the voice but must not swing it. Consumers that turn the
        estimate into behaviour should use this view.
        """
        tone_c, intent_c = self.confidence("tone"), self.confidence("intent")
        style_ok = self.confidence("style") >= 0.35
        return EmotionEstimate(
            tones={k: v * tone_c for k, v in self.tones.items()},
            intents={k: v * intent_c for k, v in self.intents.items()},
            style=self.style if style_ok else "neutral",
            formality=0.5 + (self.formality - 0.5) * self.confidence("formality"),
            urgency=self.urgency * self.confidence("urgency"),
            assertiveness=0.5 + (self.assertiveness - 0.5) * self.confidence("assertiveness"),
            emphasis=tuple(
                EmphasisTarget(e.word, e.start, e.end, e.strength * self.confidence("emphasis"), e.reason)
                for e in self.emphasis
            ),
            cues=dict(self.cues),
            confidences=dict(self.confidences),
            certainty=self.certainty,
        )

    def to_dict(self) -> dict:
        return {
            "tones": {k: round(v, 3) for k, v in self.tones.items() if v >= 0.01},
            "intents": {k: round(v, 3) for k, v in self.intents.items() if v >= 0.01},
            "style": self.style,
            "formality": round(self.formality, 3),
            "urgency": round(self.urgency, 3),
            "assertiveness": round(self.assertiveness, 3),
            "emphasis": [{"word": e.word, "strength": round(e.strength, 3), "reason": e.reason} for e in self.emphasis],
            "cues": {k: v for k, v in self.cues.items() if v},
            "confidences": {k: round(v, 3) for k, v in self.confidences.items()},
            "certainty": round(self.certainty, 3),
        }


def tokenize(text: str) -> Tuple[str, ...]:
    """Lower-cased word tokens, with known multi-word cues joined by ``_``."""
    lowered = text.lower().replace("n't", " not").replace("n’t", " not")
    for phrase in _PHRASES:
        lowered = lowered.replace(phrase, phrase.replace(" ", "_"))
    return tuple(re.findall(r"[a-z][a-z'’_-]*|\d+", lowered))


def _squash(score: float) -> float:
    """Map an unbounded evidence score to [0, 1) with diminishing returns."""
    return 1.0 - math.exp(-max(0.0, score))


def _evidence_confidence(hits: float, tokens: int) -> float:
    """More cues → more trust; very short texts are inherently ambiguous."""
    if hits <= 0:
        return 0.15
    length = min(1.0, 0.5 + tokens / 16.0)
    return min(0.92, (0.3 + 0.22 * hits) * length + 0.1)


def _score_lexicon(tokens: Sequence[str], lexicon: Dict[str, Dict[str, float]]) -> Tuple[Dict[str, float], int]:
    scores = {label: 0.0 for label in lexicon}
    hits = 0
    for idx, token in enumerate(tokens):
        for label, words in lexicon.items():
            weight = words.get(token)
            if weight is None:
                continue
            hits += 1
            prev = tokens[idx - 1] if idx else ""
            weight *= _INTENSIFIERS.get(prev, 1.0) * _DOWNTONERS.get(prev, 1.0)
            if any(t in _NEGATORS for t in tokens[max(0, idx - 3):idx]):
                flipped = _NEGATION_FLIP.get(label)
                if flipped in scores:
                    scores[flipped] += weight * 0.5
            else:
                scores[label] += weight
    return scores, hits


def _lexical_share(tokens: Sequence[str], vocabulary: frozenset) -> float:
    return sum(1 for t in tokens if t in vocabulary) / max(1, len(tokens))


class ToneAnalyzer:
    """Multi-label tone weights from cue words, with negation, intensity and context."""

    name = "lexicon_tone"
    dimension = "tone"

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        scores, hits = _score_lexicon(ctx.tokens, _TONE_LEXICON)
        if ctx.is_exclamation:
            for label in ("joy", "alarm", "frustration"):
                scores[label] *= 1.25
        if ctx.is_question:
            scores["curiosity"] += 0.25
        # Sentences inherit a little colour from what was just said, so tone
        # varies per sentence without flipping abruptly inside one reply.
        for sentence in ctx.previous[-2:]:
            carried, _ = _score_lexicon(tokenize(sentence), _TONE_LEXICON)
            for label, value in carried.items():
                scores[label] += 0.2 * value
        # A distressed or urgent request calls for a matching register in the reply.
        user_tokens = tokenize(ctx.user_text)
        if user_tokens:
            scores["empathy"] += 2.5 * _lexical_share(user_tokens, _DISTRESS)
            scores["alarm"] += 1.2 * _lexical_share(user_tokens, _URGENT)
        weights = {label: round(_squash(value), 4) for label, value in scores.items()}
        return DimensionEstimate("tone", weights, _evidence_confidence(hits, len(ctx.tokens)))


class IntentAnalyzer:
    """Weights over conversational intents (what the sentence is *doing*)."""

    name = "rule_intent"
    dimension = "intent"

    _GREET = frozenset("hello hi greetings welcome morning evening afternoon".split())
    _BYE = frozenset("goodbye bye farewell goodnight later".split())
    _CONFIRM = frozenset("yes done certainly confirmed understood right affirmative acknowledged very_well".split())

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        tokens, text = ctx.tokens, ctx.text
        first = tokens[0] if tokens else ""
        scores = {intent: 0.0 for intent in INTENTS}
        scores["inform"] = 0.35
        if ctx.is_question:
            scores["ask"] += 1.4
        scores["explain"] += 4.0 * _lexical_share(tokens, _EXPLAIN) + (0.3 if len(tokens) > 18 else 0.0)
        if _STEP.search(text) or first in _IMPERATIVE:
            scores["instruct"] += 1.1
        scores["instruct"] += 0.5 * sum(1 for t in tokens if t in ("please", "must", "should", "need"))
        scores["warn"] += 1.2 * sum(1 for t in tokens if t in ("warning", "caution", "danger", "careful", "beware", "alert"))
        scores["apologise"] += 1.3 * sum(1 for t in tokens if t in ("sorry", "apologies", "apologize", "apologise", "regret"))
        if tokens[:3] and any(t in self._GREET for t in tokens[:3]):
            scores["greet"] += 1.2
        if any(t in self._BYE for t in tokens):
            scores["farewell"] += 1.2
        if first in self._CONFIRM and len(tokens) <= 8:
            scores["confirm"] += 1.0
        scores["joke"] += 1.0 * sum(1 for t in tokens if t in ("joke", "kidding", "haha", "what_could_go_wrong"))
        strongest = max(scores.values())
        evidence = sum(1 for v in scores.values() if v >= 0.9)
        weights = {k: round(_squash(v), 4) for k, v in scores.items()}
        return DimensionEstimate("intent", weights, _evidence_confidence(evidence if strongest >= 0.9 else 0, len(tokens)))


class FormalityAnalyzer:
    name = "lexical_formality"
    dimension = "formality"

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        casual = sum(1 for t in ctx.tokens if t in _CASUAL) + len(_CONTRACTIONS.findall(ctx.text)) * 0.5
        formal = sum(1 for t in ctx.tokens if t in _FORMAL)
        total = casual + formal
        value = 0.5 if total == 0 else 0.5 + 0.5 * (formal - casual) / (total + 1.0)
        return DimensionEstimate("formality", round(value, 4), _evidence_confidence(total, len(ctx.tokens)))


class UrgencyAnalyzer:
    """Urgency of the reply, raised by time-critical wording in the request it answers."""

    name = "lexical_urgency"
    dimension = "urgency"

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        own = sum(1 for t in ctx.tokens if t in _URGENT)
        caps = len(re.findall(r"\b[A-Z]{3,}\b", ctx.text))
        score = 0.55 * own + 0.4 * caps + (0.3 if ctx.is_exclamation and own else 0.0)
        user_tokens = tokenize(ctx.user_text)
        user_hits = sum(1 for t in user_tokens if t in _URGENT) + ctx.user_text.count("!") * 0.5
        score += 0.5 * min(2.0, user_hits)
        return DimensionEstimate("urgency", round(_squash(score), 4), _evidence_confidence(own + caps + user_hits, len(ctx.tokens)))


class AssertivenessAnalyzer:
    """How firmly the text commits to what it says (hedged ↔ assertive wording)."""

    name = "hedge_assertiveness"
    dimension = "assertiveness"

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        hedges = sum(1 for t in ctx.tokens if t in _HEDGES)
        firm = sum(1 for t in ctx.tokens if t in _ASSERTIVES)
        total = hedges + firm
        value = 0.5 if total == 0 else 0.5 + 0.5 * (firm - hedges) / (total + 0.5)
        return DimensionEstimate("assertiveness", round(value, 4), _evidence_confidence(total, len(ctx.tokens)))


class EmphasisAnalyzer:
    """Words that plausibly carry stress: marked emphasis, capitals, intensified or contrasted words, figures."""

    name = "rule_emphasis"
    dimension = "emphasis"
    max_targets = 4

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        text = ctx.text
        found: Dict[Tuple[int, int], EmphasisTarget] = {}

        def add(start: int, end: int, strength: float, reason: str) -> None:
            key = (start, end)
            if key not in found or found[key].strength < strength:
                found[key] = EmphasisTarget(text[start:end], start, end, strength, reason)

        for match in re.finditer(r"(\*\*|__|\*)(?=\S)([^*_\n]+?)(?<=\S)\1", text):
            add(match.start(2), match.end(2), 0.9, "marked")
        words = list(_WORD.finditer(text))
        for idx, match in enumerate(words):
            word = match.group()
            lowered = word.lower()
            prev = words[idx - 1].group().lower() if idx else ""
            if len(word) >= 3 and word.isupper() and word.isalpha():
                add(match.start(), match.end(), 0.8, "capitals")
            elif prev in _INTENSIFIERS and lowered not in _INTENSIFIERS:
                add(match.start(), match.end(), 0.55, "intensified")
            elif prev in ("not", "never", "only") and len(word) > 2:
                add(match.start(), match.end(), 0.5, "contrast")
            elif word[0].isdigit() and (len(word) > 1 or "%" in word):
                add(match.start(), match.end(), 0.35, "figure")
        ranked = sorted(found.values(), key=lambda e: -e.strength)[: self.max_targets]
        targets = tuple(sorted(ranked, key=lambda e: e.start))
        return DimensionEstimate("emphasis", targets, 0.8 if targets else 0.15)


class ProsodicCueAnalyzer:
    """Surface structure that shapes delivery: questions, lists, asides, trailing off."""

    name = "surface_cues"
    dimension = "cues"

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        text = ctx.text
        cues = {
            "question": ctx.is_question or text.rstrip().endswith("?"),
            "exclamation": ctx.is_exclamation or text.rstrip().endswith("!"),
            "list": text.count(",") >= 2 or bool(_STEP.search(text)),
            "parenthetical": bool(re.search(r"\([^)]{3,}\)|—[^—]{3,}—| - [^-]{3,} - ", text)),
            "trailing_off": text.rstrip().endswith(("...", "…")),
            "quoted": bool(re.search(r"[\"“][^\"”]{2,}[\"”]", text)),
        }
        return DimensionEstimate("cues", cues, 0.9)


class StyleAnalyzer:
    """Single best-fitting speaking style; these names match the voice-profile presets."""

    name = "rule_style"
    dimension = "style"

    def analyze(self, ctx: AnalysisContext) -> DimensionEstimate:
        tokens, text = ctx.tokens, ctx.text
        first = tokens[0] if tokens else ""
        user_tokens = tokenize(ctx.user_text)
        scores = {
            "explanatory": 5.0 * _lexical_share(tokens, _EXPLAIN) + (0.35 if len(tokens) > 20 else 0.0),
            "instructional": (1.0 if _STEP.search(text) or first in _IMPERATIVE else 0.0)
            + 0.3 * sum(1 for t in tokens if t in ("must", "should", "step", "please")),
            "casual": 3.0 * _lexical_share(tokens, _CASUAL) + 0.15 * len(_CONTRACTIONS.findall(text)),
            "urgent": 0.7 * sum(1 for t in tokens if t in _URGENT)
            + 0.5 * min(2, sum(1 for t in user_tokens if t in _URGENT))
            + (0.3 if text.rstrip().endswith("!") else 0.0),
            "reflective": 4.0 * _lexical_share(tokens, _REFLECT) + (0.4 if text.rstrip().endswith(("...", "…")) else 0.0),
            "empathetic": 0.8 * sum(1 for t in tokens if t in ("sorry", "understand", "understandable", "condolences"))
            + 3.0 * _lexical_share(user_tokens, _DISTRESS),
        }
        style, best = max(scores.items(), key=lambda kv: kv[1])
        if best < 0.45:
            return DimensionEstimate("style", "neutral", 0.3)
        runner_up = sorted(scores.values())[-2]
        margin = best - runner_up
        return DimensionEstimate("style", style, min(0.9, 0.35 + 0.3 * best + 0.3 * margin))


_DEFAULT_ANALYZERS = (
    ToneAnalyzer, IntentAnalyzer, StyleAnalyzer, FormalityAnalyzer,
    UrgencyAnalyzer, AssertivenessAnalyzer, EmphasisAnalyzer, ProsodicCueAnalyzer,
)


class EmotionAnalysisEngine:
    """Runs the enabled analyzers and fuses their outputs into one estimate."""

    def __init__(self, analyzers: Optional[Sequence[Analyzer]] = None):
        self._analyzers: Dict[str, Analyzer] = {}
        self._disabled: set = set()
        for analyzer in analyzers if analyzers is not None else [cls() for cls in _DEFAULT_ANALYZERS]:
            self.register(analyzer)

    # -- registry ---------------------------------------------------------
    def register(self, analyzer: Analyzer) -> None:
        """Add an analyzer (or replace the one with the same name)."""
        self._analyzers[analyzer.name] = analyzer

    def unregister(self, name: str) -> None:
        self._analyzers.pop(name, None)
        self._disabled.discard(name)

    def set_enabled(self, name: str, enabled: bool) -> None:
        if name not in self._analyzers:
            raise KeyError(name)
        (self._disabled.discard if enabled else self._disabled.add)(name)

    def analyzers(self) -> List[dict]:
        return [
            {"name": a.name, "dimension": a.dimension, "enabled": a.name not in self._disabled}
            for a in self._analyzers.values()
        ]

    # -- analysis ---------------------------------------------------------
    def analyze(
        self,
        text: str,
        *,
        user_text: Optional[str] = None,
        previous: Sequence[str] = (),
        is_question: Optional[bool] = None,
        is_exclamation: Optional[bool] = None,
    ) -> EmotionEstimate:
        stripped = text.rstrip()
        ctx = AnalysisContext(
            text=text,
            tokens=tokenize(text),
            user_text=user_text or "",
            previous=tuple(previous),
            is_question=stripped.endswith("?") if is_question is None else is_question,
            is_exclamation=stripped.endswith("!") if is_exclamation is None else is_exclamation,
        )
        by_dimension: Dict[str, List[DimensionEstimate]] = {}
        for analyzer in self._analyzers.values():
            if analyzer.name in self._disabled:
                continue
            result = analyzer.analyze(ctx)
            by_dimension.setdefault(result.dimension, []).append(result)

        fused = {dim: _fuse(results) for dim, results in by_dimension.items()}

        def value(dim: str, default: Any) -> Any:
            return fused[dim].value if dim in fused else default

        confidences = {dim: round(est.confidence, 4) for dim, est in fused.items()}
        graded = [confidences[d] for d in ("tone", "intent", "style", "urgency", "formality", "assertiveness") if d in confidences]
        return EmotionEstimate(
            tones=value("tone", {}),
            intents=value("intent", {}),
            style=value("style", "neutral"),
            formality=value("formality", 0.5),
            urgency=value("urgency", 0.0),
            assertiveness=value("assertiveness", 0.5),
            emphasis=tuple(value("emphasis", ())),
            cues=value("cues", {}),
            confidences=confidences,
            certainty=round(sum(graded) / len(graded), 4) if graded else 0.0,
        )


def _fuse(results: List[DimensionEstimate]) -> DimensionEstimate:
    """Combine several analyzers' estimates of one dimension, weighting by confidence."""
    if len(results) == 1:
        return results[0]
    total = sum(r.confidence for r in results) or 1.0
    first = results[0].value
    confidence = max(r.confidence for r in results)
    if isinstance(first, dict) and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in first.values()):
        keys = {k for r in results for k in r.value}
        merged = {k: sum(r.value.get(k, 0.0) * r.confidence for r in results) / total for k in keys}
        return DimensionEstimate(results[0].dimension, merged, confidence)
    if isinstance(first, (int, float)) and not isinstance(first, bool):
        return DimensionEstimate(results[0].dimension, sum(r.value * r.confidence for r in results) / total, confidence)
    return max(results, key=lambda r: r.confidence)
