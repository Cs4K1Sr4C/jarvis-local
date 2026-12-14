"""Summarisers used by the compaction engine."""

import logging
import math
import re
from collections import Counter
from typing import Awaitable, Callable, List, Optional, Protocol, Sequence, Tuple

from jarvis_memory.extraction import NEGATION, _CONSTRAINT, _DECISION, _INSTRUCTION, _TASK
from jarvis_memory.text import content_terms, split_sentences

logger = logging.getLogger(__name__)

_SPEAKER = re.compile(r"^([A-Z][\w ]{0,24}):\s+")
_HAS_NUMBER = re.compile(r"\d")
_HAS_NAME = re.compile(r"(?<!^)(?<![.!?] )\b[A-Z][a-z]+")


class Summarizer(Protocol):
    async def summarize(self, texts: Sequence[str], *, instruction: str, must_keep: Sequence[str] = ()) -> str:
        """Condense ``texts``. ``must_keep`` lists statements that may not be lost."""
        ...


def _covered(item: str, summary_terms: set) -> bool:
    terms = set(content_terms(item))
    return not terms or len(terms & summary_terms) / len(terms) >= 0.6


class ExtractiveSummarizer:
    """Summarise by selecting whole sentences — no model required.

    Selecting instead of rewriting is the conservative choice for the default
    path: a sentence that is kept is kept verbatim, negations and numbers
    included, so the summary cannot assert something that was never said.
    """

    def __init__(self, max_chars: int = 700, ratio: float = 0.35):
        self._max_chars = max_chars
        self._ratio = ratio

    async def summarize(self, texts: Sequence[str], *, instruction: str = "", must_keep: Sequence[str] = ()) -> str:
        return self.summarize_sync(texts, must_keep=must_keep)

    def summarize_sync(self, texts: Sequence[str], *, must_keep: Sequence[str] = ()) -> str:
        sentences: List[Tuple[str, str]] = []  # (speaker, sentence)
        for text in texts:
            m = _SPEAKER.match(text)
            speaker, body = (m.group(1), text[m.end():]) if m else ("", text)
            sentences.extend((speaker, s) for s in split_sentences(body))
        if not sentences:
            return ""
        total_chars = sum(len(s) for _, s in sentences)
        budget = min(self._max_chars, max(int(total_chars * self._ratio), 1))
        if total_chars <= budget:
            return self._render(sentences, range(len(sentences)))

        term_sets = [set(content_terms(s)) for _, s in sentences]
        df = Counter(t for terms in term_sets for t in terms)
        n = len(sentences)
        keep_terms = [set(content_terms(k)) for k in must_keep]
        scores = []
        for i, ((_, sentence), terms) in enumerate(zip(sentences, term_sets)):
            if not terms:
                scores.append(0.0)
                continue
            score = sum(math.log(1.0 + n / df[t]) for t in terms) / math.sqrt(len(terms))
            bonus = 1.0
            if _DECISION.search(sentence) or _CONSTRAINT.search(sentence) or _TASK.search(sentence) \
                    or _INSTRUCTION.search(sentence):
                bonus += 0.5
            if _HAS_NUMBER.search(sentence):
                bonus += 0.2
            if _HAS_NAME.search(sentence):
                bonus += 0.1
            if NEGATION.search(sentence):
                bonus += 0.1
            if any(k and len(k & terms) / len(k) >= 0.8 for k in keep_terms):
                bonus += 1.0
            if sentence.endswith("?") or len(terms) < 3:
                bonus -= 0.4  # questions and pleasantries rarely carry state
            bonus += 0.1 * i / n  # later statements tend to supersede earlier ones
            scores.append(score * max(bonus, 0.1))

        chosen: List[int] = []
        used = 0
        for i in sorted(range(n), key=lambda i: -scores[i]):
            length = len(sentences[i][1])
            if scores[i] <= 0 or (chosen and used + length > budget):
                continue
            if any(_jaccard(term_sets[i], term_sets[j]) >= 0.8 for j in chosen):
                continue  # near-verbatim repetition adds nothing
            chosen.append(i)
            used += length
        return self._render(sentences, sorted(chosen))

    @staticmethod
    def _render(sentences: List[Tuple[str, str]], indexes) -> str:
        lines: List[str] = []
        last_speaker: Optional[str] = None
        for i in indexes:
            speaker, sentence = sentences[i]
            if speaker and speaker == last_speaker:
                lines[-1] += " " + sentence
            else:
                lines.append(f"{speaker}: {sentence}" if speaker else sentence)
            last_speaker = speaker or None
        return "\n".join(lines)


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a and b else 0.0


class LLMSummarizer:
    """Abstractive summaries from a model, with guard rails.

    The model's output is used only if it is non-empty and actually shorter
    than its input; otherwise the extractive summariser takes over. Any
    ``must_keep`` statement the model dropped is appended verbatim, so a lossy
    or hallucinating model cannot silently erase a constraint.
    """

    def __init__(
        self,
        complete: Callable[[str], Awaitable[str]],
        *,
        fallback: Optional[ExtractiveSummarizer] = None,
    ):
        self._complete = complete
        self._fallback = fallback or ExtractiveSummarizer()

    async def summarize(self, texts: Sequence[str], *, instruction: str, must_keep: Sequence[str] = ()) -> str:
        source = "\n".join(texts)
        prompt = f"{instruction}\n\n---\n{source}\n---\n\nSummary:"
        try:
            summary = (await self._complete(prompt) or "").strip()
        except Exception as exc:  # the model being down must not block compaction
            logger.warning("LLM summariser failed (%s); using extractive fallback", exc)
            summary = ""
        if not summary or len(summary) >= len(source):
            return await self._fallback.summarize(texts, instruction=instruction, must_keep=must_keep)
        summary_terms = set(content_terms(summary))
        missing = [item for item in must_keep if not _covered(item, summary_terms)]
        if missing:
            summary += "\nKey points:\n" + "\n".join(f"- {item}" for item in missing)
        return summary
