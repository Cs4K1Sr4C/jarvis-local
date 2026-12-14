"""Text primitives shared by the embedder, the keyword index and the extractors.

Keeping one tokenizer/stemmer for all three matters: the hybrid ranker compares
lexical coverage with vector similarity, and they only agree on what a "term"
is if they are built from the same normalisation.
"""

import math
import re
from typing import List

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_SENTENCE_END = re.compile(r"(?<=[.!?])[\"')\]]*\s+(?=[\"'(\[]?[A-Z0-9])|\n+")

STOPWORDS = frozenset(
    """a an the and or but if then else of to in on at by for with from into over under about as is are was were be
    been being am do does did have has had having i me my mine we us our you your he him his she her it its they them
    their this that these those there here what which who whom when where why how can could should would will shall
    may might must not no so too very just also than up down out off again once s t ll re ve d m please ok okay yes
    yeah hi hello hey thanks thank""".split()
)


def estimate_tokens(text: str) -> int:
    """Cheap token estimate (~4 characters per token) used for budget packing.

    Budgets only need to be consistent, not exact; a real tokenizer would add a
    model-specific dependency for a few percent of accuracy.
    """
    return max(1, math.ceil(len(text) / 4)) if text else 0


def stem(word: str) -> str:
    """Very light suffix stripping so 'decided'/'decide' and 'meetings'/'meeting' collide."""
    if word.endswith("'s"):
        word = word[:-2]
    if len(word) > 3 and word.endswith("ies"):
        word = word[:-3] + "y"
    elif len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        word = word[:-1]
    for suffix in ("ing", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            word = word[: -len(suffix)]
            if len(word) > 3 and word[-1] == word[-2] and word[-1] not in "lse":
                word = word[:-1]
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def words(text: str) -> List[str]:
    """Lower-cased word tokens, punctuation dropped."""
    return _WORD.findall(text.lower())


def is_content_word(word: str) -> bool:
    """Stopwords and stray letters carry no signal; single digits do ("revision 3")."""
    return word not in STOPWORDS and (len(word) > 1 or word.isdigit())


def content_terms(text: str) -> List[str]:
    """Stemmed tokens with stopwords removed — the unit of lexical matching."""
    return [stem(w) for w in words(text) if is_content_word(w)]


def split_sentences(text: str) -> List[str]:
    """Split on sentence punctuation and newlines; never cuts inside a sentence."""
    return [s.strip() for s in _SENTENCE_END.split(text) if s and s.strip()]
