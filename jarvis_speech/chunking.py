"""Streaming segmentation of LLM output into speakable chunks.

The chunker turns a stream of token deltas into :class:`SpeechChunk` objects
that a TTS engine can synthesise one at a time. Two properties drive the
design:

* **Prefix determinism.** Every decision is a function of the text seen so far
  and is only taken once enough look-ahead exists to make it final. Feeding a
  response one character at a time therefore yields exactly the same chunks as
  feeding it in one piece — the segmentation cannot depend on how the model
  happened to batch its tokens.
* **Semantic units stay whole.** Boundaries are sentence ends first, clause
  boundaries when a sentence is too long (or when the *first* sentence would
  delay the first audio), and a word boundary only as the last resort. A word
  is never cut.

``handle_sentence_endings`` is the original splitter from ``jarvis_llm``; it is
kept verbatim for callers that still import it.
"""

import re
from dataclasses import dataclass
from typing import List, Optional

# ---------------------------------------------------------------------------
# Sentence splitter used by the legacy ``chat_with_jarvis`` generator
# ---------------------------------------------------------------------------

TERMINATORS = {".", "!", "?"}
CLOSERS = {'"', "'", ")", "]", "}"}

ABBREV_SUFFIXES = (
    "mr.", "mrs.", "ms.", "dr.", "jr.", "sr.", "e.g.", "i.e.", "vs.", "etc.", "approx.",
)


def handle_sentence_endings(buf: str):
    """Return ``(sentence, remaining)`` for the first complete sentence in ``buf``.

    Decimals, ellipses and common abbreviations do not end a sentence. The
    original implementation returned ``(None, buf)`` as soon as it met an
    abbreviation, which stalled the stream for good (the abbreviation is found
    again on every later call); scanning now continues past it.
    """
    if not buf:
        return None, buf

    n = len(buf)
    i = 0

    while i < n:
        ch = buf[i]

        if ch in TERMINATORS:
            if ch == "." and i > 0 and i + 1 < n and buf[i - 1].isdigit() and buf[i + 1].isdigit():
                i += 1
                continue

            if ch == "." and i + 1 < n and buf[i + 1] == ".":
                k = i + 2
                while k < n and buf[k] == ".":
                    k += 1
                i = k
                continue

            j = i + 1
            while j < n and buf[j] in CLOSERS:
                j += 1

            sentence = buf[:j].strip()

            if sentence.lower().endswith(ABBREV_SUFFIXES):
                i = j  # not a sentence end: keep scanning
                continue

            remaining = buf[j:].lstrip()
            return sentence, remaining

        i += 1

    return None, buf


# ---------------------------------------------------------------------------
# Speech normalisation
# ---------------------------------------------------------------------------

_FENCE = "```"
_LINK = re.compile(r"\[([^\]]+)\]\((?:[^)]+)\)")
_URL = re.compile(r"\bhttps?://([^\s/)>\]]+)[^\s)>\]]*")
_BOLD = re.compile(r"(\*\*|__)(?=\S)(.+?)(?<=\S)\1")
_EMPH = re.compile(r"(?<![\w*])\*(?=\S)([^*\n]+?)(?<=\S)\*(?![\w*])")
_UNDER = re.compile(r"(?<!\w)_(?=\S)([^_\n]+?)(?<=\S)_(?!\w)")
_LINE_PREFIX = re.compile(r"(?m)^[ \t]*(?:#{1,6}[ \t]+|>[ \t]?|[-*•+][ \t]+)")
_TABLE_RULE = re.compile(r"(?m)^[ \t]*\|?[ \t:|-]{3,}\|?[ \t]*$")


def normalize_for_speech(text: str, *, in_fence: bool = False) -> str:
    """Strip markup that should not be read aloud.

    Fenced code is dropped entirely (reading source code aloud is noise),
    inline code keeps its content, emphasis markers/bullets/headings vanish,
    links speak their label and bare URLs speak only their host.
    ``in_fence`` says whether ``text`` starts inside an open code fence.
    """
    parts = text.split(_FENCE)
    spoken = [part for index, part in enumerate(parts) if (index % 2 == 1) == in_fence]
    out = " ".join(spoken)
    out = _LINK.sub(r"\1", out)
    out = _URL.sub(r"\1", out)
    out = _TABLE_RULE.sub(" ", out)
    out = _LINE_PREFIX.sub("", out)
    out = _BOLD.sub(r"\2", out)
    out = _EMPH.sub(r"\1", out)
    out = _UNDER.sub(r"\1", out)
    out = out.replace("`", "").replace("|", ", ").replace("*", "")
    out = re.sub(r"\s+", " ", out).strip()
    return re.sub(r"^[,;:\s]+|(?<=[,;:])[,;:\s]+$", "", out).strip()


def estimate_tokens(text: str) -> int:
    """Rough token count (≈4 characters per token for English prose).

    An estimate, not a tokenizer: it exists so chunk sizes can be bounded in
    the unit TTS and LLM budgets are expressed in without loading a vocabulary.
    """
    return (len(text) + 3) // 4 if text else 0


# ---------------------------------------------------------------------------
# Chunk model
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpeechChunk:
    index: int
    utterance_id: str
    display_text: str  # exactly what the model wrote (trimmed) — show this
    speech_text: str  # markup-free text — synthesise this (may be empty)
    boundary: str  # sentence | clause | forced | final
    terminator: str = ""
    is_question: bool = False
    is_exclamation: bool = False
    is_first: bool = False
    is_final: bool = False
    paragraph_end: bool = False
    pause_after_ms: int = 0
    context_before: str = ""
    est_tokens: int = 0

    def to_dict(self) -> dict:
        return dict(self.__dict__)


# Suggested silence after a chunk; the prosody planner scales these.
PAUSE_MS = {"paragraph": 420, "ellipsis": 320, "question": 260, "sentence": 220, "clause": 90, "forced": 0, "final": 0}

_TERMS = ".!?…"
_CLOSERS = "\"')]}”’*_`"
_OPENERS = "([{"
_CLOSE_BRACKETS = ")]}"

# Never end a sentence: the next word belongs to the same phrase.
_TITLE_ABBREVS = frozenset(
    "mr mrs ms dr prof st mt gen col lt sgt capt cmdr rev hon vs e.g i.e cf approx no fig vol viz est".split()
)
# May or may not end a sentence; decided by what follows.
_AMBIGUOUS_ABBREVS = frozenset("etc jr sr inc ltd co corp a.m p.m am pm dept min max sec hr ft".split())
_ACRONYM = re.compile(r"^(?:[A-Za-z]\.)+[A-Za-z]$")
_SENTENCE_STARTERS = frozenset(
    "the it he she we i they this that these those there then but and so however sir you a an in on if "
    "when what why how my our your its his her their please now meanwhile also yes no well shall".split()
)
_CONJUNCTIONS = (
    "and", "but", "or", "because", "which", "while", "although", "though", "so", "then",
    "whereas", "unless", "since", "that", "when", "where", "if", "before", "after", "until",
)
_CONJ_RE = re.compile(r"\s(?=(?:%s)\s)" % "|".join(_CONJUNCTIONS))

_WAIT = object()


class _Nesting:
    """Tracks whether the scan position is inside brackets, quotes or code."""

    __slots__ = ("depth", "quote", "code")

    def __init__(self, code: bool = False):
        self.depth = 0
        self.quote = False
        self.code = code

    def copy(self) -> "_Nesting":
        other = _Nesting(self.code)
        other.depth, other.quote = self.depth, self.quote
        return other

    def feed(self, ch: str, prev: str) -> None:
        if ch == "`":
            self.code = not self.code
        elif self.code:
            return
        elif ch in _OPENERS:
            if prev not in ":;=":  # ":(" is an emoticon, not an opening bracket
                self.depth += 1
        elif ch in _CLOSE_BRACKETS:
            self.depth = max(0, self.depth - 1)
        elif ch == '"':
            self.quote = not self.quote
        elif ch == "“":
            self.quote = True
        elif ch == "”":
            self.quote = False

    @property
    def inside(self) -> bool:
        return self.code or self.quote or self.depth > 0


@dataclass
class _Cut:
    end: int  # chunk is buf[:end]
    rest: int  # remainder starts at buf[rest:]
    boundary: str
    terminator: str = ""
    paragraph: bool = False


class SpeechChunker:
    """Incremental, prefix-deterministic chunker. Not thread-safe; one per stream."""

    def __init__(
        self,
        *,
        min_chunk_chars: int = 12,
        max_chunk_chars: int = 240,
        first_chunk_max_chars: int = 90,
        max_chunk_tokens: Optional[int] = None,
        utterance_id: str = "",
        context_chars: int = 60,
    ):
        if max_chunk_tokens:
            max_chunk_chars = min(max_chunk_chars, max_chunk_tokens * 4)
        self.min_chunk_chars = max(1, min(min_chunk_chars, max_chunk_chars // 2))
        self.max_chunk_chars = max_chunk_chars
        self.first_chunk_max_chars = max(self.min_chunk_chars * 2, min(first_chunk_max_chars, max_chunk_chars))
        self._context_chars = context_chars
        self.reset(utterance_id)

    def reset(self, utterance_id: str = "") -> None:
        """Start a new utterance, discarding any buffered text."""
        self.utterance_id = utterance_id
        self._buf = ""
        self._index = 0
        self._in_fence = False
        self._context = ""

    @property
    def pending_text(self) -> str:
        """Text received but not yet emitted as a chunk."""
        return self._buf

    def feed(self, delta: str) -> List[SpeechChunk]:
        """Add streamed text; return the chunks that are now final."""
        if not delta:
            return []
        self._buf += delta
        return self._drain(eof=False)

    def flush(self) -> List[SpeechChunk]:
        """End of stream: emit everything still buffered. The last chunk is ``is_final``."""
        chunks = self._drain(eof=True)
        if chunks:
            last = chunks[-1]
            chunks[-1] = SpeechChunk(**{**last.__dict__, "is_final": True, "boundary": "final", "pause_after_ms": 0})
        return chunks

    # -- internals --------------------------------------------------------
    def _drain(self, eof: bool) -> List[SpeechChunk]:
        out: List[SpeechChunk] = []
        while True:
            self._buf = self._buf.lstrip()
            if not self._buf:
                break
            limit = self.first_chunk_max_chars if self._index == 0 else self.max_chunk_chars
            cut = self._scan(self._buf, eof, limit)
            if cut is _WAIT:
                break
            out.append(self._emit(cut))
        return out

    def _emit(self, cut: _Cut) -> SpeechChunk:
        display = self._buf[: cut.end].strip()
        self._buf = self._buf[cut.rest:]
        speech = normalize_for_speech(display, in_fence=self._in_fence)
        if display.count(_FENCE) % 2 == 1:
            self._in_fence = not self._in_fence
        term = cut.terminator
        if cut.paragraph:
            pause = PAUSE_MS["paragraph"]
        elif cut.boundary != "sentence":
            pause = PAUSE_MS[cut.boundary]
        elif "…" in term or term.startswith(".."):
            pause = PAUSE_MS["ellipsis"]
        elif "?" in term:
            pause = PAUSE_MS["question"]
        else:
            pause = PAUSE_MS["sentence"]
        chunk = SpeechChunk(
            index=self._index,
            utterance_id=self.utterance_id,
            display_text=display,
            speech_text=speech,
            boundary=cut.boundary,
            terminator=term,
            is_question="?" in term,
            is_exclamation="!" in term,
            is_first=self._index == 0,
            paragraph_end=cut.paragraph,
            pause_after_ms=pause,
            context_before=self._context,
            est_tokens=estimate_tokens(speech),
        )
        self._index += 1
        if speech:
            self._context = speech[-self._context_chars:]
        return chunk

    def _scan(self, buf: str, eof: bool, limit: int):
        """Find the next cut in ``buf`` or return ``_WAIT`` if more text is needed."""
        n = len(buf)
        nest = _Nesting(self._in_fence)
        i = 0
        while i < n and i <= limit:
            ch = buf[i]
            prev = buf[i - 1] if i else ""
            if ch == "\n" and not nest.inside:
                cut = self._line_break(buf, i, eof)
                if cut is _WAIT:
                    return _WAIT
                if cut is not None:
                    return cut
            elif ch in _TERMS and not nest.code:
                result = self._terminator(buf, i, eof, nest)
                if result is _WAIT:
                    return _WAIT
                if isinstance(result, _Cut):
                    return result
                # Not a boundary: skip the rest of the terminator run.
                for k in range(i, result):
                    nest.feed(buf[k], buf[k - 1] if k else "")
                i = result
                continue
            nest.feed(ch, prev)
            i += 1

        if n > limit:
            return self._length_split(buf, limit, eof)
        if eof:
            return _Cut(n, n, "final", _trailing_terminator(buf))
        return _WAIT

    def _line_break(self, buf: str, i: int, eof: bool):
        m = i
        while m < len(buf) and buf[m].isspace():
            m += 1
        if m == len(buf) and not eof:
            return _WAIT
        paragraph = buf.count("\n", i, m) >= 2
        if len(buf[:i].strip()) < self.min_chunk_chars and m < len(buf) and not paragraph:
            return None  # too short to stand alone: merge with the next line
        return _Cut(i, m, "sentence", _trailing_terminator(buf[:i]), paragraph)

    def _terminator(self, buf: str, i: int, eof: bool, nest: _Nesting):
        """Evaluate the terminator run at ``i``.

        Returns a ``_Cut``, ``_WAIT``, or the index to resume scanning from
        when the run does not end a sentence.
        """
        n = len(buf)
        k = i
        while k < n and buf[k] in _TERMS:
            k += 1
        if k == n and not eof:
            return _WAIT
        run = buf[i:k]

        j = k
        after = nest.copy()
        while j < n and buf[j] in _CLOSERS:
            after.feed(buf[j], buf[j - 1])
            j += 1
        if j == n and not eof:
            return _WAIT
        if j < n and not buf[j].isspace():
            return k  # "example.com", "3.14", "v1.2", "?q=…"
        if after.inside:
            return k  # sentence end inside an open quote/bracket: keep the unit whole

        m = j
        while m < n and buf[m].isspace():
            m += 1
        if m == n and not eof:
            return _WAIT
        nxt = buf[m] if m < n else ""
        paragraph = buf.count("\n", j, m) >= 2
        newline = "\n" in buf[j:m]

        if nxt and not newline:
            if "…" in run or run.startswith(".."):
                if not nxt.isupper():
                    return k  # trailing-off mid sentence
            elif run == ".":
                verdict = self._period_continues(buf, i, m, eof)
                if verdict is _WAIT:
                    return _WAIT
                if verdict:
                    return k
        if nxt and not paragraph and len(buf[:j].strip()) < self.min_chunk_chars:
            return k  # fragment: merge with the following sentence
        return _Cut(j, m, "sentence", run, paragraph)

    def _period_continues(self, buf: str, i: int, m: int, eof: bool):
        """True if the period at ``i`` does *not* end the sentence (text continues at ``m``)."""
        start = i
        while start > 0 and not buf[start - 1].isspace() and buf[start - 1] not in "([{\"“":
            start -= 1
        word = buf[start:i]
        lowered = word.lower()
        nxt = buf[m]

        if word.isdigit() and not buf[:start].rpartition("\n")[2].strip():
            return True  # "1. First item" at the start of a line
        if lowered in _TITLE_ABBREVS:
            return True
        if len(word) == 1 and word.isupper():
            # An initial: "J. A. R. V. I. S.", "Tony E. Stark". A lone "I" is
            # the pronoun unless it sits in a run of initials.
            if word != "I" or re.search(r"(?:^|\s)[A-Z]\.\s+$", buf[:start]):
                return True
        if lowered in _AMBIGUOUS_ABBREVS or _ACRONYM.match(word):
            end = m
            while end < len(buf) and (buf[end].isalnum() or buf[end] in "'’"):
                end += 1
            if end == len(buf) and not eof:
                return _WAIT
            return not (nxt.isupper() and buf[m:end].lower() in _SENTENCE_STARTERS)
        return nxt.islower()

    def _length_split(self, buf: str, limit: int, eof: bool):
        """No sentence end within ``limit``: cut at the best clause, else word, boundary."""
        window = buf[: limit + 1]
        lo = self.min_chunk_chars
        nest = _Nesting(self._in_fence)
        inside = []
        for idx, ch in enumerate(window):
            nest.feed(ch, window[idx - 1] if idx else "")
            inside.append(nest.inside)

        def punct(allow_nested: bool) -> Optional[int]:
            for p in range(min(limit, len(window) - 1), lo - 1, -1):
                ch = window[p - 1]
                if inside[p - 1] and not allow_nested:
                    continue
                if ch in "—–" or (ch == "-" and p >= 2 and window[p - 2].isspace() and window[p].isspace()):
                    return p
                if ch in ",;:" and window[p].isspace():
                    return p
            return None

        end = punct(False)
        boundary = "clause"
        if end is None:
            spots = [mt.start() for mt in _CONJ_RE.finditer(window) if lo <= mt.start() <= limit and not inside[mt.start()]]
            end = spots[-1] if spots else punct(True)
        if end is None:
            boundary = "forced"
            spaces = [p for p in range(1, len(window)) if window[p].isspace()]
            if spaces:
                end = spaces[-1]
            else:
                # One enormous token: wait for it to finish rather than cut it.
                match = re.search(r"\s", buf[limit:])
                if match is None:
                    return _Cut(len(buf), len(buf), "final") if eof else _WAIT
                end = limit + match.start()
        rest = end
        while rest < len(buf) and buf[rest].isspace():
            rest += 1
        return _Cut(end, rest, boundary)


def _trailing_terminator(text: str) -> str:
    match = re.search(r"([.!?…]+)[\"')\]}”’*_`]*\s*$", text)
    return match.group(1) if match else ""


def chunk_text(text: str, **options) -> List[SpeechChunk]:
    """Chunk a complete string (convenience wrapper around :class:`SpeechChunker`)."""
    chunker = SpeechChunker(**options)
    return chunker.feed(text) + chunker.flush()
