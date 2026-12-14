import random
import re

import pytest

from jarvis_speech.chunking import (
    SpeechChunker,
    chunk_text,
    estimate_tokens,
    handle_sentence_endings,
    normalize_for_speech,
)


def texts(chunks):
    return [c.display_text for c in chunks]


def stream(text, step=1, **options):
    chunker = SpeechChunker(**options)
    out = []
    for i in range(0, len(text), step):
        out += chunker.feed(text[i:i + step])
    return out + chunker.flush()


SEGMENTATION_CASES = [
    ("Hello there, sir. All systems are nominal.", ["Hello there, sir.", "All systems are nominal."]),
    ("The value of pi is 3.14 today! Is that acceptable?", ["The value of pi is 3.14 today!", "Is that acceptable?"]),
    ("Dr. Banner arrived at 10:30 a.m. on Monday. Then Mr. Stark left.",
     ["Dr. Banner arrived at 10:30 a.m. on Monday.", "Then Mr. Stark left."]),
    ("We met at 10 p.m. The night was young.", ["We met at 10 p.m.", "The night was young."]),
    ("He works for the U.S. government now. It suits him.", ["He works for the U.S. government now.", "It suits him."]),
    ("J. A. R. V. I. S. is online. Shall we begin?", ["J. A. R. V. I. S. is online.", "Shall we begin?"]),
    ("Visit https://example.com/a?b=1 for v1.2.3 of file.py today. Then restart.",
     ["Visit https://example.com/a?b=1 for v1.2.3 of file.py today.", "Then restart."]),
    ("Well... I suppose so. Proceed, then.", ["Well... I suppose so.", "Proceed, then."]),
    ("I was thinking... Never mind that now.", ["I was thinking...", "Never mind that now."]),
    ('He said "Stop. Do not move." and smiled. Then he left.', ['He said "Stop. Do not move." and smiled.', "Then he left."]),
    ('She asked, "Are you sure?" I nodded slowly.', ['She asked, "Are you sure?"', "I nodded slowly."]),
    ("The file (see notes. They are long.) is ready now. Open it.",
     ["The file (see notes. They are long.) is ready now.", "Open it."]),
    ("Run `os.path.join(a. b)` carefully now. Done.", ["Run `os.path.join(a. b)` carefully now.", "Done."]),
    ("Really?! That is astonishing!! Tell me more.", ["Really?! That is astonishing!!", "Tell me more."]),
    ("It costs approx. five dollars, e.g. at the shop. Cheap enough.",
     ["It costs approx. five dollars, e.g. at the shop.", "Cheap enough."]),
    ("First paragraph ends here.\n\nSecond paragraph starts here.",
     ["First paragraph ends here.", "Second paragraph starts here."]),
    ("Here is the list for today:\n1. Calibrate the sensors.\n2. Restart the reactor core.",
     ["Here is the list for today:", "1. Calibrate the sensors.", "2. Restart the reactor core."]),
    ("- first bullet item here\n- second bullet item here", ["- first bullet item here", "- second bullet item here"]),
]


@pytest.mark.parametrize("text,expected", SEGMENTATION_CASES)
def test_segmentation(text, expected):
    assert texts(chunk_text(text)) == expected


@pytest.mark.parametrize("text,_", SEGMENTATION_CASES)
@pytest.mark.parametrize("step", [1, 3, 7])
def test_streaming_matches_whole_text(text, _, step):
    assert stream(text, step) == chunk_text(text)


def test_short_fragments_merge_forward():
    assert texts(chunk_text("Yes. No. Certainly not today, sir.")) == ["Yes. No. Certainly not today, sir."]
    assert texts(chunk_text("Yes.")) == ["Yes."]


LONG = ("Sir, the reactor output has been climbing steadily over the last several minutes, and although the "
        "containment field is holding for now, I would strongly recommend reducing power before the coolant "
        "temperature exceeds the safe threshold. Shall I proceed?")


def test_first_chunk_is_emitted_early_at_a_clause_boundary():
    chunker = SpeechChunker(first_chunk_max_chars=90)
    emitted_at = None
    for position, char in enumerate(LONG):
        if chunker.feed(char):
            emitted_at = position
            break
    # Emitted as soon as the sentence is known to exceed the first-chunk budget,
    # far before the sentence's own end (index of the first full stop).
    assert emitted_at is not None and emitted_at <= 92 < LONG.index(".")
    first = chunk_text(LONG)[0]
    assert first.boundary == "clause" and first.is_first
    assert first.display_text.endswith("minutes,") and len(first.display_text) <= 90
    assert first.pause_after_ms < chunk_text("One sentence here. And another one.")[0].pause_after_ms


def test_long_sentence_splits_at_clauses_within_limit():
    chunks = chunk_text(LONG, max_chunk_chars=100, first_chunk_max_chars=100)
    assert all(len(c.display_text) <= 100 for c in chunks) and len(chunks) >= 4
    assert all(c.boundary in ("clause", "sentence", "final") for c in chunks)


def test_never_splits_inside_a_word():
    text = " ".join(["supercalifragilistic"] * 30) + " antidisestablishmentarianism" * 2
    words = set(text.split())
    chunks = chunk_text(text, max_chunk_chars=50, first_chunk_max_chars=30, min_chunk_chars=5)
    assert len(chunks) > 5
    assert all(c.boundary in ("forced", "final") for c in chunks)
    for chunk in chunks:
        assert set(chunk.display_text.split()) <= words
    giant = "x" * 500
    assert texts(chunk_text(f"{giant} tail", max_chunk_chars=50)) == [giant, "tail"]


def test_token_limit_bounds_chunk_size():
    chunks = chunk_text(LONG, max_chunk_tokens=15)
    assert all(c.est_tokens <= 15 for c in chunks)
    assert estimate_tokens("") == 0 and estimate_tokens("abcd") == 1 and estimate_tokens("abcde") == 2


def test_display_text_reconstructs_input_modulo_whitespace():
    rng = random.Random(7)
    pieces = ["Hello, sir.", "Dr. Who is at 3.5 percent!", "Why?", "A (b. c) d...", "x, y; z: w — v and u because t",
              "\n\n", "\n- item", "`code. here`", "No", "e.g. this", "U.S. He left", '"Quote. More." ok', "word " * 40]
    for _ in range(200):
        text = " ".join(rng.choice(pieces) for _ in range(rng.randint(1, 12)))
        options = {"max_chunk_chars": rng.choice([40, 120, 240]), "first_chunk_max_chars": rng.choice([30, 90])}
        whole = chunk_text(text, **options)
        assert "".join(c.display_text for c in whole).replace(" ", "").replace("\n", "") == re.sub(r"\s+", "", text)
        assert stream(text, rng.choice([1, 2, 5, 11]), **options) == whole
        assert [c.index for c in whole] == list(range(len(whole)))


def test_chunk_metadata():
    chunks = chunk_text("Is the suit ready? It is!\n\nGood. Deploy it now, please.", utterance_id="utt_1")
    assert [c.utterance_id for c in chunks] == ["utt_1"] * len(chunks)
    question, exclaim = chunks[0], chunks[1]
    assert question.is_question and question.terminator == "?" and question.is_first and not question.is_final
    assert exclaim.is_exclamation and exclaim.paragraph_end and exclaim.pause_after_ms > question.pause_after_ms
    assert chunks[-1].is_final and chunks[-1].boundary == "final" and chunks[-1].pause_after_ms == 0
    assert chunks[1].context_before == chunks[0].speech_text
    assert [c.is_final for c in chunks].count(True) == 1


def test_reset_discards_buffer_and_restarts_indices():
    chunker = SpeechChunker()
    chunker.feed("Unfinished business")
    chunker.reset("next")
    assert chunker.pending_text == "" and chunker.flush() == []
    chunk = (chunker.feed("A complete sentence here. ") + chunker.flush())[0]
    assert chunk.index == 0 and chunk.utterance_id == "next"


def test_speech_text_has_no_markup():
    chunk = chunk_text("**Warning:** the `core` is *very* hot, see [the manual](https://x.io/doc) now.")[0]
    assert chunk.speech_text == "Warning: the core is very hot, see the manual now."
    assert "**" in chunk.display_text
    assert normalize_for_speech("# Heading\n- one\n* two\n> quote") == "Heading one two quote"
    assert normalize_for_speech("see https://example.com/path?q=1 ok") == "see example.com ok"
    assert normalize_for_speech("snake_case_name stays") == "snake_case_name stays"


def test_fenced_code_is_displayed_but_not_spoken():
    text = "Here is the code you asked for:\n```python\nprint('a. b')\nx = 1\n```\nThat should do it, sir."
    chunks = chunk_text(text)
    spoken = " ".join(c.speech_text for c in chunks if c.speech_text)
    assert "print" not in spoken and "x = 1" not in spoken
    assert "Here is the code you asked for:" in spoken and "That should do it, sir." in spoken
    assert "print('a. b')" in "\n".join(c.display_text for c in chunks)
    assert stream(text, 1) == chunks


# -- legacy splitter ---------------------------------------------------------

def _original_handle_sentence_endings(buf):
    """Verbatim copy of the pre-refactor jarvis_llm implementation (the parity oracle)."""
    TERMINATORS = {".", "!", "?"}
    CLOSERS = {'"', "'", ")", "]", "}"}
    ABBREV_SUFFIXES = ("mr.", "mrs.", "ms.", "dr.", "jr.", "sr.", "e.g.", "i.e.", "vs.", "etc.", "approx.")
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
            lower = sentence.lower()
            if lower.endswith(ABBREV_SUFFIXES):
                return None, buf
            remaining = buf[j:].lstrip()
            return sentence, remaining
        i += 1
    return None, buf


def test_splitter_matches_the_original_except_where_the_original_stalled():
    cases = ["", "Hello", "Hello. World", "Pi is 3.14 ok. Next", "Wait... what? Yes", "Hi Mr. Smith. Bye",
             'He said "go." Then left', "Ends with etc. And more. Tail", "A! B? C.", "(Done.) Next", "No end here 3.",
             "..", "x.y", "e.g. this. that"]
    rng = random.Random(3)
    alphabet = "ab .!?\"')3Mr"
    cases += ["".join(rng.choice(alphabet) for _ in range(rng.randint(0, 25))) for _ in range(500)]
    abbreviations = ("mr.", "mrs.", "ms.", "dr.", "jr.", "sr.", "e.g.", "i.e.", "vs.", "etc.", "approx.")
    for case in cases:
        old, new = _original_handle_sentence_endings(case), handle_sentence_endings(case)
        if old != new:
            # The only permitted difference: the original gave up at an abbreviation
            # (and, being called again with the same prefix, never recovered).
            assert old == (None, case), case
            assert any(a in new[0].lower() for a in abbreviations), case
    assert handle_sentence_endings("Hi Mr. Smith. Bye") == ("Hi Mr. Smith.", "Bye")
    assert handle_sentence_endings("Ask Dr.") == (None, "Ask Dr.")

