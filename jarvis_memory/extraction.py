"""Rule-based extraction of the things compaction must never lose.

Decisions, constraints, standing instructions, open tasks, dated facts,
entities and relations are lifted out of messages *at write time* and stored
as their own entries. A later summary can then be as terse as it likes: the
exact wording of "never deploy on Fridays" lives on independently of it.

Rules are tuned for precision over recall. A missed fact is still covered by
summaries and retrieval; a wrongly pinned "constraint" would be injected into
every future prompt.
"""

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple

from jarvis_memory.text import split_sentences

_INSTRUCTION = re.compile(
    r"\b(call me|address me as|from now on|please always|always (?:answer|respond|reply|use|speak|call)|"
    r"never (?:answer|respond|reply|use|say|call)|stop (?:calling|saying|using)|"
    r"(?:speak|respond|answer|reply) (?:to me )?in)\b", re.I)
_TASK = re.compile(
    r"\b(remind me|i need to|i have to|i've got to|i still need to|todo|to-do|don't forget|do not forget|"
    r"we (?:still )?need to|remember to|follow up)\b", re.I)
_DECISION = re.compile(
    r"\b(we(?:'ve| have)? decided|i(?:'ve| have)? decided|let'?s (?:go with|use|stick with)|"
    r"we(?:'ll| will) (?:use|go with|stick with)|i(?:'ll| will) go with|going with|we agreed|agreed to|"
    r"settled on|we chose|decision:)", re.I)
_CONSTRAINT = re.compile(
    r"\b(must not|must|never|always|do not|don't|cannot|can't|no more than|at most|at least|should not|"
    r"shouldn't|allergic|budget|deadline|limited to|not allowed|only use|avoid|make sure)\b", re.I)
_FACT = re.compile(
    r"\b(my name is|i am an?|i'm an?|i live in|i work (?:at|for|as)|i prefer|i like|i love|i hate|i dislike|"
    r"i don't like|my favou?rite|my [a-z]+(?: [a-z]+)? is|i use|i was born|remember that)\b", re.I)
_PREFERENCE = re.compile(
    r"\b(i prefer|i (?:really )?(?:like|love|hate|dislike)|i (?:don't|do not) like|my favou?rite)\b", re.I)
_RESOLUTION = re.compile(
    r"\b(done|finished|completed|cancel(?:led|ed)?|never mind|no longer need|"
    r"already (?:did|called|sent|booked|paid|bought|fixed))\b", re.I)
NEGATION = re.compile(r"\b(not|no|never|don't|doesn't|didn't|won't|can't|cannot|isn't|aren't|stop|without)\b", re.I)

_NAME = r"[A-Z][\w'-]*(?: [A-Z][\w'-]*)*"
_VALUE = r"([^.,;!?]+)"
# (pattern, slot template). A slot identifies "the same setting": a later value
# for the same slot supersedes the earlier one instead of sitting next to it.
_SLOTS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"\b(?:call me|address me as)\s+" + _VALUE, re.I), "address_as"),
    (re.compile(r"\bmy name is\s+" + _VALUE, re.I), "name"),
    (re.compile(r"\b(?:speak|respond|answer|reply) (?:to me )?in\s+" + _VALUE, re.I), "respond_in"),
    (re.compile(r"\bi live in\s+" + _VALUE, re.I), "lives_in"),
    (re.compile(r"\bi work (?:at|for)\s+" + _VALUE, re.I), "works_at"),
    (re.compile(r"\bmy favou?rite ([a-z]+(?: [a-z]+)?) is\s+" + _VALUE, re.I), "favourite:{0}"),
    (re.compile(r"\bmy ([a-z]+(?: [a-z]+)?) is\s+" + _VALUE, re.I), "my:{0}"),
)

_VALUE_TAIL = re.compile(r"\s+(?:from now on|please|instead|now|then)$", re.I)

_RELATIONS: Tuple[Tuple[re.Pattern, Optional[str]], ...] = (
    (re.compile(r"\b[Mm]y ([a-z]+(?: [a-z]+)?) (?:is called|is named|is|'s name is) (" + _NAME + ")"), None),
    (re.compile(r"\b[Mm]y ([a-z]+) (" + _NAME + r")\b"), None),
    (re.compile(r"\bI (live in|work at|work for|am from|was born in|moved to) (" + _NAME + ")"), "self"),
)
_REVERSE_RELATION = re.compile(r"\b(" + _NAME + r") is my ([a-z]+(?: [a-z]+)?)\b")
_PROPER = re.compile(r"\b" + _NAME + r"\b")
_NOT_ENTITIES = frozenset(
    ["I", "I'm", "I've", "I'll", "I'd", "OK", "Okay", "Yes", "No", "The", "A", "An", "My", "We", "You", "It",
     "Please", "Thanks", "Hello", "Hi", "Hey", "Sir", "JARVIS", "Jarvis"]
    + list(calendar.day_name) + list(calendar.month_name)[1:]
)

_WEEKDAYS = {name.lower(): i for i, name in enumerate(calendar.day_name)}
_MONTHS = {name.lower(): i for i, name in enumerate(calendar.month_name) if name}
_MONTHS.update({name.lower(): i for i, name in enumerate(calendar.month_abbr) if name})
_NUMBERS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}
_MONTH_ALT = "|".join(sorted(_MONTHS, key=len, reverse=True))
_TEMPORAL = re.compile(
    r"\b(?:(?P<iso>\d{4}-\d{2}-\d{2})"
    r"|(?P<dat>day after tomorrow)"
    r"|(?P<rel>today|tonight|tomorrow|yesterday|this (?:morning|afternoon|evening))"
    r"|in (?P<n>\d+|" + "|".join(_NUMBERS) + r") (?P<unit>day|week|month)s?"
    r"|next (?P<next>week|month|year)"
    r"|(?:(?:on|by|next|this|until) )?(?P<weekday>" + "|".join(_WEEKDAYS) + r")"
    r"|(?P<month>" + _MONTH_ALT + r")\.? (?P<day>\d{1,2})(?:st|nd|rd|th)?(?:,? (?P<year>\d{4}))?"
    r"|(?P<day2>\d{1,2})(?:st|nd|rd|th)? (?:of )?(?P<month2>" + _MONTH_ALT + r")\.?(?: (?P<year2>\d{4}))?"
    r")\b", re.I)


def _add_months(day: date, months: int) -> date:
    index = day.month - 1 + months
    year, month = day.year + index // 12, index % 12 + 1
    return date(year, month, min(day.day, calendar.monthrange(year, month)[1]))


def _month_day(today: date, month: int, day: int, year: Optional[str]) -> Optional[date]:
    try:
        if year:
            return date(int(year), month, day)
        candidate = date(today.year, month, day)
        # No year given: people mean the upcoming occurrence.
        return candidate if candidate >= today else date(today.year + 1, month, day)
    except ValueError:
        return None


def resolve_dates(text: str, timestamp: float) -> List[Tuple[str, str]]:
    """Find date expressions and resolve them to ISO dates relative to ``timestamp``.

    "Tomorrow" is only meaningful on the day it was said; storing the absolute
    date is what keeps the fact true after it has been compacted and recalled
    weeks later. A bare or "next" weekday resolves to its next occurrence
    strictly after the message date.
    """
    today = datetime.fromtimestamp(timestamp).date()
    found: List[Tuple[str, str]] = []
    for m in _TEMPORAL.finditer(text):
        resolved: Optional[date] = None
        if m.group("iso"):
            try:
                resolved = date.fromisoformat(m.group("iso"))
            except ValueError:
                resolved = None
        elif m.group("dat"):
            resolved = today + timedelta(days=2)
        elif m.group("rel"):
            word = m.group("rel").lower()
            resolved = today + timedelta(days={"tomorrow": 1, "yesterday": -1}.get(word, 0))
        elif m.group("unit"):
            raw = m.group("n").lower()
            n = int(raw) if raw.isdigit() else _NUMBERS[raw]
            unit = m.group("unit").lower()
            resolved = _add_months(today, n) if unit == "month" else today + timedelta(days=n * (7 if unit == "week" else 1))
        elif m.group("next"):
            unit = m.group("next").lower()
            if unit == "week":
                resolved = today + timedelta(days=7 - today.weekday())
            elif unit == "month":
                resolved = _add_months(today.replace(day=1), 1)
            else:
                resolved = date(today.year + 1, 1, 1)
        elif m.group("weekday"):
            delta = (_WEEKDAYS[m.group("weekday").lower()] - today.weekday()) % 7 or 7
            resolved = today + timedelta(days=delta)
        elif m.group("month"):
            resolved = _month_day(today, _MONTHS[m.group("month").lower()], int(m.group("day")), m.group("year"))
        elif m.group("month2"):
            resolved = _month_day(today, _MONTHS[m.group("month2").lower()], int(m.group("day2")), m.group("year2"))
        if resolved is not None:
            found.append((m.group(0).strip(), resolved.isoformat()))
    return found


@dataclass
class Extracted:
    kind: str
    content: str
    importance: float
    metadata: Dict[str, object] = field(default_factory=dict)


def is_resolution(sentence: str) -> bool:
    """Does the sentence report that something was done or called off?"""
    return bool(_RESOLUTION.search(sentence))


def _slot(sentence: str) -> Optional[Tuple[str, str]]:
    for pattern, template in _SLOTS:
        m = pattern.search(sentence)
        if m:
            groups = m.groups()
            value = _VALUE_TAIL.sub("", groups[-1]).strip()
            return template.format(*(g.lower() for g in groups[:-1])), value
    return None


def _classify(sentence: str, role: str) -> Optional[Tuple[str, str, float]]:
    """Return ``(kind, category, importance)`` for a sentence worth keeping, else None."""
    from_user = role == "user"
    if from_user and _INSTRUCTION.search(sentence):
        return "constraint", "instruction", 0.9
    if from_user and _TASK.search(sentence):
        return "task", "task", 0.75
    if _DECISION.search(sentence):
        return "decision", "decision", 0.8
    if from_user and _PREFERENCE.search(sentence):
        # Checked before constraints: "I don't like X" is a taste, not a rule.
        return "fact", "preference", 0.6
    if from_user and _CONSTRAINT.search(sentence):
        return "constraint", "constraint", 0.85
    if from_user and _FACT.search(sentence):
        return "fact", "preference", 0.6
    return None


def extract(text: str, role: str, timestamp: float) -> List[Extracted]:
    """Extract durable items from one message.

    Questions are skipped: "should we never deploy on Fridays?" is not a rule.
    Only the user can set constraints, tasks and preferences; decisions are
    accepted from either side because the assistant often states the outcome.
    """
    role = (role or "").lower()
    items: List[Extracted] = []
    entities: Dict[str, None] = {}
    for sentence in split_sentences(text):
        if sentence.endswith("?") or len(sentence) < 8:
            continue
        dates = resolve_dates(sentence, timestamp)
        verdict = _classify(sentence, role)
        if verdict is None and dates and role == "user":
            verdict = ("fact", "temporal", 0.55)
        if verdict is not None:
            kind, category, importance = verdict
            metadata: Dict[str, object] = {"category": category, "said_by": role}
            content = sentence
            if dates:
                metadata["dates"] = [iso for _, iso in dates]
                relative = [f"{expr} = {iso}" for expr, iso in dates if expr != iso]
                if relative:
                    content += " (resolved: " + ", ".join(relative) + ")"
            slot = _slot(sentence) if role == "user" else None
            if slot:
                metadata["slot"], metadata["value"] = slot
            if kind == "task":
                metadata["status"] = "open"
            items.append(Extracted(kind, content, importance, metadata))
        if role != "user":
            continue
        for pattern, subject in _RELATIONS:
            for m in pattern.finditer(sentence):
                predicate, obj = m.group(1).lower(), m.group(2)
                if obj in _NOT_ENTITIES:
                    continue
                entities[obj] = None
                items.append(Extracted(
                    "relation", f"user {predicate} {obj}" if subject else f"user's {predicate} is {obj}", 0.55,
                    {"subject": "user", "predicate": predicate, "object": obj},
                ))
        for m in _REVERSE_RELATION.finditer(sentence):
            if m.group(1) not in _NOT_ENTITIES:
                entities[m.group(1)] = None
                items.append(Extracted(
                    "relation", f"user's {m.group(2).lower()} is {m.group(1)}", 0.55,
                    {"subject": "user", "predicate": m.group(2).lower(), "object": m.group(1)},
                ))
        for m in _PROPER.finditer(sentence):
            name = m.group(0)
            # A lone capitalised word opening the sentence is usually just grammar.
            if name in _NOT_ENTITIES or name.rstrip("s") in _NOT_ENTITIES or (m.start() == 0 and " " not in name):
                continue
            entities[name] = None
    seen = set()
    unique: List[Extracted] = []
    for item in items:
        key = (item.kind, item.content.lower())
        if key not in seen:
            seen.add(key)
            unique.append(item)
    unique.extend(Extracted("entity", name, 0.4, {"name": name}) for name in entities)
    return unique
