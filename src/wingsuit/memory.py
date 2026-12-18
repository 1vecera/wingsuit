"""Remember what he asked and what came of it, so that words which refer back can be understood.

"Make it bigger", "the other slide" and "like before" mean something only next to what was done a minute ago. A small
list keeps, newest first, each request with how it ended, the things made or found, his corrections and what he said
in passing, such as how he likes things done. It is shown to the decision model and to the planner, never longer than
a few hundred characters, and `refer` resolves the three kinds of reference in code, so that the planner reads what
they point at instead of guessing.
"""

import re
import time
from collections.abc import Callable
from dataclasses import dataclass

__all__ = ["BEFORE", "Entry", "Memory", "things"]

KEEP = 12
"""Entries kept; the oldest go first."""
WORDS_SHOWN, RESULT_SHOWN = 110, 130
"""Characters of a request's words and of its result shown in one line of the list."""
ASKED, CORRECTED, SAID = "asked", "corrected", "said"
SHORT = 4
"""Content words up to which `it` in a request can only point back: a longer one names what it means itself."""
"""What an entry is: a request, his correction of one, or a remark he made in passing."""
OBJECT_VERBS = (
    "drew|added|created|made|pasted|inserted|typed|wrote|found|copied|opened|selected|applied|resized|moved|coloured|"
    "colored|changed|renamed"
)
"""Verbs after which a result names the thing it made, found or changed."""
PASSIVE_VERBS = "copied|pasted|added|created|drawn|inserted|opened|selected|typed|found|written|saved"
"""Verbs after which `X was copied` names X as the thing that was made or found."""
BREAKS = (" with ", " on ", " in ", " onto ", " into ", " from ", " titled ", " called ", " named ", " that ", " using ", " to ", " and ")
ADJECTIVES = {"a", "an", "the", "small", "big", "large", "complex", "simple", "new", "blank", "pink", "red", "blue", "green"}
"""Words dropped from the front of a thing's name: `a small house` is `house`."""
STOP = frozenset(
    {
        *("the", "a", "an", "it", "its", "to", "of", "in", "on", "at", "for", "and", "or", "but", "so", "is", "are"),
        *("was", "were", "be", "do", "does", "did", "make", "made", "please", "now", "then", "just", "like", "as"),
        *("same", "before", "again", "earlier", "last", "time", "way", "i", "you", "he", "she", "we", "they", "this"),
        *("that", "these", "those", "with", "into", "onto", "from"),
    }
)
"""Words that say nothing of what a request was about, for finding the earlier request that `like before` points at."""
IT = re.compile(r"(?<![\w'’])(it|them)\b(?!['’])", re.IGNORECASE)
OTHER = re.compile(r"\bthe other (slide|page|window|screen|one)\b", re.IGNORECASE)
BEFORE = re.compile(
    r"\b(like|as|same as|the same way as) (before|last time|earlier|i said)\b|\bthe same (way|as before)\b|\bagain\b",
    re.IGNORECASE,
)
"""Phrases that point at an earlier request: `like before`, `as last time`, `again`."""
SLIDE = re.compile(r"\b(?:slide|page) (\d+)\b", re.IGNORECASE)
TEMPLATE = re.compile(r"\b((?:the )?[A-Z][\w-]*(?: [A-Z][\w-]*)? template)\b")
TITLE = re.compile(r"titled [\"“]([^\"”]+)[\"”]")


@dataclass(kw_only=True)
class Entry:
    """One thing he asked or said, and how it ended."""

    kind: str
    words: str
    at: float
    result: str = ""
    ended_at: float | None = None
    working: bool = False
    objects: tuple[str, ...] = ()
    """The things the result says were made, found or changed, such as `flower` or `slide 3`."""


def things(result: str) -> tuple[str, ...]:
    """Return what a result sentence says was made, found or changed: `Drew a flower with petals` is `flower`.

    Slides and pages it names by number, the template it names and a title it quotes come with it.
    """
    found: list[str] = []
    sentence = re.split(r"(?<=[.!?])\s|;", result.strip(), maxsplit=1)[0]
    passive = re.match(rf"(?:the |a |an )?(.+?) (?:is|was|has been|have been) (?:{PASSIVE_VERBS})\b", sentence, re.IGNORECASE)
    match = re.search(rf"\b(?:{OBJECT_VERBS})\s+(.+)", sentence, re.IGNORECASE)
    if passive:
        found.append(" ".join(passive.group(1).split()[:4]))
    elif match:
        phrase = match.group(1)
        for stop in (*BREAKS, ",", ":", "."):
            phrase = phrase.split(stop, 1)[0]
        words = phrase.split()
        while words and words[0].lower() in ADJECTIVES and len(words) > 1:
            words.pop(0)
        name = " ".join(words[:4]).strip()
        title = TITLE.search(sentence)
        if name and title and name.split()[-1].lower() in ("slide", "page"):
            name = f"{name} “{title.group(1)}”"
        if name:
            found.append(name)
    found += [f"slide {number}" for number in SLIDE.findall(result)]
    for template in TEMPLATE.findall(result):
        if not any(template.lower().removeprefix("the ") in name.lower() for name in found):
            found.append(template)
    return tuple(dict.fromkeys(found))


class Memory:
    """The last few requests, newest first, with how each ended and what it made."""

    def __init__(self, *, clock: Callable[[], float] = time.monotonic, keep: int = KEEP) -> None:
        self._clock, self._keep = clock, keep
        self._entries: list[Entry] = []

    @property
    def entries(self) -> list[Entry]:
        """Return the entries, oldest first."""
        return list(self._entries)

    def begin(self, words: str, kind: str = ASKED) -> Entry:
        """Remember a request that starts now; `finish` says how it ended."""
        entry = Entry(kind=kind, words=" ".join(words.split()), at=self._clock(), working=True)
        self._add(entry)
        return entry

    def finish(self, entry: Entry, result: str) -> None:
        """Say how `entry` ended, and what it made or found."""
        entry.result, entry.ended_at, entry.working = " ".join(result.split()), self._clock(), False
        entry.objects = things(result)

    def note(self, words: str, kind: str = SAID) -> None:
        """Remember something he said that asked for nothing, or that a request did not carry out."""
        words = " ".join(words.split())
        if words and not (self._entries and self._entries[-1].words == words):
            self._add(Entry(kind=kind, words=words, at=self._clock()))

    def render(self, limit: int) -> str:
        """Return the entries newest first, one line each, in at most `limit` characters (the newest always shows)."""
        now, lines = self._clock(), []
        for entry in reversed(self._entries):
            line = _line(entry, now)
            if lines and sum(len(shown) + 1 for shown in lines) + len(line) > limit:
                break
            lines.append(line if lines else _short(line, limit))
        return "\n".join(lines)

    def refer(self, words: str) -> str:
        """Return a note on what `it`, `the other slide` or `like before` in `words` point at, or '' when none does.

        The note is short and is added to the task for the planner. `it` is the thing made or found last, `the other
        slide` the slide that is not the one worked on last, and `like before` the earlier request that `words` are
        most like, with how it ended.
        """
        notes = [note for note in (self._other(words), self._before(words), self._it(words)) if note]
        return " ".join(notes[:2])

    def _add(self, entry: Entry) -> None:
        self._entries.append(entry)
        del self._entries[: -self._keep]

    def _it(self, words: str) -> str:
        """Say what `it` is: the thing the newest request made or found, else that request's own result."""
        if not IT.search(words) or OTHER.search(words) or len(_content(words)) > SHORT:
            return ""
        for entry in reversed(self._entries):
            if entry.kind != SAID and entry.objects:
                thing = entry.objects[0]
                what = thing if thing.startswith(("the ", "slide", "page")) else f"the {thing}"
                return f"(“it” is {what}, from “{_short(entry.words, 80)}”: {_bare(entry.result, 90)}.)"
        return ""

    def _other(self, words: str) -> str:
        """Say what `the other slide` is: the slide that is not the one named last, or else that it is not that one."""
        match = OTHER.search(words)
        if not match:
            return ""
        kind = match.group(1).lower()
        numbers: list[str] = []
        for entry in self._entries:
            numbers += SLIDE.findall(f"{entry.words} {entry.result}")
        distinct = list(dict.fromkeys(reversed(numbers)))
        if kind in ("slide", "page", "one") and len(distinct) >= 2:
            return f"(“the other {kind}” is {kind} {distinct[1]}; {kind} {distinct[0]} is the one worked on last.)"
        if kind in ("slide", "page", "one") and distinct:
            return f"(“the other {kind}” is not {kind} {distinct[0]}, the one worked on last.)"
        last = next((entry for entry in reversed(self._entries) if entry.kind != SAID and entry.result), None)
        if last is None:
            return ""
        return f"(“the other {kind}” is not the one the last request was about: “{_short(last.words, 70)}”.)"

    def _before(self, words: str) -> str:
        """Say which earlier request `like before` or `again` points at, by the words it shares with `words`."""
        if not BEFORE.search(words):
            return ""
        wanted = _content(words)
        done = [entry for entry in self._entries if entry.kind == ASKED and entry.result]
        if not done:
            return ""
        scored = [(len(wanted & _content(entry.words)), index, entry) for index, entry in enumerate(done)]
        best = max(scored, key=lambda item: (item[0], item[1]))[2]
        return f"(“before” is the earlier request “{_short(best.words, 80)}”, which ended: {_bare(best.result, 100)}.)"


def _content(words: str) -> frozenset[str]:
    return frozenset(word for word in re.findall(r"[a-z]+", words.lower()) if word not in STOP and len(word) > 2)


def _short(text: str, size: int) -> str:
    return text if len(text) <= size else text[: size - 1].rstrip() + "…"


def _bare(text: str, size: int) -> str:
    """Return `text` cut to `size` and without its closing full stop, to put before a stop of the note's own."""
    return _short(text.rstrip("."), size)


def _ago(seconds: float) -> str:
    return "just now" if seconds < 3 else f"{seconds:.0f} s ago" if seconds < 90 else f"{seconds / 60:.0f} min ago"


def _line(entry: Entry, now: float) -> str:
    """Write one entry as a line for a model to read."""
    when = _ago(now - entry.at)
    words = _short(entry.words, WORDS_SHOWN)
    if entry.kind == SAID:
        return f"- {when}, he said in passing: “{words}”"
    verb = "he corrected" if entry.kind == CORRECTED else "he asked"
    if entry.working:
        return f"- {when}, {verb}: “{words}” (still being done)"
    return f"- {when}, {verb}: “{words}” → {_short(entry.result, RESULT_SHOWN)}"
