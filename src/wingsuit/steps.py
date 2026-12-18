"""Parse one line of the step language into a `Step`."""

import re
from dataclasses import dataclass

__all__ = ["DIRECTIONS", "NotACommand", "Step", "StepError", "parse"]

DIRECTIONS = ("up", "down", "left", "right")
MAX_WAIT_MS = 30_000
MAX_SCROLL = 100
WAIT_DEFAULTS = {"change": 5000, "still": 5000}
USAGE = {
    "click": 'click X Y | click "LABEL"',
    "double": 'double X Y | double "LABEL"',
    "triple": "triple X Y",
    "right": 'right X Y | right "LABEL"',
    "move": "move X Y",
    "drag": "drag X1 Y1 X2 Y2",
    "scroll": "scroll X Y up|down|left|right N",
    "type": "type TEXT",
    "key": "key ctrl+l",
    "wait": "wait MS | wait change [MS] | wait still [MS]",
    "scan": "scan X Y",
    "back": "back K",
}
ESCAPES = {"\\n": "\n", "\\t": "\t", "\\\\": "\\"}
ALIASES = {
    "left-click": "click",
    "double-click": "double",
    "doubleclick": "double",
    "triple-click": "triple",
    "tripleclick": "triple",
    "right-click": "right",
    "rightclick": "right",
    "press": "key",
    "hotkey": "key",
}
"""Other names models give the commands, which leave no doubt about the one they mean."""
ACTION_WORDS = ("click", "key", "press", "type", "scroll", "drag", "wait", "move", "tap", "select")
"""Parts of a first word that make a line a command in a form this language lacks, rather than prose."""
LABELLED = ("click", "double", "right")
"""Verbs that may name their target by its label instead of a point."""
QUOTES = "\"'“”„‘’"
KEY_NAMES = {"return", "enter", "tab", "escape", "esc", "backspace", "delete", "space", "home", "end", "up", "down"}
"""First words that name a key, as in a bare `Tab` line: a command in the wrong form, never a note."""


class StepError(ValueError):
    """A line is not a valid step; the message says why and shows the right form."""


class NotACommand(StepError):
    """A line is prose, such as a note the model wrote to itself, and asks for no action at all."""


@dataclass(frozen=True, kw_only=True)
class Step:
    """One action, with only the fields its verb uses filled in."""

    verb: str
    line: str
    point: tuple[int, int] | None = None
    end: tuple[int, int] | None = None
    text: str = ""
    """What to type, or the key combinations to press."""
    mode: str = ""
    """The scroll direction, or `change` or `still` for a wait."""
    amount: int = 0
    """Scroll notches, milliseconds for a wait, or the number of a scan's picture for back."""
    label: str = ""
    """The text of the target to find on the screen when the step runs, for a click that names no point."""


def parse(line: str) -> Step:
    """Turn one command line into a step, or raise StepError with the reason.

    Known other names of a command count as the command. A note, several words that name no action and no key, raises
    NotACommand.
    """
    line = line.lstrip().rstrip("\r\n")
    verb, _, rest = line.partition(" ")
    verb = ALIASES.get(verb.lower(), verb.lower())
    if verb not in USAGE and _is_prose(verb, line):
        raise NotACommand(f"not a command: {line}" if verb else "empty line")
    if verb not in USAGE:
        raise StepError(f"unknown command {verb!r}; use one of: {', '.join(USAGE)}")
    if verb == "type":
        if not rest:
            raise StepError("type needs text: type TEXT")
        text = re.sub(r"\\[nt\\]", lambda match: ESCAPES[match.group()], rest)
        return Step(verb=verb, line=line, text=text)
    words = rest.split()
    if verb == "key":
        if not words:
            raise StepError("key needs a key or combination: key ctrl+l")
        return Step(verb=verb, line=line, text=" ".join(words))
    if verb == "wait":
        return _parse_wait(line, words)
    if verb == "back":
        if len(words) != 1:
            raise StepError(f"back needs the number of a picture of the last scan: {USAGE[verb]}")
        (number,) = _parse_numbers(verb, words)
        return Step(verb=verb, line=line, amount=number)
    if verb in LABELLED and rest.strip()[:1] in QUOTES:
        return Step(verb=verb, line=line, label=_parse_label(verb, rest.strip()))
    words = rest.replace(",", " ").split()
    if verb == "scroll":
        if len(words) not in (3, 4) or words[2].lower() not in DIRECTIONS:
            raise StepError(f"scroll needs a point, a direction and notches: {USAGE[verb]}")
        point = _parse_numbers(verb, words[:2])
        (amount,) = _parse_numbers(verb, words[3:]) if len(words) == 4 else (3,)
        if not 1 <= amount <= MAX_SCROLL:
            raise StepError(f"scroll takes 1 to {MAX_SCROLL} notches, not {amount}")
        return Step(verb=verb, line=line, point=(point[0], point[1]), mode=words[2].lower(), amount=amount)
    expected = 4 if verb == "drag" else 2
    if len(words) != expected:
        raise StepError(f"{verb} needs {expected} coordinates, got {len(words)}: {USAGE[verb]}")
    numbers = _parse_numbers(verb, words)
    end = (numbers[2], numbers[3]) if verb == "drag" else None
    return Step(verb=verb, line=line, point=(numbers[0], numbers[1]), end=end)


def _is_prose(verb: str, line: str) -> bool:
    """Say whether a line that starts with no known command is a note: several words, none of them naming an action."""
    command_like = any(word in verb for word in ACTION_WORDS) or verb.strip(".,:;!") in KEY_NAMES
    return not verb or (len(line.split()) > 1 and not command_like)


def _parse_label(verb: str, quoted: str) -> str:
    """Return the text between the quotes around `quoted`, which must hold more than spaces."""
    label = quoted[1:-1].strip() if len(quoted) > 1 and quoted[-1] in QUOTES else ""
    if not label:
        raise StepError(f'{verb} needs a label in quotes or a point: {USAGE[verb]}')
    return label


def _parse_wait(line: str, words: list[str]) -> Step:
    mode = words[0].lower() if words and words[0].lower() in WAIT_DEFAULTS else ""
    numbers = words[1:] if mode else words
    if len(numbers) > 1 or not (mode or numbers):
        raise StepError(f"wait needs a time or what to wait for: {USAGE['wait']}")
    (amount,) = _parse_numbers("wait", numbers) if numbers else (WAIT_DEFAULTS[mode],)
    if not 0 <= amount <= MAX_WAIT_MS:
        raise StepError(f"wait takes 0 to {MAX_WAIT_MS} ms, not {amount}")
    return Step(verb="wait", line=line, mode=mode, amount=amount)


def _parse_numbers(verb: str, words: list[str]) -> list[int]:
    for word in words:
        if not re.fullmatch(r"-?[0-9]{1,6}", word):
            raise StepError(f"{word!r} is not a whole number: {USAGE[verb]}")
    return [int(word) for word in words]
