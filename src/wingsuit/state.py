"""Read what the program can read before a model judges pictures: the exact values a task names, as text on the screens.

A model that compares a picture with "jana@example.com" letter by letter sometimes reads what it expects. Tesseract
reads the screens as text, and the steps that were typed are known exactly, so a value that the task names and that
appears on no screen and was never typed is found by code, without a model.
"""

import re
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from wingsuit import labels

__all__ = ["Facts", "fold", "literals", "read_facts"]

QUOTED = re.compile(r"[“\"']([^“”\"']{2,60})[”\"']")
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
CODE = re.compile(r"\b[A-Za-z]{1,6}-?\d[\w-]{2,}\b")
"""A value that a program prints as it was given: an item code such as `K1502` or an invoice number such as `FV-2026-0412`."""
PICTURES = 4
"""The most pictures read: the screen now and the last pages left."""


@dataclass(frozen=True)
class Facts:
    """What reading the screens found about the values a task names."""

    seen: list[str] = field(default_factory=list)
    typed: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    """Values on no screen and not typed, which no model needs to judge."""

    def lines(self) -> str:
        """Say it for the checking model, or return an empty string when the task names no such value."""
        parts = []
        if self.seen:
            parts.append("read as text on the screens: " + ", ".join(f"“{value}”" for value in self.seen))
        if self.typed:
            parts.append("typed by the agent but not read on any screen: " + ", ".join(f"“{value}”" for value in self.typed))
        return "Values the task names, " + "; ".join(parts) + "." if parts else ""


def literals(task: str) -> list[str]:
    """Return the values the task gives exactly, in order: quoted texts, e-mail addresses and codes."""
    found = [match[1].strip() for match in QUOTED.finditer(task)]
    found += EMAIL.findall(task)
    found += [code for code in CODE.findall(task) if not any(code in other for other in found)]
    return list(dict.fromkeys(found))


def fold(text: str) -> str:
    """Return `text` in lower case without accents, spaces or punctuation, as Tesseract's reading is compared."""
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]", "", plain.lower())


def read_facts(task: str, pictures: Sequence[object], typed: Sequence[str]) -> Facts:
    """Find where each value of the task is: on a screen read as text, typed, or neither.

    `pictures` are the pages left and the screen now, last; `typed` are the texts the agent typed.
    """
    wanted = literals(task)
    readable = [picture for picture in pictures[-PICTURES:] if hasattr(picture, "image")]
    if not wanted or not readable:
        return Facts()
    try:
        with ThreadPoolExecutor(max(1, len(readable))) as pool:
            screens = [
                fold(" ".join(word.text for word in words))
                for words in pool.map(lambda picture: labels.read(picture.image()), readable)
            ]
    except labels.LabelError:
        return Facts()
    entered = fold(" ".join(typed))
    seen, written, missing = [], [], []
    for value in wanted:
        key = fold(value)
        if any(key in screen for screen in screens):
            seen.append(value)
        elif key in entered:
            written.append(value)
        else:
            missing.append(value)
    return Facts(seen=seen, typed=written, missing=missing)

