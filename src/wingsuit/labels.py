"""Find a control on the screen by the text of its label, read with Tesseract.

The planner may name a target it has not seen yet, such as the Continue button of the next page. Reading the screen
takes a quarter to half a second, against more than a second for a planner look. A label counts only where it stands
apart from other words, so `Save` never matches inside `Save As…`, and only when it is on the screen exactly once.
"""

import functools
import itertools
import os
import re
import subprocess
import unicodedata
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from PIL import Image

from wingsuit.settle import Box

__all__ = ["LabelError", "Word", "find", "read"]

SCALE = 2
"""Tesseract reads text best when letters are about twice as tall as on a desktop at scale 1."""
DARK, THIN, HOLES = 128, 7, 25
"""Brightness below which a pixel is dark, the thickness in pixels below which a dark shape is a letter rather than an
area, and the largest hole that letters punch into a dark area.

Tesseract finds no light text on a dark button, inverted or not, so dark areas are flipped to light before reading.
"""
BANDS, OVERLAP = 4, 24
"""Horizontal bands read side by side, each with this many pixels of the next one so that no line is cut."""
TIMEOUT = 10.0
DPI = 300
"""Given rather than guessed: Tesseract guesses the resolution from each band's own text, and reads less with some guesses.

Its local (Sauvola) threshold, set with the command, likewise keeps a band's other content from deciding what is ink.
"""
MIN_CONFIDENCE = 40
"""Tesseract's confidence, from 0 to 100, that every word of a label must reach."""
ANY = "\u4e00"
"""A letter that stands for any one character in a label's pattern: it has no case, no parts and is never punctuation."""
APART = 0.8
"""The gap that separates two labels, in heights of their words; the words of one label sit closer together."""


class LabelError(RuntimeError):
    """The screen could not be read, for example because Tesseract is not installed."""


@dataclass(frozen=True, kw_only=True)
class Word:
    """One word that Tesseract read, with its box on the screen and its confidence from 0 to 100."""

    text: str
    box: Box
    confidence: float

    @property
    def height(self) -> int:
        return self.box[3] - self.box[1]


def read(image: Image.Image) -> list[Word]:
    """Read every word on the screen, light text on dark areas included, in bands read at the same time."""
    gray = np.asarray(image.convert("L"))
    flipped = Image.fromarray(_flip_dark_areas(gray))
    pixels = np.asarray(flipped.resize((flipped.width * SCALE, flipped.height * SCALE), Image.Resampling.BICUBIC))
    height = gray.shape[0]
    edges = [round(i * height / BANDS) for i in range(BANDS + 1)]
    bands = list(itertools.pairwise(edges))
    with ThreadPoolExecutor(BANDS) as pool:
        found = list(pool.map(functools.partial(_read_band, pixels, height=height), bands))
    return [word for words in found for word in words]


def find(words: Sequence[Word], label: str) -> list[Box]:
    """Return the box of each place where `words` show `label` as a label of its own.

    Letter case, spaces between words and punctuation at the ends of words do not count, since Tesseract gets them
    wrong in UI fonts, and a letter with an accent in `label` may be read as any one character or as none. The words
    must stand on one row, close together, and every other word on that row must keep a label's distance, so that a
    label never matches part of a longer one.
    """
    letters = _make_pattern(label)
    if not letters:
        return []
    wanted = re.compile("".join(".?" if letter == ANY else re.escape(letter) for letter in letters))
    usable = [word for word in words if _simplify(word.text)]
    found: list[Box] = []
    for first in usable:
        run, joined = [first], _simplify(first.text)
        while not wanted.fullmatch(joined) and len(joined) < len(letters):
            following = _find_next(run[-1], usable)
            if following is None:
                break
            run.append(following)
            joined += _simplify(following.text)
        sure = min(word.confidence for word in run) >= MIN_CONFIDENCE
        if wanted.fullmatch(joined) and sure and _stands_apart(run, usable):
            box = _join([word.box for word in run])
            if not any(_overlaps(box, other) for other in found):
                found.append(box)
    return found


def _flip_dark_areas(gray: np.ndarray) -> np.ndarray:
    """Turn dark areas, such as buttons and bars, light and their light text dark; leave dark letters as they are."""
    dark = gray < DARK
    areas = _dilate(_erode(dark, THIN), THIN)
    areas = _erode(_dilate(areas, HOLES), HOLES)
    return np.where(areas, 255 - gray, gray).astype(np.uint8)


def _count_around(mask: np.ndarray, size: int) -> np.ndarray:
    """Count the set pixels in the `size` by `size` square around each pixel, with an integral image."""
    half = size // 2
    total = np.pad(mask.astype(np.int32), half + 1).cumsum(0).cumsum(1)
    height, width = mask.shape
    return (
        total[size : size + height, size : size + width]
        - total[:height, size : size + width]
        - total[size : size + height, :width]
        + total[:height, :width]
    )


def _dilate(mask: np.ndarray, size: int) -> np.ndarray:
    return _count_around(mask, size) > 0


def _erode(mask: np.ndarray, size: int) -> np.ndarray:
    return _count_around(mask, size) == size * size


def _read_band(pixels: np.ndarray, core: tuple[int, int], *, height: int) -> list[Word]:
    """Read one band of the scaled screen and keep the words whose middle lies in its `core` rows of the screen."""
    top, bottom = max(0, core[0] - OVERLAP), min(height, core[1] + OVERLAP)
    band = np.ascontiguousarray(pixels[top * SCALE : bottom * SCALE])
    image = f"P5 {band.shape[1]} {band.shape[0]} 255\n".encode() + band.tobytes()
    environment = {**os.environ, "OMP_THREAD_LIMIT": "1"}
    command = ["tesseract", "stdin", "stdout", "--psm", "11", "--dpi", str(DPI), "-c", "thresholding_method=2", "tsv"]
    try:
        done = subprocess.run(command, input=image, capture_output=True, env=environment, timeout=TIMEOUT, check=False)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise LabelError(f"Tesseract could not read the screen: {error}") from error
    if done.returncode:
        raise LabelError(f"Tesseract failed: {done.stderr.decode(errors='replace').strip()[:200]}")
    words = []
    for row in done.stdout.decode(errors="replace").splitlines()[1:]:
        cells = row.split("\t")
        if len(cells) != 12 or not cells[11].strip() or float(cells[10]) < 0:
            continue
        left, up, width, tall = (int(cell) for cell in cells[6:10])
        box = (left // SCALE, top + up // SCALE, -(-(left + width) // SCALE), top + -(-(up + tall) // SCALE))
        if core[0] <= (box[1] + box[3]) / 2 < core[1]:
            words.append(Word(text=cells[11].strip(), box=box, confidence=float(cells[10])))
    return words


def _make_pattern(label: str) -> str:
    """Simplify `label` as a read word is simplified, with `ANY` for each letter that carries an accent.

    English Tesseract reads č as c, e or é, so such a letter cannot be compared.
    """
    marked = "".join(ANY if _has_accent(char) else char for char in unicodedata.normalize("NFC", label))
    return "".join(_simplify(part) for part in marked.split())


def _has_accent(char: str) -> bool:
    return any(unicodedata.combining(part) for part in unicodedata.normalize("NFKD", char))


def _simplify(text: str) -> str:
    """Drop accents, letter case, spaces and the punctuation around words, which OCR of UI fonts often gets wrong."""
    plain = "".join(char for char in unicodedata.normalize("NFKD", text) if not unicodedata.combining(char))
    return "".join(re.sub(r"^\W+|\W+$", "", part) for part in plain.casefold().split()).replace("_", "")


def _is_same_row(one: Word, other: Word) -> bool:
    overlap = min(one.box[3], other.box[3]) - max(one.box[1], other.box[1])
    return overlap >= 0.5 * min(one.height, other.height)


def _find_next(word: Word, words: Sequence[Word]) -> Word | None:
    """Return the nearest word to the right of `word` on its row that is close enough to belong to the same label."""
    gap = APART * word.height
    following = [
        other
        for other in words
        if other is not word and _is_same_row(word, other) and 0 <= other.box[0] - word.box[2] + 2 < gap + 2
    ]
    return min(following, key=lambda other: other.box[0], default=None)


def _stands_apart(run: list[Word], words: Sequence[Word]) -> bool:
    """Say whether every other word of two or more letters on the run's row keeps a label's distance from it."""
    left, right = run[0].box[0], run[-1].box[2]
    gap = APART * max(word.height for word in run)
    for other in words:
        if other in run or len(_simplify(other.text)) < 2 or not _is_same_row(run[0], other):
            continue
        if -gap < left - other.box[2] < gap or -gap < other.box[0] - right < gap:
            return False
    return True


def _join(boxes: list[Box]) -> Box:
    return min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)


def _overlaps(one: Box, other: Box) -> bool:
    return min(one[2], other[2]) > max(one[0], other[0]) and min(one[3], other[3]) > max(one[1], other[1])
