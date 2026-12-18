"""Draw wingsuit's panel: a small box at the bottom of the screen that shows his words, what runs, a question or a
short result, and in bypass mode a small mark that stays the whole time.

It keeps the look of Mluva's recording overlay, made here for a few spoken words rather than minutes of dictation:
the Omarchy theme's popup colours with a hairline border and the theme's corners, Mluva's breathing light, flat
buttons, and corrected words that settle by three pixels. Over it lies a frosted glass: a translucent fill with a
sheen, a bright upper edge and a soft shadow drawn around the box, which a compositor that blurs what lies behind the
`wingsuit` layer makes frosted in fact. His voice moves the light and a thin line along the box's foot, as in Mluva,
and new words arrive with a short rise and fade. The box fits its words, from one line for a short
request up to four for a long dictation, and is one line while a request runs or after it is done. The type is
Adwaita Sans, GNOME's Inter, at 17 pixels on 24: a few words read at a glance in it, where a monospaced face set for
long transcripts spreads them wide. Everything is in logical pixels and drawn at the output's scale. Drawing is pure:
the same view, shape and motion give the same picture, so the window can draw off the work's path and the tests can
look at a picture without a desktop.

The light's contour and the way corrected words settle follow Mluva's RecordingLight.qml and TextMotion.js, under the
Apache License 2.0 (LICENSES/Apache-2.0-Mluva.txt).
"""

import difflib
import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from wingsuit.settle import Box
from wingsuit.theme import RGB, Theme, load_font

__all__ = [
    "BREATH",
    "GUARD",
    "KINDS",
    "LIGHT_BOX",
    "LINE",
    "MARGIN",
    "MAX_WIDTH",
    "RISE",
    "ROOM",
    "SETTLE",
    "Motion",
    "Shape",
    "View",
    "find_button",
    "light_ink",
    "mark_box",
    "measure",
    "new_words",
    "paint",
    "paint_light",
    "paint_mark",
    "paint_shadow",
    "place",
    "settle_words",
    "surface_size",
    "wrap_words",
]

KINDS = ("hidden", "hearing", "working", "asking", "done", "stopped")
"""What the panel can show: nothing, his words, what runs, a question, or the result of a request that ended."""
MAX_WIDTH, WORK_WIDTH, MIN_WIDTH, WIDTH_STEP = 560, 480, 120, 24
"""The widest the box gets; its width while something runs, so that Stop stays put; the narrowest; and the steps its
width grows in otherwise, so that it does not twitch per letter."""
PAD_X, PAD_Y, LINE = 12, 9, 24
"""The box's padding and the height of a line of words."""
LIGHT_LEFT, LIGHT_SIZE, TEXT_LEFT = 7, 20, 34
"""Where the light's slot starts and how big it is, and where the words start, from the box's left edge."""
LIGHT_BOX: Box = (LIGHT_LEFT, PAD_Y + (LINE - LIGHT_SIZE) // 2, LIGHT_LEFT + LIGHT_SIZE, PAD_Y + (LINE + LIGHT_SIZE) // 2)
"""The light's slot in the box: at its left, beside the first line."""
TEXT_SIZE, STATUS_WEIGHT, BUTTON_SIZE, MARK_SIZE = 17, 520, 13, 11
"""Sizes of his words and of the status line, its weight, and the sizes of the buttons' words and the bypass mark."""
HEARD_LINES, QUESTION_LINES, RESULT_LINES = 4, 3, 2
"""Most lines shown of his words, which scroll beyond them, of a question, and of a result."""
BUTTON_HEIGHT, BUTTON_PAD, MIN_BUTTON, BUTTON_GAP, STOP_GAP = 26, 12, 48, 4, 10
ROW_GAP = 4
"""The gap above a question's row of buttons, a line high so that they sit where Stop sits while work runs."""
MARK_HEIGHT, MARK_GAP, MARK_PAD = 22, 6, 8
"""The bypass mark's height, its gap to the box above it, and its padding."""
RISE = 6
"""Logical pixels the box rises by as it appears and sinks by as it goes."""
PANEL_HEIGHT = PAD_Y + max(HEARD_LINES * LINE, (QUESTION_LINES + 1) * LINE + ROW_GAP) + PAD_Y
"""The tallest the box gets: a question of three lines with its buttons."""
MARGIN = 24
"""Gap between the box at rest and the bottom edge of the screen, in logical pixels."""
ROOM = 24
"""Logical pixels of surface around the box for its shadow: left, right, above and below, the last being MARGIN."""
GLASS_ALPHA = 0.78
"""Opacity of the glass over what lies behind it; the sheen on top adds a little."""
SHEEN, SHEEN_REACH, EDGE_LIGHT = 0.11, 0.55, 0.45
"""How white the glass is at its top edge, how far down it fades as a share of the height, and how white the box's
upper hairline is."""
SHADOW_SIGMA, SHADOW_DOWN, SHADOW_ALPHA = 7, 6, 0.34
"""The shadow's softness and its shift down in logical pixels, and its darkness. Nowhere does it pass 0.26, so that a
compositor blurring only where the surface is at least 0.3 opaque leaves it unblurred."""
ARRIVE, ARRIVE_FROM, ARRIVE_DROP = 0.16, 0.35, 3
"""Seconds a new word takes to arrive, the share of its opacity it starts with, and the logical pixels it rises by."""
BAR_HEIGHT, BAR_INSET = 2, 3
"""The height of the line that follows his voice along the box's foot and its distance from the box's edges."""
GUARD = 6
"""Logical pixels around the panel that also count as the panel, against rounding at fractional scales."""
BREATH, BREATH_STEPS = 3.4, 72
"""Seconds of one breath of the light, as Mluva's, and the phases it is drawn at, which are cached."""
LEVEL_STEPS = 24
"""The levels of his voice that the light and the line at the box's foot are drawn at."""
SETTLE, SETTLE_DROP = 0.18, 3
"""Seconds corrected words take to settle into place, and the logical pixels they settle by."""
DIM = 0.55
"""Opacity of hints, such as the question's countdown."""
LABELS = {"hearing": "", "working": "Working", "asking": "Confirm?", "done": "", "stopped": "Stopped"}
"""What a view without words of its own says."""
BUTTONS = {"yes": "Yes", "no": "No", "stop": "Stop"}


@dataclass(frozen=True, kw_only=True)
class View:
    """What the panel shows now: one of KINDS with its words, and whether Stop is there."""

    kind: str = "hidden"
    text: str = ""
    """His words while hearing, what runs while working, the question, or the result."""
    stop: bool = False
    """Something runs, so Stop is there; a question always has it."""
    deadline: float = 0.0
    """The time.monotonic moment at which an unanswered question counts as No."""
    timeout: float = 30.0
    """Seconds the question waits in all, for its ring."""
    goes_on: bool = False
    """The question is a countdown in bypass mode: it goes on by itself unless the user presses Stop or No."""
    hover: str = ""
    """The button under the pointer."""


@dataclass(frozen=True, kw_only=True)
class Shape:
    """Where everything of one view sits, in logical pixels from the box's top left corner."""

    width: int = 0
    height: int = 0
    words: tuple[str, ...] = ()
    """The words drawn, a long line cut short with an ellipsis."""
    rows: tuple[tuple[int, ...], ...] = ()
    """The numbers of the words on each line, every line of a dictation, including those scrolled away."""
    shown: int = 0
    """Lines shown: the last ones of a dictation."""
    buttons: tuple[tuple[str, Box], ...] = ()


@dataclass(frozen=True, kw_only=True)
class Motion:
    """Where the panel's motion stands in one frame."""

    alpha: float = 1.0
    """How far the box has appeared, from 0 to 1."""
    drop: float = 0.0
    """Logical pixels the box sits below its place, while it appears or goes."""
    breath: float | None = None
    """The light's phase in radians while it breathes, or None while it holds still."""
    settle: float = 1.0
    """How far corrected words have settled, from 0 to 1."""
    changed: frozenset[int] = frozenset()
    """The numbers of the words that a correction changed."""
    glide: float = 0.0
    """Lines the words still sit below their place after a new line pushed them up, from 0 to 1."""
    grew: bool = False
    """The new line made the box taller, so that its top edge glides up with the words."""
    level: float | None = None
    """How loud his voice is, from 0 to 1, while it moves the light and the line at the box's foot; None when not."""
    fresh: frozenset[int] = frozenset()
    """The numbers of the words that have just arrived."""
    arrive: float = 1.0
    """How far those words have arrived, from 0 to 1."""


def surface_size(*, bypass: bool) -> tuple[int, int]:
    """Return the size of the surface that holds the box at its tallest, its shadow, its motion and the bypass mark.

    The surface sits on the output's bottom edge, MARGIN below the box; the shadow has ROOM around the box.
    """
    return MAX_WIDTH + 2 * ROOM, ROOM + PANEL_HEIGHT + MARGIN + (MARK_HEIGHT + MARK_GAP if bypass else 0)


def place(shape: Shape, *, bypass: bool) -> tuple[int, int]:
    """Return the top left corner of the box at rest in the surface: centred, on the bottom edge or above the mark."""
    width, height = surface_size(bypass=bypass)
    below = MARGIN + (MARK_HEIGHT + MARK_GAP if bypass else 0)
    return (width - shape.width) // 2, height - below - shape.height


def mark_box(*, scale: int) -> Box:
    """Return where the bypass mark sits in a bypass surface: centred, MARGIN above the bottom edge."""
    font = load_font(MARK_SIZE, weight=650, scale=scale)
    width = 2 * MARK_PAD + 12 + math.ceil(_tracked_length("BYPASS", font) / scale)
    surface, height = surface_size(bypass=True)
    left, bottom = (surface - width) // 2, height - MARGIN
    return (left, bottom - MARK_HEIGHT, left + width, bottom)


@lru_cache(maxsize=128)
def measure(view: View, *, scale: int, floor: int = 0) -> Shape:
    """Lay `view` out at `scale`: break its words into lines, cut what does not fit and place the buttons.

    While something runs the box is WORK_WIDTH wide whatever it says, so that Stop, Yes and No stay in one place for
    the whole run. Otherwise a box for his words is as wide as they need, in steps, and at least `floor`, so that it
    only grows while he speaks; past the widest box his words wrap and the box grows a line at a time. A status or
    result keeps to one or two lines, and a question to three above its row of buttons, level with Stop elsewhere.
    """
    if view.kind == "hidden":
        return Shape()
    weight = _text_weight(view.kind)
    width_of: Callable[[str], float] = lambda word: _length(word, weight=weight, scale=scale)
    words = _words_of(view)
    names = ("yes", "no", "stop") if view.kind == "asking" else ("stop",) if view.stop else ()
    sizes = {name: _button_width(name, scale) for name in names}
    widest = WORK_WIDTH if names else MAX_WIDTH
    if view.kind == "asking":
        room = widest - TEXT_LEFT - PAD_X
        rows = wrap_words(words, room=room, width_of=width_of)
        words, rows = _cut(words, rows, limit=QUESTION_LINES, room=room, width_of=width_of)
        height = PAD_Y + len(rows) * LINE + ROW_GAP + LINE + PAD_Y
        return Shape(
            width=widest, height=height, words=tuple(words), rows=rows, shown=len(rows),
            buttons=_place_buttons(sizes, right=widest - PAD_X, middle=height - PAD_Y - LINE / 2),
        )
    side = sum(sizes.values()) + STOP_GAP if sizes else 0
    room = widest - TEXT_LEFT - PAD_X - side
    rows = wrap_words(words, room=room, width_of=width_of)
    if view.kind == "hearing":
        shown = min(len(rows), HEARD_LINES)
    else:
        limit = 1 if view.kind == "working" else RESULT_LINES
        words, rows = _cut(words, rows, limit=limit, room=room, width_of=width_of)
        shown = len(rows)
    width = widest if names else _fit(TEXT_LEFT + _widest(words, rows, width_of) + PAD_X, floor)
    height = PAD_Y + max(1, shown) * LINE + PAD_Y
    return Shape(
        width=width, height=height, words=tuple(words), rows=rows, shown=max(1, shown),
        buttons=_place_buttons(sizes, right=width - PAD_X, middle=height - PAD_Y - LINE / 2),
    )


def find_button(point: tuple[float, float] | None, shape: Shape) -> str:
    """Return the name of the button of `shape` under `point`, in logical pixels from the box's corner, or ''."""
    if point is None:
        return ""
    x, y = point
    return next((name for name, box in shape.buttons if box[0] <= x < box[2] and box[1] <= y < box[3]), "")


def paint(
    view: View, shape: Shape, *, scale: int, now: float, theme: Theme, motion: Motion = Motion(), light: bool = True
) -> Image.Image:
    """Draw `view` laid out as `shape` as an RGBA picture of the box at `scale`, with its light unless not `light`.

    `now` counts a question down; `motion` settles corrected words and glides new lines in. The box's appearing and
    going are the window's, which fades and moves this picture.
    """
    image = Image.new("RGBA", (shape.width * scale, shape.height * scale), (0, 0, 0, 0))
    if view.kind == "hidden":
        return image
    lifted = round(motion.glide * LINE * scale) if motion.grew else 0
    surface = _paint_surface((image.size[0], image.size[1] - lifted), scale, theme)
    image.alpha_composite(surface, (0, lifted))
    for name, box in shape.buttons:
        button = _paint_button(name, box[2] - box[0], scale, theme, hover=view.hover == name)
        image.alpha_composite(button, (round(box[0] * scale), round(box[1] * scale)))
    _paint_words(image, view=view, shape=shape, scale=scale, theme=theme, motion=motion, lifted=lifted)
    if view.kind == "asking":
        _paint_countdown(image, view=view, shape=shape, scale=scale, theme=theme, now=now)
    if motion.level is not None:
        _paint_bar(image, level=motion.level, scale=scale, theme=theme)
    if light:
        spot = paint_light(light_ink(view, theme), active=True, phase=motion.breath, level=motion.level, scale=scale)
        image.alpha_composite(spot, (LIGHT_BOX[0] * scale, LIGHT_BOX[1] * scale + lifted))
    return image


def paint_light(
    ink: RGB, *, active: bool, phase: float | None, scale: int, level: float | None = None
) -> Image.Image:
    """Draw the light in its slot: a filled contour that breathes while `phase` runs, or a small dot when not `active`.

    As in Mluva, the radius swings between 4.8 and 8 logical pixels over one breath, the outline yields in its third
    and fifth harmonics only mid-breath, and a radial gradient fades it towards the edge. His voice, `level` from 0 to
    1, swells it up to 9.4 pixels and makes the outline yield more, while the breath's own swing eases.
    """
    step = None if phase is None else round(phase / math.tau * BREATH_STEPS) % BREATH_STEPS
    return _paint_light(ink, active, step, round((level or 0.0) * LEVEL_STEPS), scale)


def light_ink(view: View, theme: Theme) -> RGB:
    """Return the light's colour: urgent while it hears him, as Mluva's while it records, and by the outcome after."""
    return {
        "hearing": theme.urgent,
        "working": theme.accent,
        "asking": theme.warning,
        "done": theme.success,
        "stopped": theme.urgent,
    }[view.kind]


@lru_cache(maxsize=8)
def paint_mark(*, scale: int, theme: Theme) -> Image.Image:
    """Draw the bypass mark: a small glass box in the urgent colour with a still dot and BYPASS, on its shadow.

    The picture is ROOM larger than `mark_box` on every side.
    """
    left, top, right, bottom = mark_box(scale=scale)
    size = ((right - left) * scale, (bottom - top) * scale)
    image = _paint_glass(size, radius=theme.radius * scale, background=theme.background, border=theme.urgent, scale=scale)
    dot = paint_light(theme.urgent, active=False, phase=None, scale=scale)
    image.alpha_composite(dot, ((MARK_PAD - 7) * scale, (size[1] - dot.size[1]) // 2))
    font = load_font(MARK_SIZE, weight=650, scale=scale)
    _draw_tracked(image, "BYPASS", at=((MARK_PAD + 12) * scale, size[1] / 2), font=font, ink=(*theme.urgent, 255))
    shadowed = paint_shadow(right - left, bottom - top, scale=scale, radius=theme.radius).copy()
    shadowed.alpha_composite(image, (ROOM * scale, ROOM * scale))
    return shadowed


def wrap_words(words: list[str], *, room: float, width_of: Callable[[str], float]) -> tuple[tuple[int, ...], ...]:
    """Break `words` into lines that fit `room`, as numbers of the words; a word longer than a line gets one alone."""
    lines: list[list[int]] = [[]]
    used = 0.0
    space = width_of(" ")
    for index, word in enumerate(words):
        size = width_of(word)
        if lines[-1] and used + space + size > room:
            lines.append([])
            used = 0.0
        used += (space if lines[-1] else 0.0) + size
        lines[-1].append(index)
    return tuple(tuple(line) for line in lines) if lines[0] else ()


def settle_words(before: str, after: str) -> frozenset[int]:
    """Return the numbers of the words of `after` that a correction of `before` changed or added.

    New speech that only adds to the words changes nothing, so it shows at once, as in Mluva; only a revision settles.
    """
    if after.startswith(before):
        return frozenset()
    matcher = difflib.SequenceMatcher(a=before.split(), b=after.split(), autojunk=False)
    return frozenset(
        index for tag, _, _, start, end in matcher.get_opcodes() if tag != "equal" for index in range(start, end)
    )


def new_words(before: str, after: str) -> frozenset[int]:
    """Return the numbers of the whole words that `after` adds to `before`, when it only goes on from it.

    Letters added to the last word are no new word, and a revision of earlier words is `settle_words`' business.
    """
    if not after.startswith(before):
        return frozenset()
    return frozenset(range(len(before.split()), len(after.split())))


def _words_of(view: View) -> list[str]:
    """Return the words `view` shows: a result after the word Done, which the panel writes in its success colour."""
    if view.kind != "done":
        return (view.text or LABELS[view.kind]).split()
    text = view.text.strip()
    for prefix in ("Done:", "Done.", "Done"):
        text = text.removeprefix(prefix).strip()
    return ["Done", "·", *text.split()] if text else ["Done"]


def _text_weight(kind: str) -> int:
    return 400 if kind in ("hearing", "asking") else STATUS_WEIGHT


def _text_font(kind: str, scale: int) -> ImageFont.FreeTypeFont:
    return load_font(TEXT_SIZE, weight=_text_weight(kind), scale=scale)


@lru_cache(maxsize=4096)
def _length(word: str, *, weight: int, scale: int) -> float:
    """Return the width of `word` in logical pixels, once per word, as his words come again with each new partial."""
    return load_font(TEXT_SIZE, weight=weight, scale=scale).getlength(word) / scale


def _widest(words: list[str], rows: tuple[tuple[int, ...], ...], width_of: Callable[[str], float]) -> float:
    space = width_of(" ")
    return max((sum(width_of(words[i]) for i in row) + space * (len(row) - 1) for row in rows), default=0.0)


def _fit(width: float, floor: int) -> int:
    """Return `width` rounded up to a step of WIDTH_STEP, at least `floor` and MIN_WIDTH, at most MAX_WIDTH."""
    stepped = math.ceil(width / WIDTH_STEP) * WIDTH_STEP
    return min(MAX_WIDTH, max(MIN_WIDTH, floor, stepped))


def _cut(
    words: list[str], rows: tuple[tuple[int, ...], ...], *, limit: int, room: float, width_of: Callable[[str], float]
) -> tuple[list[str], tuple[tuple[int, ...], ...]]:
    """Keep the first `limit` lines of `rows`, ending the last kept one with an ellipsis where words were left out."""
    if len(rows) <= limit:
        return words, rows
    kept = list(rows[:limit])
    last = list(kept[-1])
    space = width_of(" ")
    while len(last) > 1 and sum(width_of(words[i]) for i in last) + space * (len(last) - 1) + width_of("…") > room:
        last.pop()
    words = [*words[: last[-1]], words[last[-1]] + "…"]
    kept[-1] = tuple(last)
    return words, tuple(kept)


def _button_width(name: str, scale: int) -> int:
    font = load_font(BUTTON_SIZE, weight=520, scale=scale)
    return max(MIN_BUTTON, math.ceil(font.getlength(BUTTONS[name]) / scale) + 2 * BUTTON_PAD)


def _place_buttons(sizes: dict[str, int], *, right: int, middle: float) -> tuple[tuple[str, Box], ...]:
    """Place the buttons from the right edge leftwards, Stop last and a little apart, centred on `middle`."""
    top = round(middle - BUTTON_HEIGHT / 2)
    placed: list[tuple[str, Box]] = []
    for name in reversed(list(sizes)):
        placed.append((name, (right - sizes[name], top, right, top + BUTTON_HEIGHT)))
        right -= sizes[name] + (STOP_GAP if name == "stop" else BUTTON_GAP)
    return tuple(reversed(placed))


def _paint_words(
    image: Image.Image, *, view: View, shape: Shape, scale: int, theme: Theme, motion: Motion, lifted: int
) -> None:
    """Write the last lines of the words from the top of the text area, a result's Done in the success colour.

    Corrected words settle up into place by SETTLE_DROP pixels, easing out; after a new line the lines glide up, and
    the line that leaves is cut off inside the border. `lifted` is how far a box that grew still sits lower.
    """
    font = _text_font(view.kind, scale)
    first = len(shape.rows) - shape.shown
    lift = motion.glide * LINE * scale
    top = PAD_Y * scale + lift
    if motion.glide > 0 and first > 0 and not motion.grew:
        first, top = first - 1, top - LINE * scale
    layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(layer)
    ink = (*theme.text, 255)
    sink = SETTLE_DROP * scale * (1 - motion.settle) ** 3
    arrived = 1 - (1 - motion.arrive) ** 3
    space = font.getlength(" ")
    for row, numbers in enumerate(shape.rows[first:]):
        y = top + row * LINE * scale + LINE * scale / 2
        x = TEXT_LEFT * scale
        if view.kind == "done" and first + row == 0:
            draw.text((x, y), shape.words[0], font=font, fill=(*theme.success, 255), anchor="lm")
            x += font.getlength(shape.words[0]) + space
            numbers = numbers[1:]
        if motion.changed or motion.fresh:
            for number in numbers:
                if number in motion.fresh:
                    fill = (*theme.text, round(255 * (ARRIVE_FROM + (1 - ARRIVE_FROM) * arrived)))
                    below = ARRIVE_DROP * scale * (1 - arrived) ** 2
                else:
                    fill, below = ink, sink if number in motion.changed else 0.0
                draw.text((x, y + below), shape.words[number], font=font, fill=fill, anchor="lm")
                x += font.getlength(shape.words[number]) + space
        elif numbers:
            draw.text((x, y), " ".join(shape.words[i] for i in numbers), font=font, fill=ink, anchor="lm")
    clip = (lifted + 2 * scale, image.size[1] - 2 * scale)
    image.alpha_composite(layer.crop((0, clip[0], image.size[0], clip[1])), (0, clip[0]))


def _paint_bar(image: Image.Image, *, level: float, scale: int, theme: Theme) -> None:
    """Draw the line along the box's foot that follows his voice, from the left as Mluva's does, in the accent colour."""
    length = round((image.size[0] - 2 * BAR_INSET * scale) * level)
    if length < 2 * scale:
        return
    top = image.size[1] - (BAR_INSET + BAR_HEIGHT) * scale
    box = [BAR_INSET * scale, top, BAR_INSET * scale + length - 1, top + BAR_HEIGHT * scale - 1]
    ImageDraw.Draw(image).rounded_rectangle(box, radius=scale, fill=(*theme.accent, 215))


def _paint_countdown(image: Image.Image, *, view: View, shape: Shape, scale: int, theme: Theme, now: float) -> None:
    """Draw Mluva's countdown ring left of the buttons, with the seconds until no answer counts as No.

    The ring is drawn at four times its size and shrunk, as Pillow draws arcs without smoothing.
    """
    font = load_font(BUTTON_SIZE, scale=scale)
    middle = (shape.height - PAD_Y - LINE / 2) * scale
    ink = (*theme.text, round(255 * DIM))
    remaining = max(0.0, view.deadline - now)
    size, big = 16 * scale, 64 * scale
    ring = Image.new("RGBA", (big, big), (0, 0, 0, 0))
    draw = ImageDraw.Draw(ring)
    box, width = [4 * scale, 4 * scale, big - 4 * scale, big - 4 * scale], 5 * scale
    draw.ellipse(box, outline=(*theme.text, 50), width=width)
    share = remaining / view.timeout
    if share > 0:
        draw.arc(box, start=-90, end=-90 + 360 * share, fill=ink, width=width)
    image.alpha_composite(ring.resize((size, size), Image.Resampling.LANCZOS), (TEXT_LEFT * scale, round(middle - size / 2)))
    text = f"{'Going on' if view.goes_on else 'No'} in {math.ceil(remaining)} s"
    ImageDraw.Draw(image).text(((TEXT_LEFT + 22) * scale, middle), text, font=font, fill=ink, anchor="lm")


@lru_cache(maxsize=64)
def _paint_surface(size: tuple[int, int], scale: int, theme: Theme) -> Image.Image:
    """Draw the box `size` device pixels large as glass in the popups' colour, with the theme's corners."""
    return _paint_glass(size, radius=theme.radius * scale, background=theme.background, border=theme.border, scale=scale)


def _rounded_mask(size: tuple[int, int], radius: int, *, inset: int = 0) -> Image.Image:
    """Return an 8-bit mask of a rounded rectangle `inset` pixels inside `size`, drawn at four times and shrunk."""
    big = Image.new("L", (size[0] * 4, size[1] * 4), 0)
    box = [inset * 4, inset * 4, size[0] * 4 - 1 - inset * 4, size[1] * 4 - 1 - inset * 4]
    ImageDraw.Draw(big).rounded_rectangle(box, radius=max(0, radius - inset) * 4, fill=255)
    return big.resize(size, Image.Resampling.BOX)


def _paint_glass(
    size: tuple[int, int], *, radius: int, background: RGB, border: RGB, scale: int
) -> Image.Image:
    """Draw frosted glass `size` device pixels large: the popups' colour, a sheen that fades down from the top, a
    hairline in the border colour and a brighter upper edge.

    It is translucent in itself, so that it reads over any window; where the compositor blurs what lies behind the
    surface, that shows through as frost.
    """
    width, height = size
    outer = _rounded_mask(size, radius)
    ring = ImageChops.subtract(outer, _rounded_mask(size, radius, inset=scale))
    down = np.linspace(0.0, 1.0, height)[:, None] * np.ones((1, width))

    def layer(rgb: RGB, alpha: np.ndarray) -> Image.Image:
        pixels = np.empty((height, width, 4), dtype=np.uint8)
        pixels[..., :3] = rgb
        pixels[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
        return Image.fromarray(pixels, "RGBA")

    body = np.asarray(outer, dtype=np.float64)
    image = layer(background, body * GLASS_ALPHA)
    image.alpha_composite(layer((255, 255, 255), body * SHEEN * np.clip(1 - down / SHEEN_REACH, 0, 1) ** 1.5))
    edge = np.asarray(ring, dtype=np.float64)
    image.alpha_composite(layer(border, edge * 0.9))
    image.alpha_composite(layer((255, 255, 255), edge * EDGE_LIGHT * np.clip(1 - down / 0.3, 0, 1) ** 2))
    return image


@lru_cache(maxsize=48)
def paint_shadow(width: int, height: int, *, scale: int, radius: int) -> Image.Image:
    """Draw the soft shadow of a box `width` by `height` logical pixels, outside the box only, on a picture ROOM larger
    on every side; the box goes on it at (ROOM, ROOM), and nothing of it shows through the glass."""
    box = (width * scale, height * scale)
    room = ROOM * scale
    size = (box[0] + 2 * room, box[1] + 2 * room)
    mask = _rounded_mask(box, radius * scale)
    solid = Image.new("L", size, 0)
    solid.paste(mask, (room, room + SHADOW_DOWN * scale))
    soft = solid.filter(ImageFilter.GaussianBlur(SHADOW_SIGMA * scale))
    hole = Image.new("L", size, 0)
    hole.paste(mask, (room, room))
    alpha = np.asarray(ImageChops.multiply(soft, ImageChops.invert(hole)), dtype=np.float64) * SHADOW_ALPHA
    pixels = np.zeros((size[1], size[0], 4), dtype=np.uint8)
    pixels[..., 3] = np.clip(alpha, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, "RGBA")


@lru_cache(maxsize=32)
def _paint_button(name: str, width: int, scale: int, theme: Theme, *, hover: bool) -> Image.Image:
    """Draw a flat button as Omarchy's shell does: a faint fill and a thin border in its ink, both lighter on hover."""
    ink = theme.urgent if name == "stop" else theme.accent if name == "yes" else theme.text
    fill, border = (0.08, 0.25) if hover else (0.04, 0.4)
    size = (width * scale, BUTTON_HEIGHT * scale)
    image = _paint_rounded(
        size,
        radius=theme.radius * scale,
        fill=(*ink, round(255 * fill)),
        border=(*ink, round(255 * border)),
        scale=scale,
    )
    font = load_font(BUTTON_SIZE, weight=520, scale=scale)
    ImageDraw.Draw(image).text((size[0] / 2, size[1] / 2), BUTTONS[name], font=font, fill=(*ink, 255), anchor="mm")
    return image


def _paint_rounded(
    size: tuple[int, int], *, radius: int, fill: tuple[int, ...], border: tuple[int, ...], scale: int
) -> Image.Image:
    """Draw a rectangle with a one-pixel border, its corners rounded at four times the size and shrunk when round."""
    if radius <= 0:
        image = Image.new("RGBA", size, fill)
        ImageDraw.Draw(image).rectangle([0, 0, size[0] - 1, size[1] - 1], outline=border, width=scale)
        return image
    big = Image.new("RGBA", (size[0] * 4, size[1] * 4), (0, 0, 0, 0))
    box = [0, 0, size[0] * 4 - 1, size[1] * 4 - 1]
    ImageDraw.Draw(big).rounded_rectangle(box, radius=radius * 4, fill=fill, outline=border, width=4 * scale)
    return big.resize(size, Image.Resampling.LANCZOS)


def _tracked_length(text: str, font: ImageFont.FreeTypeFont) -> float:
    """Return the width of `text` with the letters set a tenth of the size apart, as small capitals read best."""
    return sum(font.getlength(letter) for letter in text) + font.size * 0.1 * (len(text) - 1)


def _draw_tracked(
    image: Image.Image, text: str, *, at: tuple[float, float], font: ImageFont.FreeTypeFont, ink: tuple[int, ...]
) -> None:
    draw = ImageDraw.Draw(image)
    x, y = at
    for letter in text:
        draw.text((x, y), letter, font=font, fill=ink, anchor="lm")
        x += font.getlength(letter) + font.size * 0.1


@lru_cache(maxsize=1024)
def _paint_light(ink: RGB, active: bool, step: int | None, level_step: int, scale: int) -> Image.Image:
    size = LIGHT_SIZE * scale
    big = 4 * size
    phase = None if step is None else step / BREATH_STEPS * math.tau
    breath = -math.cos(phase) if active and phase is not None else 0.0
    level = level_step / LEVEL_STEPS if active else 0.0
    radius = (6.4 + 1.6 * breath - 1.6 * level * (1 + breath) / 2 + 3.0 * level if active else 3.0) * scale * 4
    angles = np.linspace(0, math.tau, 65)
    wobble = (
        (1 + 1.2 * level)
        * math.sin(phase) ** 2
        * (0.07 * np.sin(3 * angles + phase) + 0.035 * np.sin(5 * angles - 2 * phase))
        if active and phase is not None
        else np.zeros_like(angles)
    )
    xs, ys = (1 + wobble) * np.cos(angles), (1 + wobble) * np.sin(angles)
    centre = LIGHT_SIZE / 2 * scale * 4
    xs = centre + radius * (2 * (xs - xs.min()) / (xs.max() - xs.min()) - 1)
    ys = centre + radius * (2 * (ys - ys.min()) / (ys.max() - ys.min()) - 1)
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).polygon(list(zip(xs.tolist(), ys.tolist(), strict=True)), fill=255)
    shape = np.asarray(mask.resize((size, size), Image.Resampling.BOX), dtype=np.float64) / 255
    grid_y, grid_x = np.mgrid[0:size, 0:size] + 0.5
    glow_x, glow_y = (LIGHT_SIZE / 2 - 1.6) * scale, (LIGHT_SIZE / 2 - 2.0) * scale
    reach = np.hypot(grid_x - glow_x, grid_y - glow_y) / (radius / 4 * 1.1)
    alpha = np.interp(reach, [0.0, 0.64, 1.0], [0.84, 0.66, 0.12])
    pixels = np.zeros((size, size, 4), dtype=np.uint8)
    pixels[..., :3] = ink
    pixels[..., 3] = np.clip(shape * alpha * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels, "RGBA")
