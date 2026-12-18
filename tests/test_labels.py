"""A click may name its target by its label: found once on the screen it is clicked, anything else goes back."""

import shutil
import subprocess
import threading
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from wingsuit import engine as engine_module
from wingsuit.engine import MOVED, Engine
from wingsuit.labels import Word, find, read
from wingsuit.screen import Frame
from wingsuit.settle import Motion, Settled
from wingsuit.steps import parse


def word(text: str, left: int, *, top: int = 100, confidence: float = 90.0) -> Word:
    """Make a word 14 pixels tall whose width follows its length, as a 13-pixel UI font reads."""
    return Word(text=text, box=(left, top, left + 8 * len(text), top + 14), confidence=confidence)


def test_a_label_of_several_words_is_found_where_they_stand_together():
    words = [word("Choose", 100), word("Flexi", 156), word("Choose", 400), word("Saver", 456)]
    assert find(words, "Choose Flexi") == [(100, 100, 196, 114)]


def test_case_spaces_accents_and_punctuation_at_word_ends_do_not_count():
    assert find([word("Newnote", 100)], "New note") == [(100, 100, 156, 114)]
    assert find([word("Bicycle,", 100), word("60", 168), word("K¢", 188)], "Bicycle, 60 Kč")
    assert find([word("CONTINUE", 100)], "Continue")
    assert find([word("Novakova", 100)], "Nováková"), "a letter with an accent may be read without it"


def test_a_label_that_is_part_of_a_longer_one_is_not_found():
    assert find([word("Save", 100), word("As...", 136)], "Save") == [], "Save As is another command"
    assert find([word("Save", 100), word("As...", 300)], "Save") == [(100, 100, 132, 114)], "far apart: two labels"
    assert find([word("Add", 100), word("to", 128), word("cart", 148)], "Add to") == []


def test_a_single_letter_beside_a_label_is_taken_for_a_radio_or_box_not_a_word():
    assert find([word("O", 100), word("Window", 112)], "Window") == [(112, 100, 160, 114)]


def test_unsure_words_and_empty_labels_find_nothing():
    assert find([word("Continue", 100, confidence=20)], "Continue") == []
    assert find([word("Continue", 100)], " ") == []


def test_every_place_of_a_repeated_label_is_returned():
    rows = [word(text, 900, top=top) for top in (100, 160, 220) for text in ("Select",)]
    assert len(find(rows, "Select")) == 3


@pytest.mark.skipif(shutil.which("tesseract") is None, reason="Tesseract is not installed")
def test_light_text_on_a_dark_button_is_read_like_dark_text_on_a_light_page():
    image = Image.new("RGB", (1280, 800), (243, 245, 248))
    draw = ImageDraw.Draw(image)
    font = _load_sans(16)
    draw.text((190, 160), "Full name", fill=(28, 36, 48), font=font)
    draw.rounded_rectangle((190, 400, 300, 440), radius=6, fill=(11, 79, 138))
    draw.text((210, 410), "Continue", fill=(255, 255, 255), font=font)
    words = read(image)
    assert len(find(words, "Full name")) == 1
    (box,) = find(words, "Continue")
    assert 190 <= box[0] < box[2] <= 300 and 400 <= box[1] < box[3] <= 440


def frame(**bright: int) -> Frame:
    """Make a 200 x 100 picture with a bright square at x = 50 (`left`) or 150 (`right`), taken at moment 1."""
    pixels = np.full((100, 200, 3), 60, np.uint8)
    for name, level in bright.items():
        x = {"left": 50, "right": 150}[name]
        pixels[40:60, x - 10 : x + 10] = level
    return Frame.from_pixels(pixels, like=SimpleNamespace(at=1.0, serial=0), taken=1.0)


@pytest.fixture
def engine(monkeypatch):
    """Give an engine without a compositor whose screen reads as `engine.boxes` and reacts with `engine.tiles` tiles."""
    engine = Engine.__new__(Engine)
    engine.shown, engine.sent, engine.waits, engine.boxes, engine.tiles = [frame(left=200)], [], 0, [], 0
    engine.frame = lambda: engine.shown[0]
    engine._screen = SimpleNamespace(size=(200, 100), picture_size=(200, 100), from_logical=lambda box: (box, box))
    engine._connection = SimpleNamespace(roundtrip=lambda: None)
    engine._acting, engine._is_blocked = threading.RLock(), lambda: False
    engine._input = lambda step, cancel: engine.sent.append(f"{step.verb} {step.point[0]} {step.point[1]}")
    engine._keyboard = SimpleNamespace(check_text=lambda text: None, check_combination=lambda combination: None)
    engine._focus_moves, engine._shortcut, engine._kept_out, engine._kept_out_raw = False, False, None, None
    engine._clicked_point, engine._clicked_on, engine._acted_at = None, None, 0.0
    engine._scanned, engine._offset, engine._shifted = None, 0, None
    engine._motion = Motion((10, 20))

    def catch_up(cancel=None, *, expecting=False):
        engine.waits += 1
        return Settled(changed=True, region=None, ms=0.0, reason="quiet", tiles=engine.tiles)

    engine.catch_up = catch_up
    monkeypatch.setattr(engine_module.labels, "read", lambda image: [])
    monkeypatch.setattr(engine_module.labels, "find", lambda words, label: engine.boxes)
    return engine


def test_a_label_found_once_is_clicked_at_its_middle_without_waiting_when_nothing_ran_before(engine):
    engine.boxes = [(40, 45, 60, 55)]
    outcome = engine.flow(parse('click "Continue"'), frame(left=200))
    assert (outcome.ok, outcome.note, engine.sent, engine.waits) == (True, "found at 50 50", ["click 50 50"], 0)


def test_a_label_missing_or_shown_twice_is_not_clicked(engine):
    assert (
        engine.flow(parse('click "Continue"'), frame(left=200)).note
        == "no “Continue” on the screen, so nothing was clicked"
    )
    engine.boxes = [(40, 45, 60, 55), (140, 45, 160, 55)]
    outcome = engine.flow(parse('click "Continue"'), frame(left=200))
    assert outcome.note == "“Continue” is on the screen 2 times, so nothing was clicked"
    assert engine.sent == []


def test_after_steps_a_label_that_was_already_there_needs_a_screen_that_clearly_changed(engine):
    """The new page may not have come yet: a Continue at the same place would be the old page's."""
    engine.boxes, engine._acted_at = [(40, 45, 60, 55)], 2.0
    outcome = engine.flow(parse('click "Continue"'), frame(left=200))
    assert (outcome.ok, engine.sent, engine.waits) == (False, [], 1)
    assert "already there before the steps above" in outcome.note
    engine.tiles = 9  # of 200 tiles: a new page or a dialog
    assert engine.flow(parse('click "Continue"'), frame(left=200)).ok


def test_after_steps_a_label_in_a_place_that_changed_is_clicked_even_after_a_small_change(engine):
    """A menu that opened where the picture showed something else."""
    engine.boxes, engine._acted_at = [(140, 45, 160, 55)], 2.0
    engine.shown = [frame(left=200, right=250)]
    assert engine.flow(parse('right "New folder"'), frame(left=200)).ok
    assert engine.sent == ["right 150 50"]


def test_a_label_click_is_checked_against_the_screen_it_was_read_from(engine):
    engine.boxes = [(40, 45, 60, 55)]
    read_from, now = frame(left=200), frame()
    engine.shown = [read_from]

    def read_then_change(words, label):
        engine.shown = [now]
        return engine.boxes

    engine_module.labels.find = read_then_change
    outcome = engine.flow(parse('click "Continue"'), frame(left=200))
    assert (outcome.ok, outcome.note, engine.sent) == (False, MOVED, [])


def test_a_stop_while_the_screen_is_read_clicks_nothing(engine):
    engine.boxes, cancel = [(40, 45, 60, 55)], threading.Event()

    def read_while_stopped(image):
        cancel.set()
        return []

    engine_module.labels.read = read_while_stopped
    outcome = engine.flow(parse('click "Continue"'), frame(left=200), cancel)
    assert (outcome.ok, outcome.note, engine.sent) == (False, "cancelled", [])


def _load_sans(size: int) -> ImageFont.FreeTypeFont:
    """Load the desktop's sans-serif font through fontconfig, as pages use, or Pillow's own when there is none."""
    try:
        found = subprocess.run(["fc-match", "-f", "%{file}", "sans"], check=True, capture_output=True, text=True, timeout=2)
        return ImageFont.truetype(found.stdout, size)
    except (OSError, subprocess.SubprocessError):
        return ImageFont.load_default(size)
