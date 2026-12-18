"""The screen keeps the page a large change replaced, once for each switch, and nothing for typing or the pointer."""

import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from wingsuit.engine import Engine
from wingsuit.outputs import Output
from wingsuit.screen import Screen

SIDE = 320
"""Side of the made-up screen: ten by ten tiles."""


@pytest.fixture
def screen():
    """Give a screen without a compositor that publishes whatever picture `show` puts in its buffer."""
    screen = Screen.__new__(Screen)
    screen.size, screen.changed, screen.changes = (SIDE, SIDE), threading.Condition(), deque()
    screen.replaced, screen.sort_change = deque(maxlen=4), lambda change: change
    screen._output = Output(mode=(SIDE, SIDE))
    screen._tile = 32
    screen._views = [np.zeros((SIDE, SIDE), np.uint32), np.zeros((SIDE, SIDE), np.uint32)]
    screen._newest, screen._filling, screen._format, screen._order = np.zeros((0, 0), np.uint32), 0, 1, "BGRX"
    screen._serial, screen._at, screen._large, screen._drawn_at, screen._damage = 0, 0.0, False, None, []
    show(screen, {})
    return screen


def show(screen: Screen, boxes: dict[tuple[int, int, int, int], int]) -> None:
    """Draw the boxes, each in its own value, on an empty picture and publish it as the next frame."""
    picture = np.zeros((SIDE, SIDE), np.uint32)
    for (left, top, right, bottom), value in boxes.items():
        picture[top:bottom, left:right] = value
    screen._views[screen._filling][:] = picture
    screen._publish()


PAGE_ONE = {(10, 10, 200, 200): 1}
PAGE_TWO = {(10, 10, 200, 200): 2}


def test_new_page_keeps_the_last_look_of_the_page_it_replaced(screen):
    show(screen, PAGE_ONE)
    show(screen, {**PAGE_ONE, (220, 10, 230, 20): 3})  # a few characters typed
    show(screen, PAGE_TWO)
    assert len(screen.replaced) == 1
    at, frame = screen.replaced[0]
    assert frame.serial == 3 and at == screen._at
    assert frame.raw.view(np.uint32)[15, 225, 0] == 3, "the page as it looked last, typing included"


def test_typing_and_a_far_pointer_jump_keep_nothing(screen):
    show(screen, PAGE_ONE)
    show(screen, {**PAGE_ONE, (220, 10, 230, 20): 3})
    show(screen, {**PAGE_ONE, (300, 300, 310, 310): 3})  # a label that follows the pointer: a large box, two tiles
    assert not screen.replaced


def test_animated_switch_keeps_only_the_page_before_it(screen):
    show(screen, PAGE_ONE)
    show(screen, {**PAGE_ONE, (220, 10, 230, 20): 3})
    for value in range(2, 6):  # a page that fades in over four frames
        show(screen, {(10, 10, 200, 200): value})
    assert [frame.serial for _, frame in screen.replaced] == [3]
    show(screen, {(10, 10, 200, 200): 5, (250, 250, 255, 255): 1})
    show(screen, PAGE_ONE)
    assert [frame.serial for _, frame in screen.replaced] == [3, 8], "after a small change a switch counts again"


def test_engine_gives_the_pages_left_after_a_moment():
    engine = Engine.__new__(Engine)
    engine._screen = SimpleNamespace(changed=threading.Condition(), replaced=deque([(1.0, "one"), (2.0, "two")]))
    assert engine.replaced(1.5) == ["two"]
