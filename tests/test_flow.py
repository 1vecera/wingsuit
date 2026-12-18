"""Steps planned from one picture run without waiting, unless the target no longer looks as it did."""

import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from wingsuit.engine import KEPT_OUT, MOVED, TAKEN_OVER, Engine
from wingsuit.screen import Frame
from wingsuit.settle import Motion, find_change
from wingsuit.steps import parse


def picture(**squares: int) -> Frame:
    """Make a grey 200 x 100 picture with a brighter square at x = 50 (`left`) or x = 150 (`right`)."""
    pixels = np.full((100, 200, 3), 60, np.uint8)
    for name, level in squares.items():
        x = {"left": 50, "right": 150}[name]
        pixels[40:60, x - 10 : x + 10] = level
    return shown(pixels)


def shown(pixels: np.ndarray) -> Frame:
    """Make a frame that shows `pixels`."""
    return Frame.from_pixels(pixels, like=SimpleNamespace(at=0.0, serial=0), taken=0.0)


@pytest.fixture
def engine():
    """Give an engine without a compositor: it records input and shows the pictures it is given, the last one for good."""
    engine = Engine.__new__(Engine)
    engine.shown, engine.sent, engine.waits = [picture(left=200)], [], 0
    engine.frame = lambda: engine.shown.pop(0) if len(engine.shown) > 1 else engine.shown[0]
    engine._screen = SimpleNamespace(size=(200, 100), picture_size=(200, 100), from_logical=lambda box: (box, box))
    engine._connection = SimpleNamespace(roundtrip=lambda: None)
    engine._acting, engine._is_blocked = threading.RLock(), lambda: False
    engine._input = lambda step, cancel: engine.sent.append(step.line)
    engine._keyboard = SimpleNamespace(check_text=lambda text: None, check_combination=lambda combination: None)
    engine._focus_moves, engine._shortcut, engine._kept_out, engine._kept_out_raw = False, False, None, None
    engine._clicked_point, engine._clicked_on = None, None
    engine._scanned, engine._offset, engine._shifted = None, 0, None
    engine._wait_for_focus = lambda cancel: engine.sent.append("(focus)")

    def catch_up(cancel=None, *, expecting=False):
        engine.waits += 1

    engine.catch_up = catch_up
    return engine


def test_no_step_is_sent_while_the_user_has_the_desktop_and_a_wait_still_runs(engine):
    engine._is_blocked = lambda: True
    for line in ("click 50 50", "type hello", "key Return", "scroll 50 50 down 2"):
        outcome = engine.flow(parse(line), picture(left=200))
        assert (outcome.ok, outcome.note) == (False, TAKEN_OVER)
    assert engine.sent == []
    engine.act = lambda step, cancel=None: "waited"
    assert engine.flow(parse("wait 100"), picture(left=200)) == "waited"


def test_an_unchanged_target_is_clicked_without_waiting(engine):
    assert engine.flow(parse("click 50 50"), picture(left=200)).ok
    assert (engine.sent, engine.waits) == (["click 50 50"], 0)


def test_a_change_elsewhere_does_not_hold_up_a_click(engine):
    assert engine.flow(parse("click 50 50"), picture(left=200, right=250)).ok
    assert engine.waits == 0


def test_a_target_that_moved_away_is_not_clicked(engine):
    outcome = engine.flow(parse("click 150 50"), picture(right=200))
    assert (outcome.ok, outcome.note, engine.sent, engine.waits) == (False, MOVED, [], 1)


def test_a_white_menu_over_a_white_field_is_noticed_by_its_text(engine):
    field, menu = np.full((100, 200, 3), 255, np.uint8), np.full((100, 200, 3), 255, np.uint8)
    menu[46:56, 64:84] = 20
    engine.shown = [shown(menu)]
    assert engine.flow(parse("click 50 50"), shown(field)).note == MOVED


def test_a_target_that_comes_back_once_the_screen_settles_is_clicked(engine):
    engine.shown = [picture(), picture(left=200)]
    assert engine.flow(parse("click 50 50"), picture(left=200)).ok
    assert (engine.sent, engine.waits) == (["click 50 50"], 1)


def test_typing_needs_no_look_at_the_screen(engine):
    engine.shown = [picture(right=250)]
    assert engine.flow(parse("type hello"), picture()).ok
    assert engine.waits == 0


def test_keys_after_a_return_wait_for_it_to_take_effect(engine):
    """Return in LibreOffice's style box gives the focus back to the page only a moment later; keys before that are lost."""
    for line in (r"type Heading 1\n", "type Annual meeting", "key Return", "key ctrl+s", "type x"):
        assert engine.flow(parse(line), picture(left=200)).ok
    assert engine.sent == [r"type Heading 1\n", "(focus)", "type Annual meeting", "key Return", "(focus)", "key ctrl+s", "type x"]


def test_keys_wait_for_the_click_before_them_to_take_effect(engine):
    for line in ("click 50 50", "type 4", "type 2", "click 50 50", "click 50 50"):
        assert engine.flow(parse(line), picture(left=200)).ok
    assert engine.sent == ["click 50 50", "(focus)", "type 4", "type 2", "click 50 50", "click 50 50"]


def test_no_input_goes_into_the_kept_out_area(engine):
    engine.keep_out((100, 0, 200, 100))
    refused = engine.flow(parse("drag 50 50 150 50"), picture(left=200))
    assert (refused.ok, refused.note, engine.sent) == (False, KEPT_OUT, [])
    assert engine.flow(parse("click 50 50"), picture(left=200)).ok


def test_changes_in_the_kept_out_area_do_not_count():
    """The panel's own redraws must not hold up a settle; changes elsewhere in the same frame still count."""
    engine = Engine.__new__(Engine)
    engine._kept_out_raw, engine._busy, engine._motion = (0, 64, 200, 100), True, Motion((4, 7))
    old = np.zeros((100, 200), dtype=np.uint32)
    new = old.copy()
    new[70:90, 20:180] = 1
    new[10:20, 10:20] = 1
    change = engine._sort_change(find_change(new, old, within=(0, 0, 200, 100), at=1.0, serial=1))
    assert np.argwhere(change.tiles).tolist() == [[0, 0]]


def test_time_spent_waiting_for_the_screen_is_reported_apart(engine):
    def slow_catch_up(cancel=None):
        time.sleep(0.02)

    engine.catch_up = slow_catch_up
    engine.shown = [picture(), picture(left=200)]
    waited = engine.flow(parse("click 50 50"), picture(left=200))
    plain = engine.flow(parse("click 50 50"), picture(left=200))
    assert waited.waited_ms >= 20 and waited.ms >= waited.waited_ms
    assert plain.waited_ms == 0


def test_a_click_repeated_on_the_same_point_from_the_same_picture_is_not_refused(engine):
    """The first click changes its own button, such as Add to cart becoming Added; the second is meant all the same."""
    seen = picture(left=200)
    engine.shown = [picture(left=200), picture(left=120)]
    assert engine.flow(parse("click 50 50"), seen).ok
    assert engine.flow(parse("click 50 50"), seen).ok
    assert engine.sent == ["click 50 50", "click 50 50"]


def test_a_click_repeated_from_a_new_picture_or_after_another_step_is_still_guarded(engine):
    seen = picture(left=200)
    engine.shown = [picture(left=200), picture(left=120)]
    assert engine.flow(parse("click 50 50"), seen).ok
    assert engine.flow(parse("click 50 50"), picture(left=200)).note == MOVED
    assert engine.flow(parse("type x"), seen).ok
    assert engine.flow(parse("click 50 50"), seen).note == MOVED


def test_a_shortcut_before_the_next_picture_gets_the_whole_wait_for_its_window(engine):
    engine._motion = Motion((25, 40))
    assert engine.flow(parse("key ctrl+shift+s"), picture()).ok
    assert engine._reaction_tiles() > 25 * 40, "no change, however large, ends the wait early"
    assert engine.flow(parse("type x"), picture()).ok
    assert engine._reaction_tiles() == 40


def test_the_first_move_goes_by_way_of_the_pixel_beside_so_that_the_window_under_a_resting_cursor_hears_of_it():
    engine = Engine.__new__(Engine)
    moves = []
    engine._glide, engine._screen = 0.0, SimpleNamespace(picture_size=(200, 100))

    def move(point, *, size):
        moves.append(point)
        engine._pointer.position = point

    engine._pointer = SimpleNamespace(position=None, move=move)
    engine._move((100, 50))
    engine._move((100, 50))
    engine._move((199, 50))
    assert moves == [(101, 50), (100, 50), (100, 50), (199, 50)]
