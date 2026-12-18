"""Where the panel's surface sits and how the panel moves over time, without a compositor."""

import math

import numpy as np
import pytest

from wingsuit.outputs import Output
from wingsuit.panel import GUARD, MAX_WIDTH, RISE, ROOM, View, measure, surface_size
from wingsuit.window import Window, _Motion, _put, find_damage, to_view

WORDS = View(kind="hearing", text="open the terminal")
DONE = View(kind="done", text="Open the terminal")
WORKING = View(kind="working", text="Click “Book”", stop=True)


def frame(motion, view, now):
    return motion.frame(view, measure(view, scale=1, floor=motion.floor(view)), now=now)


@pytest.mark.parametrize(
    ("mode", "scale", "logical"),
    [((1920, 1200), 1, None), ((3840, 2400), 2, (1920, 1200)), ((3840, 2400), 2, None), ((2560, 1600), 2, (1600, 1000))],
)
@pytest.mark.parametrize("bypass", [False, True])
def test_the_panel_box_is_in_logical_pixels_at_any_scale(mode, scale, logical, bypass):
    """At scale 1.6 the output says scale 2, so only xdg-output's logical size puts the box where the panel is."""
    window = Window.__new__(Window)
    window._output, window._bypass = Output(mode=mode, scale=scale, logical=logical), bypass
    width, height = logical or (mode[0] // scale, mode[1] // scale)
    surface_width, surface_height = surface_size(bypass=bypass)
    left, top = (width - surface_width) // 2 + ROOM, height - surface_height + ROOM
    assert window.box == (left - GUARD, top - GUARD, left + MAX_WIDTH + GUARD, height), "the shadow is not kept clear"


def test_the_planners_tones_become_views_with_stop_only_while_work_runs():
    assert to_view("Click “Book”", "working") == View(kind="working", text="Click “Book”", stop=True)
    assert to_view("Done: booked", "done") == View(kind="done", text="Done: booked")
    assert to_view("Stopped", "stopped").stop is False


def test_his_words_rise_into_place_and_nothing_left_sinks_away():
    motion = _Motion(moves=True)
    first, later = frame(motion, WORDS, 0.0), frame(motion, WORDS, 0.05)
    assert 0.5 < first.alpha < later.alpha < 1 and RISE > first.drop > later.drop > 0
    risen = frame(motion, WORDS, 0.2)
    assert (risen.alpha, risen.drop) == (1.0, 0.0)
    frame(motion, DONE, 1.0)
    going = frame(motion, View(), 3.0)
    assert going.alpha == 1.0 and motion.drawn[0] == DONE
    assert 0 < frame(motion, View(), 3.1).alpha < 1
    assert frame(motion, View(), 3.3).alpha == 0.0


def test_new_words_bring_a_sinking_panel_back_at_once():
    motion = _Motion(moves=True)
    frame(motion, DONE, 0.0)
    frame(motion, View(), 1.0)
    back = frame(motion, WORDS, 1.1)
    assert (back.alpha, back.drop) == (1.0, 0.0) and motion.drawn[0] == WORDS


def test_work_shows_at_once_and_nothing_moves_while_it_runs():
    motion = _Motion(moves=True)
    shown = frame(motion, WORKING, 0.0)
    assert (shown.alpha, shown.drop, shown.breath) == (1.0, 0.0, None)
    assert motion.pause(WORKING, now=0.5) is None
    heard = View(kind="hearing", text="no, the other one", stop=True)
    assert frame(motion, heard, 1.0).breath is None and motion.pause(heard, now=1.5) is None


def test_the_light_breathes_only_while_he_speaks_and_no_work_runs():
    motion = _Motion(moves=True)
    frame(motion, WORDS, 0.0)
    assert frame(motion, WORDS, 0.85).breath == pytest.approx(math.pi / 2)
    assert motion.pause(WORDS, now=2.0) == pytest.approx(1 / 20)
    assert frame(motion, WORKING, 3.0).breath is None


def test_a_corrected_word_settles_and_a_new_line_glides_in():
    motion = _Motion(moves=True)
    frame(motion, View(kind="hearing", text="open the term in all"), 0.0)
    settling = frame(motion, View(kind="hearing", text="open the terminal"), 1.0)
    assert settling.changed == {2} and settling.settle == 0.0
    assert frame(motion, View(kind="hearing", text="open the terminal"), 1.2).settle == 1.0
    long = " ".join(["and then the next thing"] * 8)
    gliding = frame(motion, View(kind="hearing", text=f"open the terminal {long}"), 2.0)
    assert gliding.glide == 1.0 and gliding.grew


def test_with_the_desktops_animations_off_nothing_moves():
    motion = _Motion(moves=False)
    assert frame(motion, View(kind="hearing", text="open the term in all"), 0.0) == frame(motion, WORDS, 0.0)
    corrected = frame(motion, View(kind="hearing", text="open the terminal"), 1.0)
    assert (corrected.alpha, corrected.breath, corrected.changed) == (1.0, None, frozenset())
    assert frame(motion, View(), 2.0).alpha == 0.0 and motion.pause(View(), now=2.0) is None


def test_a_change_is_damaged_only_where_its_pixels_differ():
    before = np.zeros((20, 30, 4), np.uint8)
    after = before.copy()
    assert find_damage(before, after) is None
    after[5:7, 10:13] = 255
    assert find_damage(before, after) == (10, 5, 13, 7)


def test_the_light_and_the_line_follow_his_voice_up_quickly_and_let_go_slowly():
    voice = [0.0]
    motion = _Motion(moves=True, level=lambda: voice[0])
    assert frame(motion, WORDS, 0.0).level == 0.0
    voice[0] = 1.0
    up = frame(motion, WORDS, 0.05).level
    assert 0.5 < up < 1.0, "a voice that starts is followed within a few hundredths of a second"
    assert frame(motion, WORDS, 0.4).level == 1.0
    voice[0] = 0.0
    down = frame(motion, WORDS, 0.45).level
    assert 0.7 < down < 1.0, "and is let go of more slowly"
    assert frame(motion, WORDS, 1.5).level == 0.0
    assert frame(motion, WORDS, 2.5).level == 0.0 and motion.pause(WORDS, now=2.5) == pytest.approx(1 / 20)
    voice[0] = 0.6
    frame(motion, WORDS, 2.6)
    assert motion.pause(WORDS, now=2.6) == pytest.approx(1 / 30), "frames come at the pace his voice needs"


def test_his_voice_moves_nothing_while_work_runs_or_with_animations_off_or_without_a_level():
    heard = View(kind="hearing", text="no, the other one", stop=True)
    for motion, view in (
        (_Motion(moves=True, level=lambda: 1.0), heard),
        (_Motion(moves=True, level=lambda: 1.0), WORKING),
        (_Motion(moves=False, level=lambda: 1.0), WORDS),
        (_Motion(moves=True), WORDS),
    ):
        assert frame(motion, view, 0.0).level is None and frame(motion, view, 0.2).level is None


def test_the_level_is_asked_only_while_his_words_show_and_no_work_runs():
    asked = []
    motion = _Motion(moves=True, level=lambda: asked.append(1) or 0.5)
    frame(motion, View(), 0.0)
    frame(motion, WORKING, 0.1)
    assert asked == []
    frame(motion, WORDS, 0.2)
    assert asked == [1]


def test_new_words_arrive_and_letters_added_to_the_last_one_do_not():
    motion = _Motion(moves=True)
    first = frame(motion, View(kind="hearing", text="open"), 0.0)
    assert first.fresh == {0} and first.arrive == 0.0
    midway = frame(motion, View(kind="hearing", text="open"), 0.08)
    assert midway.fresh == {0} and 0 < midway.arrive < 1
    assert frame(motion, View(kind="hearing", text="open"), 0.2).fresh == frozenset()
    grown = frame(motion, View(kind="hearing", text="open the"), 0.3)
    assert grown.fresh == {1}
    letters = frame(motion, View(kind="hearing", text="open the t"), 0.5)
    assert letters.fresh == {2}, "a word begun is a new word"
    longer = frame(motion, View(kind="hearing", text="open the te"), 0.55)
    assert longer.fresh == {2} and longer.arrive == pytest.approx(0.05 / 0.16), "its further letters do not start it again"
    assert frame(motion, View(kind="hearing", text="open the ter"), 0.8).fresh == frozenset()


def test_words_spoken_while_work_runs_arrive_at_once_and_with_animations_off_too():
    heard = View(kind="hearing", text="no, the other one", stop=True)
    for motion, view in ((_Motion(moves=True), heard), (_Motion(moves=False), WORDS)):
        assert frame(motion, view, 0.0).fresh == frozenset() and frame(motion, view, 0.1).arrive == 1.0


def test_a_picture_goes_into_the_buffer_in_place_or_over_what_is_there_and_is_cut_to_it():
    buffer = np.zeros((4, 6, 4), dtype=np.uint8)
    buffer[..., :] = (10, 10, 10, 255)
    half = np.zeros((2, 2, 4), dtype=np.uint8)
    half[..., :] = (100, 0, 0, 128)
    assert _put(buffer, half, 1, 1, over=True) == (1, 1, 3, 3)
    assert tuple(buffer[1, 1]) == (100 + 10 * 127 // 255, 4, 4, 255)
    assert _put(buffer, half, 4, 3, over=False) == (4, 3, 6, 4), "cut to the buffer's edge"
    assert tuple(buffer[3, 5]) == (100, 0, 0, 128) and tuple(buffer[0, 0]) == (10, 10, 10, 255)
    assert _put(buffer, half, 9, 9, over=True) is None
