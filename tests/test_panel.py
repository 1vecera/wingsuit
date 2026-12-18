"""How the panel lays out and draws each view, without a compositor."""

import math
import time
from dataclasses import replace

import numpy as np
import pytest

from wingsuit.panel import (
    GLASS_ALPHA,
    LINE,
    MAX_WIDTH,
    ROOM,
    SHADOW_ALPHA,
    Motion,
    View,
    find_button,
    mark_box,
    measure,
    new_words,
    paint,
    paint_light,
    paint_mark,
    paint_shadow,
    place,
    settle_words,
    surface_size,
)
from wingsuit.theme import DARK
from wingsuit.window import find_buttons

QUESTION = View(kind="asking", text="Book the table for Jana Nováková?", stop=True, deadline=time.monotonic() + 9)
DICTATION = " ".join(["Dear Jana, thank you for the photos from Saturday, they came out really well."] * 4)


def centre(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


@pytest.mark.parametrize(
    ("view", "buttons"),
    [
        (View(kind="hearing", text="open the terminal"), []),
        (View(kind="hearing", text="no, the other one", stop=True), ["stop"]),
        (View(kind="working", text="Click “Book”", stop=True), ["stop"]),
        (QUESTION, ["yes", "no", "stop"]),
        (View(kind="done", text="Open wikipedia.org"), []),
    ],
)
def test_stop_is_there_while_something_runs_and_yes_and_no_only_while_asking(view, buttons):
    assert [name for name, _ in measure(view, scale=1).buttons] == buttons


def test_stop_stays_in_one_place_for_the_whole_run_whatever_the_panel_says():
    running = [
        View(kind="working", text="Working: open Firefox", stop=True),
        View(kind="working", text="Type “a much longer line of text than the first one, cut short”", stop=True),
        View(kind="hearing", text="no, the browser", stop=True),
        View(kind="hearing", text=DICTATION, stop=True),
        QUESTION,
    ]
    for bypass in (False, True):
        places = {find_buttons(view, output=(1920, 1200), bypass=bypass)["stop"] for view in running}
        assert len(places) == 1


def test_a_short_request_takes_one_line_and_a_dictation_grows_to_four_lines_then_scrolls():
    short = measure(View(kind="hearing", text="open the terminal"), scale=2)
    long = measure(View(kind="hearing", text=DICTATION), scale=2)
    assert (short.shown, len(short.rows)) == (1, 1) and short.width < MAX_WIDTH / 2
    assert long.shown == 4 < len(long.rows) and long.width == MAX_WIDTH
    assert long.height - short.height == 3 * LINE


def test_his_box_only_grows_while_he_speaks_and_steps_rather_than_twitching():
    first = measure(View(kind="hearing", text="open the terminal and"), scale=1)
    revised = measure(View(kind="hearing", text="open the term"), scale=1, floor=first.width)
    assert revised.width == first.width and first.width % 24 == 0


def test_a_long_status_or_result_is_cut_short_with_an_ellipsis():
    working = measure(View(kind="working", text=DICTATION, stop=True), scale=1)
    result = measure(View(kind="done", text=DICTATION), scale=1)
    assert len(working.rows) == 1 and working.words[-1].endswith("…")
    assert len(result.rows) == 2 and result.words[:2] == ("Done", "·") and result.words[-1].endswith("…")


@pytest.mark.parametrize("button", ["yes", "no", "stop"])
def test_a_press_finds_the_button_under_it_and_nothing_beside(button):
    shape = measure(QUESTION, scale=1)
    box = dict(shape.buttons)[button]
    assert find_button(centre(box), shape) == button
    assert find_button((box[0] - 3, box[1] - 3), shape) == ""
    assert find_button(centre(box), measure(View(kind="hearing", text="hello"), scale=1)) == ""


@pytest.mark.parametrize("scale", [1, 2])
def test_the_box_is_translucent_glass_and_the_rest_of_the_surface_has_room_for_the_shadow(scale):
    view = View(kind="working", text="Press F11", stop=True)
    shape = measure(view, scale=scale)
    pixels = np.asarray(paint(view, shape, scale=scale, now=0.0, theme=DARK))
    assert pixels.shape == (shape.height * scale, shape.width * scale, 4)
    middle = shape.width * scale // 2
    top, foot = int(pixels[3 * scale, middle, 3]), int(pixels[-4 * scale, middle, 3])
    assert 255 * GLASS_ALPHA - 2 <= foot < top < 255 * 0.9, "translucent, a little fuller at the top where the sheen is"
    left, top = place(shape, bypass=False)
    width, height = surface_size(bypass=False)
    assert left > 0 and top > 0 and left + shape.width < width and top + shape.height < height


def test_a_result_says_done_in_the_success_colour():
    view = View(kind="done", text="Done: Booked the table")
    pixels = np.asarray(paint(view, measure(view, scale=2), scale=2, now=0.0, theme=DARK))
    success = np.all(pixels[..., :3] == DARK.success, axis=2) & (pixels[..., 3] > 200)
    assert success[:, 60:].sum() > 100


def test_the_bypass_mark_sits_below_the_box_without_touching_it():
    shape = measure(View(kind="hearing", text="open the terminal"), scale=2)
    left, top = place(shape, bypass=True)
    mark = mark_box(scale=2)
    assert top + shape.height < mark[1] and mark[3] <= surface_size(bypass=True)[1]
    assert mark[0] > left and mark[2] < left + shape.width


def test_the_light_swells_as_it_breathes_and_is_a_small_dot_while_idle():
    area = lambda image: int((np.asarray(image)[..., 3] > 20).sum())
    exhaled = paint_light(DARK.urgent, active=True, phase=0.0, scale=2)
    inhaled = paint_light(DARK.urgent, active=True, phase=math.pi, scale=2)
    idle = paint_light(DARK.urgent, active=False, phase=None, scale=2)
    assert area(idle) < area(exhaled) < area(inhaled)


def test_only_a_correction_settles_and_new_speech_shows_at_once():
    assert settle_words("open the", "open the terminal") == frozenset()
    assert settle_words("open the term in all", "open the terminal") == {2}


def test_the_shadow_is_soft_lies_outside_the_box_and_stays_below_what_a_blurring_compositor_leaves_out():
    shadow = np.asarray(paint_shadow(200, 40, scale=2, radius=0))[..., 3].astype(int)
    assert shadow.shape == ((40 + 2 * ROOM) * 2, (200 + 2 * ROOM) * 2)
    inside = shadow[ROOM * 2 : (ROOM + 40) * 2, ROOM * 2 : (ROOM + 200) * 2]
    assert inside.max() == 0, "nothing of the shadow shows through the glass"
    assert shadow.max() <= 0.3 * 255, "ignore_alpha = 0.3 would blur the shadow with the box"
    middle = shadow.shape[1] // 2
    above, below = shadow[ROOM * 2 - 2, middle], shadow[(ROOM + 40) * 2 + 2, middle]
    assert 0 < above < below <= round(255 * SHADOW_ALPHA), "softer above the box than below it, where it falls"
    assert shadow[0, middle] == 0 and shadow[-1, middle] <= 2 and shadow[:, 0].max() <= 2, "it fades out within ROOM"


def test_the_glass_is_whiter_at_its_top_and_has_a_brighter_upper_edge():
    view = View(kind="hearing", text="open the terminal")
    shape = measure(view, scale=2)
    pixels = np.asarray(paint(view, shape, scale=2, now=0.0, theme=DARK)).astype(int)
    middle = pixels.shape[1] - 30
    assert pixels[4, middle, :3].mean() > pixels[-6, middle, :3].mean(), "the sheen lightens the top"
    assert pixels[0, middle, :3].mean() > pixels[-1, middle, :3].mean(), "and the upper hairline is brighter than the lower"


def test_the_bypass_mark_comes_with_its_shadow_and_fits_the_room_below_it():
    mark = paint_mark(scale=2, theme=DARK)
    left, top, right, bottom = mark_box(scale=2)
    assert mark.size == ((right - left + 2 * ROOM) * 2, (bottom - top + 2 * ROOM) * 2)
    assert bottom + ROOM <= surface_size(bypass=True)[1]


def test_his_voice_swells_the_light_and_the_line_at_the_foot_of_the_box_and_nothing_else_moves_it():
    view = View(kind="hearing", text="open the terminal")
    shape = measure(view, scale=2)
    quiet, loud = (
        np.asarray(paint_light(DARK.urgent, active=True, phase=math.pi, level=level, scale=2))[..., 3].astype(int)
        for level in (0.0, 1.0)
    )
    assert loud.sum() > quiet.sum() * 1.3 and (loud > 0).sum() > (quiet > 0).sum()
    plain = np.asarray(paint(view, shape, scale=2, now=0.0, theme=DARK, light=False)).astype(int)
    heard = np.asarray(paint(view, shape, scale=2, now=0.0, theme=DARK, light=False, motion=Motion(level=0.5))).astype(int)
    foot = heard[-8:-4, :, :] != plain[-8:-4, :, :]
    columns = np.flatnonzero(foot.any(axis=(0, 2)))
    assert columns.size and 0.45 < (columns[-1] - columns[0]) / plain.shape[1] < 0.55, "half the box's width at half the level"
    assert (heard[:-12] == plain[:-12]).all(), "the rest of the box is as it was"


def test_new_words_arrive_dim_and_a_little_low_then_settle_into_the_text():
    view = View(kind="hearing", text="open the terminal")
    shape = measure(view, scale=2)
    kwargs = {"scale": 2, "now": 0.0, "theme": DARK, "light": False}
    done = np.asarray(paint(view, shape, **kwargs)).astype(int)
    first = np.asarray(paint(view, shape, motion=Motion(fresh=frozenset({2}), arrive=0.0), **kwargs)).astype(int)
    last = np.asarray(paint(view, shape, motion=Motion(fresh=frozenset({2}), arrive=1.0), **kwargs)).astype(int)
    blank = replace(shape, words=(*shape.words[:2], " "))
    without = np.asarray(paint(view, blank, **kwargs)).astype(int)
    assert first[..., :3].sum() < done[..., :3].sum(), "the word is dimmer as it starts"
    assert (first != without).any() and (first[..., :3].sum() > without[..., :3].sum()), "but it is there at once"
    assert (last == done).all()


def test_only_whole_new_words_arrive_not_letters_added_to_the_last_one_nor_a_revision():
    assert new_words("", "Open") == frozenset({0})
    assert new_words("Open the", "Open the terminal") == frozenset({2})
    assert new_words("Open th", "Open the") == frozenset()
    assert new_words("Open the term in all", "Open the terminal") == frozenset()
    assert new_words("open", "open") == frozenset()
