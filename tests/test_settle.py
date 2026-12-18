"""The settle decision on made-up changes: real effects, dead clicks, carets and animations."""

import numpy as np

from wingsuit.settle import Motion, Settler, find_change

SHAPE = (10, 10)
BUTTON = (40, 40, 120, 60)
SPINNER = (200, 200, 220, 220)


def make_change(at, box):
    """Build a change that covers `box`."""
    old = np.zeros((320, 320), dtype=np.uint32)
    new = old.copy()
    new[box[1] : box[3], box[0] : box[2]] = 1
    return find_change(new, old, within=(0, 0, 320, 320), at=at, serial=0)


def settle(changes, *, moving=None, start=0.0, expect=0.0, reaction=0):
    """Feed changes as a live wait would and return when it ended and how."""
    still = np.zeros(SHAPE, dtype=np.bool_)
    moving = still if moving is None else moving
    settler = Settler(start, quiet=0.06, first=0.15, cap=1.5, moving=moving, expect=expect, reaction=reaction)
    for change in changes:
        if change.at >= settler.deadline():
            break
        settler.add(change)
    end = settler.deadline()
    return round(end - start, 3), settler.finish(end)


def test_change_box_and_tiles():
    """The box is exact even when the damage starts inside a tile."""
    old = np.zeros((100, 130), dtype=np.uint32)
    new = old.copy()
    new[70, 97:101] = 5
    change = find_change(new, old, within=(90, 65, 130, 100), at=1.0, serial=1)
    assert change.box == (97, 70, 101, 71)
    assert np.argwhere(change.tiles).tolist() == [[2, 3]]
    assert find_change(old, old, within=(0, 0, 130, 100), at=1.0, serial=2) is None


def test_effect_ends_after_quiet():
    """The wait ends 60 ms after the last change and reports the whole area."""
    ended, settled = settle([make_change(0.02, BUTTON), make_change(0.05, (10, 10, 20, 20))])
    assert ended == 0.11
    assert (settled.changed, settled.region, settled.reason) == (True, (10, 10, 120, 60), "quiet")


def test_no_effect_ends_early():
    """A change from before the action is not its effect."""
    ended, settled = settle([make_change(-0.01, BUTTON)])
    assert ended == 0.15
    assert (settled.changed, settled.region, settled.reason) == (False, None, "unchanged")


def test_running_spinner_is_not_an_effect():
    """A spinner that ran before the click neither counts as its effect nor holds up the wait."""
    motion = Motion(SHAPE)
    for i in range(60):
        motion.note_idle(make_change(i / 60, SPINNER))
    frames = [make_change(1 + i / 60, SPINNER) for i in range(1, 120)]
    ended, settled = settle(frames, moving=motion.moving(1.0), start=1.0)
    assert (ended, settled.changed) == (0.15, False)
    frames.insert(2, make_change(1.04, BUTTON))
    ended, settled = settle(frames, moving=motion.moving(1.0), start=1.0)
    assert (ended, settled.changed, settled.region) == (0.1, True, BUTTON)


def test_new_spinner_does_not_reach_the_cap():
    """A spinner that the action starts is recognised as endless after half a second."""
    ended, settled = settle([make_change(i / 60, SPINNER) for i in range(1, 120)])
    assert 0.5 < ended < 0.65
    assert (settled.changed, settled.reason) == (True, "moving")


def test_growing_change_stops_at_the_cap():
    """Changes that keep reaching new places run into the limit."""
    boxes = [(x * 32, y * 32, x * 32 + 8, y * 32 + 8) for y in range(10) for x in range(10)]
    ended, settled = settle([make_change((i + 1) / 60, box) for i, box in enumerate(boxes)])
    assert (ended, settled.reason) == (1.5, "cap")


def test_two_late_changes_are_not_motion():
    """A page that finishes loading after the last step must not hide the next click's effect."""
    motion = Motion(SHAPE)
    motion.note_idle(make_change(0.1, BUTTON))
    motion.note_idle(make_change(0.6, BUTTON))
    assert not motion.moving(0.7).any()


def test_caret_blinks_only_in_its_place():
    """A caret counts when it appears somewhere new, and not when it blinks there."""
    motion = Motion(SHAPE)
    caret, elsewhere = (50, 50, 51, 70), (90, 50, 91, 70)
    assert [motion.is_blink(make_change(at, caret)) for at in (0.0, 0.5, 1.0)] == [False, True, True]
    assert not motion.is_blink(make_change(1.1, elsewhere))
    assert not motion.is_blink(make_change(1.2, BUTTON))
    assert not motion.is_blink(make_change(9.0, caret))


def test_a_wait_for_a_reaction_looks_past_a_hover_to_the_menu():
    """A small change at once, then a menu 100 ms later: the expecting wait sees the menu, the plain one stops before."""
    hover, menu = make_change(0.01, (40, 40, 100, 60)), make_change(0.10, (32, 64, 288, 300))
    assert settle([hover, menu])[0] == 0.07
    ended, settled = settle([hover, menu], expect=0.4, reaction=10)
    assert (ended, settled.region) == (0.16, (32, 40, 288, 300))


def test_a_wait_for_a_reaction_ends_at_its_limit_when_only_a_small_change_comes():
    assert settle([make_change(0.01, BUTTON)], expect=0.4, reaction=10)[0] == 0.4
    assert settle([], expect=0.4, reaction=10)[1].reason == "unchanged"


def test_a_large_change_ends_the_wait_for_a_reaction_as_soon_as_it_rests():
    assert settle([make_change(0.02, (0, 0, 320, 320))], expect=0.4, reaction=10)[0] == 0.08
