"""On a HiDPI screen the planner sees the logical picture, and every point and box converts between it and the output."""

import threading
from collections import deque
from types import SimpleNamespace

import numpy as np
import pytest

from wingsuit.desktop import HyprDesktop
from wingsuit.engine import Engine
from wingsuit.hyprland import AppWindow
from wingsuit.outputs import MAX_EDGE, MAX_TOKENS, TOKEN_SIDE, Output, fit_picture
from wingsuit.screen import Frame, Screen
from wingsuit.settle import TILE, Change, Motion, find_change


def tokens(size: tuple[int, int]) -> int:
    return -(-size[0] // TOKEN_SIDE) * -(-size[1] // TOKEN_SIDE)


def fits(size: tuple[int, int]) -> bool:
    return tokens(size) <= MAX_TOKENS and max(-(-side // TOKEN_SIDE) * TOKEN_SIDE for side in size) <= MAX_EDGE


@pytest.mark.parametrize("size", [(1920, 1200), (1916, 1172), (2560, 1440), (1280, 800)])
def test_a_picture_that_fits_the_model_keeps_its_size(size):
    assert fit_picture(*size) == size


@pytest.mark.parametrize("size", [(3840, 2400), (2560, 1600), (3840, 2160), (1200, 3000)])
def test_a_larger_picture_shrinks_to_the_largest_size_the_model_takes_whole(size):
    width, height = fit_picture(*size)
    assert fits((width, height))
    assert not fits((width + 1, round((width + 1) * size[1] / size[0])))
    assert abs(width / height - size[0] / size[1]) < 0.01


def test_the_logical_size_comes_from_xdg_output_or_else_from_the_whole_number_scale():
    assert Output(mode=(2560, 1600), scale=2, logical=(1600, 1000)).logical_size == (1600, 1000)
    assert Output(mode=(3840, 2400), scale=2).logical_size == (1920, 1200)
    assert Output(mode=(1920, 1200)).logical_size == (1920, 1200)


def make_raw(pixels: np.ndarray) -> np.ndarray:
    """Turn height x width x RGB into the BGRX bytes a capture holds."""
    raw = np.zeros((*pixels.shape[:2], 4), np.uint8)
    raw[..., :3] = pixels[..., ::-1]
    return raw


def test_a_picture_pixel_at_scale_two_is_the_mean_of_the_four_it_covers():
    rng = np.random.default_rng(1)
    full = rng.integers(0, 256, (8, 12, 3), dtype=np.uint8)
    frame = Frame(make_raw(full), "BGRX", 0.0, 1, size=(6, 4))
    means = full.reshape(4, 2, 6, 2, 3).mean(axis=(1, 3))
    assert frame.pixels.shape == (4, 6, 3)
    assert np.abs(frame.pixels.astype(float) - means).max() <= 1


@pytest.mark.parametrize("size", [(6, 4), (8, 5), (12, 8)])
def test_an_area_reads_the_same_as_the_whole_picture_without_making_it(size):
    rng = np.random.default_rng(2)
    full = np.repeat(np.repeat(rng.integers(0, 256, (4, 6, 3), dtype=np.uint8), 2, axis=0), 2, axis=1)
    alone = Frame(make_raw(full), "BGRX", 0.0, 1, size=size)
    whole = Frame(make_raw(full), "BGRX", 0.0, 1, size=size)
    box = (1, 1, size[0] - 1, size[1] - 1)
    area = alone.area(box)
    assert "pixels" not in alone.__dict__, "an area alone must not make the whole picture"
    assert area.shape == (box[3] - box[1], box[2] - box[0], 3)
    if size == (6, 4) or size == (12, 8):
        assert np.array_equal(area, whole.pixels[1:-1, 1:-1])


@pytest.fixture
def screen():
    """Give a 3840 x 2400 screen at scale 2 without a compositor."""
    screen = Screen.__new__(Screen)
    screen.size, screen._output = (3840, 2400), Output(mode=(3840, 2400), scale=2, logical=(1920, 1200))
    return screen


def test_the_picture_is_the_logical_size_and_boxes_convert_outwards(screen):
    assert screen.picture_size == (1920, 1200)
    assert screen.to_picture((101, 51, 203, 99)) == (50, 25, 102, 50)
    assert screen.from_logical((640, 1100, 1280, 1200)) == ((640, 1100, 1280, 1200), (1280, 2200, 2560, 2400))


def test_a_huge_logical_screen_gets_a_smaller_picture_and_boxes_follow_it():
    screen = Screen.__new__(Screen)
    screen.size, screen._output = (3840, 2160), Output(mode=(3840, 2160), scale=1)
    width, height = screen.picture_size
    assert width < 3840 and tokens((width, height)) <= MAX_TOKENS
    picture_box, raw_box = screen.from_logical((1920, 1080, 3840, 2160))
    assert raw_box == (1920, 1080, 3840, 2160)
    assert picture_box[0] == width // 2 and picture_box[2:] == (width, height)


def test_the_panel_is_kept_out_in_the_picture_for_points_and_in_the_output_for_changes(screen):
    engine = Engine.__new__(Engine)
    engine._screen, engine._busy, engine._motion = screen, True, Motion((75, 120))
    engine.keep_out((640, 1100, 1280, 1200))
    assert engine._kept_out == (640, 1100, 1280, 1200)
    assert engine._kept_out_raw == (1280, 2200, 2560, 2400)
    old = np.zeros((2400, 3840), np.uint32)
    new = old.copy()
    new[2300:2350, 1500:1600] = 1  # the panel redraws
    change = engine._sort_change(find_change(new, old, within=(0, 0, 3840, 2400), at=1.0, serial=1))
    assert not change.tiles.any()


def test_a_settle_reports_what_changed_in_the_picture(screen):
    engine = Engine.__new__(Engine)
    screen.changed, screen.changes = threading.Condition(), deque()
    engine._screen, engine._busy, engine._motion = screen, False, Motion((75, 120))
    engine._connection = SimpleNamespace(error=None)
    old = np.zeros((2400, 3840), np.uint32)
    new = old.copy()
    new[400:600, 1000:1400] = 1
    screen.changes.append(find_change(new, old, within=(0, 0, 3840, 2400), at=5.0, serial=1))
    settled = engine._settle(4.9, quiet=0.0, first=0.0, cap=0.0)
    left, top, right, bottom = settled.region
    assert 480 <= left <= 500 and 180 <= top <= 200 and 700 <= right <= 720 and 300 <= bottom <= 320


def test_live_scrolling_happens_under_the_pointer_in_picture_pixels():
    flows = []
    hyprland = SimpleNamespace(
        monitor=lambda: ((0, 0), (1920, 1200)),
        active=lambda: AppWindow(address="0xa", app="chromium", title="", pid=1, workspace=1, focus_order=0,
                                 at=(10, 10), size=(1900, 1180)),
        cursor=lambda: (480, 300),
    )
    hands = SimpleNamespace(size=(1920, 1200), frame=lambda: None, flow=lambda step, seen: flows.append(step.line))
    HyprDesktop(hyprland, apps=None, hands=hands).scroll("down", 3)
    assert flows == ["scroll 480 300 down 3"]


def text_lines(scale: int) -> tuple[np.ndarray, np.ndarray]:
    """Draw a 600 x 400 page at `scale` before and after a new page of text lines, 3 px strokes 20 px apart."""
    old = np.zeros((400 * scale, 600 * scale), np.uint32)
    new = old.copy()
    for top in range(40, 360, 20):
        new[top * scale : (top + 3) * scale, 40 * scale : 500 * scale] = 1
    return new, old


def test_a_new_page_fills_the_same_share_of_tiles_at_scale_two():
    shares = []
    for scale in (1, 2):
        new, old = text_lines(scale)
        change = find_change(new, old, within=(0, 0, *new.shape[::-1]), at=1.0, serial=1, tile=TILE * scale)
        shares.append(change.tiles.mean())
    assert shares[0] == pytest.approx(shares[1], abs=0.01)


def test_the_screen_counts_changes_in_tiles_of_32_logical_pixels(screen):
    assert screen.tile == 64


def test_a_caret_in_large_text_still_blinks_at_scale_two():
    motion = Motion((40, 60))
    caret = Change(at=1.0, serial=1, box=(300, 100, 304, 196), tiles=np.zeros((40, 60), bool), tile=64)
    assert not motion.is_blink(caret) and motion.is_blink(Change(**{**caret.__dict__, "at": 1.5}))
