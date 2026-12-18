"""A long list is read in one look: its screens line up by their rows, also when the list stops between pixels."""

import threading
from types import SimpleNamespace

import numpy as np

from wingsuit.driver import SCANNED, Driver
from wingsuit.engine import Engine, _fit_point
from wingsuit.lists import find_shift, find_strip, shift_picture
from wingsuit.screen import Frame
from wingsuit.steps import parse

ITEM = 67
"""Height of one item of the made-up list, as in the bench's catalog."""


def make_list(items: int = 48, seed: int = 0) -> np.ndarray:
    """Draw a white list of items alike: a grey border line, a swatch and a different 'text' in each."""
    rng = np.random.default_rng(seed)
    page = np.full((items * ITEM, 600, 3), 255, np.uint8)
    for item in range(items):
        top = item * ITEM
        page[top, :] = 200
        page[top + 10 : top + 40, 20:60] = 120
        page[top + 15 : top + 30, 80:400] = rng.integers(0, 255, (15, 320, 1), dtype=np.uint8)
    return page


def test_a_scrolled_list_lines_up_at_the_distance_it_moved_not_at_a_whole_item_off():
    page = make_list()
    before, after = page[0:800], page[480:1280]
    distance, share = find_shift(before, after, (0, 0, 600, 800))
    assert (distance, share) == (480, 1.0)
    assert find_shift(after, before, (0, 0, 600, 800))[0] == -480


def test_a_list_drawn_a_fraction_of_a_pixel_off_still_lines_up():
    page = make_list().astype(np.float32)
    blurred = (page[:-1] * 0.7 + page[1:] * 0.3).astype(np.uint8)  # text drawn 0.3 pixels higher
    distance, share = find_shift(page[0:800].astype(np.uint8), blurred[600:1400], (0, 0, 600, 800))
    assert distance == 600 and share > 0.8


def test_an_unrelated_screen_does_not_line_up():
    _, share = find_shift(make_list(seed=1)[0:800], make_list(seed=2)[0:800], (0, 0, 600, 800))
    assert share < 0.6


def test_the_strip_keeps_the_rows_and_leaves_out_the_scroll_bar():
    assert find_strip((133, 18, 1277, 800), (632, 400)) == (332, 18, 932, 800)
    assert find_strip((133, 18, 1277, 800), (1200, 400)) == (900, 18, 1257, 800)


def test_a_picture_moved_like_its_list_shows_nothing_that_it_did_not_show():
    picture, now = make_list()[0:100], np.zeros((100, 600, 3), np.uint8)
    moved = shift_picture(picture, box=(0, 10, 600, 100), distance=20, filler=now)
    assert (moved[:10] == picture[:10]).all(), "outside the list, such as a header, nothing moves"
    assert (moved[10:70] == picture[30:90]).all()
    assert (moved[80:] == 255).all(), "rows the picture lacked are the screen now, inverted, so they never match"


def test_points_from_a_picture_move_with_the_list_and_only_inside_it():
    assert _fit_point((300, 500), box=(0, 50, 600, 800), moved=-14) == (300, 514)
    assert _fit_point((300, 20), box=(0, 50, 600, 800), moved=-14) == (300, 20)


def test_steps_planned_from_the_picture_that_back_returned_are_moved_to_fit():
    engine = Engine.__new__(Engine)
    picture = SimpleNamespace(pixels=None)
    engine._shifted = (picture, (0, 50, 600, 800), 14)
    assert engine._fit_to_list(parse("click 300 500"), picture).point == (300, 486)
    assert engine._fit_to_list(parse("click 300 500"), SimpleNamespace()).point == (300, 500), "other pictures: no"


class ScanningScreen:
    """A screen whose scan returns three made-up screens and whose back returns a picture to plan by."""

    size = (100, 100)

    def __init__(self) -> None:
        self.acted, self.seen = [], []
        self.screens = [SimpleNamespace(jpeg=lambda n=n: f"screen {n}".encode()) for n in (1, 2, 3)]
        self.back_picture = SimpleNamespace(jpeg=lambda: b"back")

    def frame(self):
        return SimpleNamespace(jpeg=lambda: b"now")

    def window(self) -> str:
        return ""

    def catch_up(self, cancel=None, *, expecting=False) -> None:
        pass

    def flow(self, step, seen, cancel: threading.Event | None = None):
        self.acted.append(step.line)
        self.seen.append(seen)
        pictures = {"scan": tuple(self.screens), "back": (self.back_picture,)}.get(step.verb, ())
        return SimpleNamespace(
            ok=True, changed=True, note="noted", ms=0.0, waited_ms=0.0, read_ms=0.0, pictures=pictures
        )


class PicturesBrain:
    """Answer from a script and remember each message with its pictures."""

    def __init__(self, *turns: list[str]) -> None:
        self.turns, self.sent = list(turns), []

    def lines(self, text: str, *jpegs: bytes):
        self.sent.append((text, jpegs))
        yield from self.turns.pop(0)

    def interrupt(self) -> None:
        pass


def test_a_scan_ends_the_answer_and_the_next_message_shows_its_screens_with_the_screen_now_last():
    screen, brain = ScanningScreen(), PicturesBrain(["scan 50 50", "click 1 1"], ["done ok"])
    Driver(screen, parse, brain).run("find the cheapest")
    assert screen.acted == ["scan 50 50"], "the answer ends with the scan"
    text, pictures = brain.sent[1]
    assert pictures == (b"screen 1", b"screen 2", b"now")
    assert "scan 50 50 -> screens follow: noted" in text and SCANNED in text
    assert "Wingsuit stopped" not in text


def test_points_after_back_are_checked_against_the_picture_that_back_returned():
    screen, brain = ScanningScreen(), PicturesBrain(["scan 50 50"], ["back 1", "click 5 5", "done ok"])
    Driver(screen, parse, brain).run("find the cheapest")
    assert screen.acted == ["scan 50 50", "back 1", "click 5 5"]
    assert screen.seen[2] is screen.back_picture
    assert brain.sent[1][1] == (b"screen 1", b"screen 2", b"now")


def test_a_frame_made_from_pixels_shows_them():
    pixels = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    like = Frame(np.zeros((2, 3, 4), np.uint8), "BGRX", 1.0, 7)
    made = Frame.from_pixels(pixels, like=like, taken=2.0)
    assert (made.pixels == pixels).all() and (made.at, made.serial, made.taken) == (1.0, 7, 2.0)


class SmoothList:
    """A screen of 600 x 400 showing a long list that scrolls 40 px a notch, smoothly: the first frame read after a
    scroll may show it a quarter of the way, and a wait for stillness shows where it came to rest."""

    def __init__(self, *, lagging: set[int]) -> None:
        self.page, self.offset, self.shown, self.scrolls, self.lagging = make_list(), 0, 0, 0, lagging

    def act(self, step, cancel=None):
        if step.verb == "scroll":
            self.scrolls += 1
            start, self.offset = self.offset, min(self.page.shape[0] - 400, self.offset + 40 * step.amount)
            self.shown = start + (self.offset - start) // 4 if self.scrolls in self.lagging else self.offset
        return SimpleNamespace(ok=True, changed=step.verb == "scroll", region=(0, 0, 600, 400))

    def settle(self, *arguments, **keywords):
        self.shown = self.offset

    def frame(self) -> Frame:
        return Frame.from_pixels(self.page[self.shown : self.shown + 400], like=SimpleNamespace(at=0.0, serial=0), taken=0.0)


def scan_engine(screen: SmoothList) -> Engine:
    engine = Engine.__new__(Engine)
    engine._acting, engine._find_problem = threading.RLock(), lambda step: None
    engine._screen = SimpleNamespace(picture_size=(600, 400))
    engine.act, engine.frame, engine._settle = screen.act, screen.frame, screen.settle
    return engine


def test_a_scan_waits_for_a_smooth_scroll_to_rest_before_it_takes_a_short_move_for_the_end():
    lagging, steady = SmoothList(lagging={2}), SmoothList(lagging=set())
    for screen in (lagging, steady):
        scan_engine(screen).flow(parse("scan 300 200"), screen.frame())
    assert lagging.scrolls == steady.scrolls >= 4, "the late frame of the second scroll did not end the scan"


def test_a_scan_measures_a_notch_once_the_first_scroll_has_come_to_rest():
    screen = SmoothList(lagging={1})
    scanned = scan_engine(screen).flow(parse("scan 300 200"), screen.frame())
    assert "the list ends" not in scanned.note or screen.offset == screen.page.shape[0] - 400
    assert len(scanned.pictures) >= 4
