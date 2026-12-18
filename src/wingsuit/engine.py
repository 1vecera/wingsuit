"""See and control a Wayland desktop: the newest screen from memory, and steps that return once it has settled."""

import itertools
import math
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from wingsuit import agentdesk, labels, lists
from wingsuit.input import InputError, Keyboard, Pointer
from wingsuit.screen import Frame, Screen
from wingsuit.settle import Box, Change, Motion, Settled, Settler
from wingsuit.steps import Step
from wingsuit.takeover import Takeover
from wingsuit.toplevels import Toplevels, describe
from wingsuit.wire import Connection, WaylandError

__all__ = ["Engine", "Frame", "Result", "Settled", "WaylandError"]

QUIET, FIRST, CAP = 0.06, 0.15, 1.5
"""Seconds without change that end a settle, seconds to wait for a first change, and the limit for both."""
EXPECT, REACTION = 0.4, 0.04
"""Seconds that a settle before the next picture waits for more than a small change, and the share of the screen's
tiles that is more.

Measured on the stage: Obsidian draws its context menu 100 ms and its settings 150 ms after the click, LibreOffice its
Save As dialog 250 ms after the keys, while the hover highlight and the pointer show at once and then rest. A shortcut
such as ctrl+shift+s gets the whole `EXPECT` in any case: text typed just before it is drawn after it, and fills more
than a small change before the dialog shows.
"""
MODIFIERS = ("ctrl+", "alt+", "super+", "meta+", "logo+")
HOLD = 0.008
"""Seconds a button stays down, so that apps which sample the button state see the click."""
DOUBLE_GAP = 0.03
DRAG_STEPS, DRAG_STEP_TIME = 8, 0.012
SCROLL_GAP = 0.008
SCAN_PICTURES, SCAN_FIRST, SCAN_SHARE = 6, 4, 0.8
"""The most pictures a scan takes, the notches of its first scroll, which measures how far one notch moves this list,
and the share of the list's height that each later scroll moves, so that two pictures in a row overlap a little."""
SCROLL_STILL, SCROLL_STILL_CAP = 0.1, 0.6
"""Seconds without change, and at most, that a scan waits before it trusts a short scroll or its first measure.

Smooth scrolling animates for about 150 ms, and one late frame, as on a loaded 4K screen, ends a settle in the middle:
the list then seems to have moved a few pixels, which reads as its end.
"""
STILL_QUIET_MS = 300
CANCEL_POLL = 0.02
TYPE_PIECE = 64
"""Characters typed between two looks at `cancel` and at a takeover."""
FOCUS_QUIET, FOCUS_FIRST, FOCUS_CAP = 0.03, 0.15, 0.6
"""The shorter settle between a click and the keys that follow it: apps may take the keys before they move the focus."""
GUARD_X, GUARD_Y = 40, 16
"""Half the width and height in pixels of the area around a target that must still look as it did in the picture.

It reaches past the target on purpose: a white menu over a white field shows only by its text and edges.
"""
GUARD_LEVEL, GUARD_SHARE = 40, 0.02
"""Difference in brightness that counts as a changed pixel, and the share of them that makes another target."""
CLICKS = ("click", "double", "triple", "right")
MOVED = "the target looks different from the picture, so this was not clicked"
STALE = (
    "{label} was already there before the steps above and the screen hardly changed, so it may not be the one you"
    " meant; it was not clicked. Give its point."
)
TAKEN_OVER = "the user took over the desktop with the mouse or keyboard, so this was not sent; the next screen is as he left it"
KEPT_OUT = "that point is on wingsuit's own window, which only the user presses"
NEEDED = {
    "zwlr_virtual_pointer_manager_v1": "a virtual pointer",
    "zwp_virtual_keyboard_manager_v1": "a virtual keyboard",
}
"""The protocols without which no step can run, and what each gives; the screen needs either capture protocol."""
CAPTURE = ("ext_image_copy_capture_manager_v1", "zwlr_screencopy_manager_v1")
UNSUPPORTED = (
    "this desktop does not let programs {missing}, which wingsuit needs; it works on Hyprland, Sway and other "
    "wlroots desktops, not on GNOME"
)


@dataclass(frozen=True, kw_only=True)
class Result:
    """The outcome of one step; `region` is left, top, right and bottom of what changed."""

    ok: bool
    changed: bool
    region: tuple[int, int, int, int] | None
    ms: float
    note: str
    waited_ms: float = 0.0
    """The part of `ms` spent waiting for the screen rather than sending input."""
    read_ms: float = 0.0
    """The part of `ms` spent reading the screen's text to find a target by its label."""
    pictures: tuple[Frame, ...] = ()
    """The screens a scan took, or after `back` the picture that the points of later steps are checked against."""


@dataclass(frozen=True, kw_only=True)
class Scanned:
    """The pictures of the last scan, the notches each was scrolled down from the first, and the list's area."""

    pictures: tuple[Frame, ...]
    offsets: tuple[int, ...]
    box: Box
    point: tuple[int, int]
    per_notch: float
    """Pixels one notch moved the list, or 0 when it never moved."""


class Engine:
    """Fast eyes and hands on one output of a Wayland compositor, over one connection kept open."""

    def __init__(
        self,
        display: str | None = None,
        *,
        glide_ms: int = 0,
        takeover: Takeover | None = None,
        output: str | None = None,
    ) -> None:
        """Connect to `display`, or else to WAYLAND_DISPLAY; `glide_ms` makes the pointer travel instead of jump.

        It sees and moves on the output called `output`, such as `DP-1`, or else the first; the pointer's coordinates
        are the pixels of that output, whatever its place in the layout.

        The display `agentdesk` is the running agentdesk desktop; it gets no input while its user has taken over.
        A `takeover` watch, for the user's own desktop, is told about each input and refuses steps while he is busy.
        """
        self._glide = glide_ms / 1000
        self.takeover = takeover
        sandbox_blocked = agentdesk.has_user_control if display == agentdesk.DISPLAY else lambda: False
        self._is_blocked = (lambda: sandbox_blocked() or takeover.blocked()) if takeover else sandbox_blocked
        self._connection = Connection(agentdesk.find_socket() if display == agentdesk.DISPLAY else display)
        try:
            _check_protocols(self._connection)
            self._seat = self._connection.bind("wl_seat", 1)
            self._screen = Screen(self._connection, output=output)
            self._pointer = Pointer(self._connection, seat=self._seat, output=self._screen.output)
            self._keyboard = Keyboard(self._connection, seat=self._seat)
            if takeover:
                self._pointer = takeover.mark(self._pointer, self._connection)
                self._keyboard = takeover.mark(self._keyboard, self._connection)
            self._toplevels = Toplevels(self._connection)
            self._connection.roundtrip()
        except BaseException:
            self._connection.close()
            raise
        self._connection.on_close = self._wake
        self._acting = threading.RLock()
        self._busy = False
        self._motion = Motion(self._screen.changes[-1].tiles.shape)
        self._settled_at = self._acted_at = time.monotonic()
        self._spent = 0.0
        self._focus_moves = False
        """The last step was a click or a Return, after which the app may still move the keyboard focus."""
        self._shortcut = False
        """The last step was a key combination with a modifier, which often opens a window that takes a while."""
        self._clicked_point: tuple[int, int] | None = None
        self._clicked_on: Frame | None = None
        """The point of the last step if it was a click, and the picture it was planned from."""
        self._kept_out: Box | None = None
        self._kept_out_raw: Box | None = None
        """The kept-out area in the picture's pixels, for points, and in the output's own, for the changes."""
        self._scanned: Scanned | None = None
        self._offset = 0
        """Notches the list of the last scan is scrolled down from its first picture, as far as steps scrolled it."""
        self._shifted: tuple[Frame, Box, int] | None = None
        """The picture that `back` made for a list that came back off by some pixels, its list area and the pixels."""
        self._screen.sort_change = self._sort_change

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the picture of the output, whose pixels are the coordinates of every step.

        It is the output's logical size: 1920 x 1200 for a 3840 x 2400 screen at scale 2. The pointer moves in the
        same space, so a point in the picture is where the click lands.
        """
        return self._screen.picture_size

    @property
    def screen_name(self) -> str:
        """Return the name of the output the engine works on, such as `DP-1`, or an empty string when it has none."""
        return self._screen.name

    def describe_screen(self) -> str:
        """Say which output the engine works on: its name, its size in logical pixels and its scale."""
        return self._screen.describe()

    def frame(self) -> Frame:
        """Return the newest screen from memory, without the pointer."""
        return self._screen.frame()

    def window(self) -> str:
        """Name the window with the keyboard focus and its app in one line, or return '' when the desktop won't say."""
        return describe(self._toplevels.focused())

    def replaced(self, since: float) -> list[Frame]:
        """Return the frames that a large change replaced after the time.monotonic moment `since`, oldest first.

        A large change is mostly a new page, so these show the pages that were left as they looked last. Only the
        last few are kept.
        """
        with self._screen.changed:
            return [frame for at, frame in self._screen.replaced if at > since]

    def act(self, step: Step, cancel: threading.Event | None = None) -> Result:
        """Do one step and return once the screen has settled, or early when `cancel` is set."""
        with self._acting:
            started = time.monotonic()
            problem = self._find_problem(step)
            if problem:
                return Result(ok=False, changed=False, region=None, ms=0.0, note=problem)
            self._busy = True
            try:
                settled, ok, note = self._perform(step, cancel)
            finally:
                self._busy = False
                self._settled_at = time.monotonic()
            elapsed = (time.monotonic() - started) * 1000
            if settled.reason == "cancelled":
                ok, note = False, "cancelled"
            waited = min(settled.ms, elapsed)  # a wait for a change counts from the last settle, which can be earlier
            return Result(ok=ok, changed=settled.changed, region=settled.region, ms=elapsed, note=note, waited_ms=waited)

    def flow(self, step: Step, seen: Frame, cancel: threading.Event | None = None) -> Result:
        """Do one step without waiting for the screen, for steps planned together from the picture `seen`.

        A click first checks that its surroundings still look as it did in `seen`. If not, it waits for the screen to settle,
        and refuses when the target is then another one. A click on the point that the step before clicked, planned from
        the same picture, is meant to repeat, so the look of the target, which that click may have changed, is not checked.
        Keys that follow a click or a Return wait until it shows, since the app may move the keyboard focus only then.
        A click that names its target by a label finds it on the screen first, as `_flow_to_label` says.
        Call `catch_up` before taking the next picture.
        """
        if step.verb == "wait":
            return self.act(step, cancel)
        if step.label:
            return self._flow_to_label(step, seen, cancel)
        if step.verb == "scan":
            return self._scan(step, cancel)
        if step.verb == "back":
            return self._back(step, cancel)
        step = self._fit_to_list(step, seen)
        with self._acting:
            started, waited = time.monotonic(), 0.0
            problem = self._find_problem(step)
            repeated = step.verb in CLICKS and step.point == self._clicked_point and seen is self._clicked_on
            if not problem and step.point and not repeated and self._is_changed(step.point, seen):
                guard_started = time.monotonic()
                self.catch_up(cancel)
                waited = time.monotonic() - guard_started
                problem = MOVED if self._is_changed(step.point, seen) else None
            if problem:
                ms = (time.monotonic() - started) * 1000
                return Result(ok=False, changed=False, region=None, ms=ms, note=problem, waited_ms=waited * 1000)
            if self._focus_moves and step.verb in ("type", "key"):
                focus_started = time.monotonic()
                self._wait_for_focus(cancel)
                waited += time.monotonic() - focus_started
            if step.verb == "scroll" and step.mode in ("up", "down"):
                self._offset += step.amount if step.mode == "down" else -step.amount
            clicked = step.verb in CLICKS
            self._focus_moves = clicked or _ends_with_return(step)
            self._shortcut = step.verb == "key" and any(word in step.text.lower() for word in MODIFIERS)
            self._clicked_point, self._clicked_on = (step.point, seen) if clicked else (None, None)
            self._busy = True
            self._acted_at = time.monotonic()
            self._input(step, cancel)
            self._connection.roundtrip()
            self._spent = time.monotonic() - self._acted_at
            ms = (time.monotonic() - started) * 1000
            return Result(ok=True, changed=False, region=None, ms=ms, note="", waited_ms=waited * 1000)

    def _scan(self, step: Step, cancel: threading.Event | None) -> Result:
        """Scroll the list under the step's point down a screen at a time and keep each screen, until it stops moving.

        The first scroll measures how far a notch moves the list, by lining up the two pictures; later ones move most
        of the list's height. A scroll that moves the list less than its notches should, or not at all, found the end.
        The pointer moves there first, so that only the list changes with each scroll.
        """
        with self._acting:
            started = time.monotonic()
            if problem := self._find_problem(step):
                return _refuse(problem, started=started, waited=0.0)
            x, y = step.point or (0, 0)
            self.act(replace(step, verb="move", line=f"move {x} {y}"), cancel)
            pictures, offsets, notches, box, per_notch, ended = [self.frame()], [0], SCAN_FIRST, None, 0.0, False
            while len(pictures) < SCAN_PICTURES and not (cancel and cancel.is_set()):
                line = f"scroll {x} {y} down {notches}"
                scrolled = self.act(replace(step, verb="scroll", line=line, mode="down", amount=notches), cancel)
                area = box or (scrolled.region and lists.find_strip(scrolled.region, (x, y)))
                if not scrolled.ok or area is None:
                    ended = scrolled.ok
                    break
                frame = self.frame()
                moved, share = lists.find_shift(pictures[-1].pixels, frame.pixels, area)
                if box is None or moved <= 0 or share < lists.MATCH or moved < notches * per_notch - 1:
                    self._settle(time.monotonic(), quiet=SCROLL_STILL, first=SCROLL_STILL, cap=SCROLL_STILL_CAP, cancel=cancel)
                    frame = self.frame()
                    moved, share = lists.find_shift(pictures[-1].pixels, frame.pixels, area)
                if moved <= 0 or share < lists.MATCH:
                    ended = True
                    break
                pictures.append(frame)
                offsets.append(offsets[-1] + notches)
                if box is None:
                    box, per_notch = area, moved / notches
                elif moved < notches * per_notch - 1:
                    ended = True
                    break
                notches = max(1, int(SCAN_SHARE * (box[3] - box[1]) / per_notch))
            width, height = self.size
            self._scanned = Scanned(
                pictures=tuple(pictures),
                offsets=tuple(offsets),
                box=box or (0, 0, width, height),
                point=(x, y),
                per_notch=per_notch,
            )
            self._offset, self._shifted = offsets[-1], None
            ms = (time.monotonic() - started) * 1000
            scrolled_by = ", ".join(str(offset) for offset in offsets)
            note = (
                f"pictures 1 to {len(pictures)} show the list scrolled down {scrolled_by} notches from where it was; "
                + ("the list ends in the last" if ended else "the list goes on below the last")
            )
            changed = len(pictures) > 1
            return Result(
                ok=True, changed=changed, region=box, ms=ms, note=note, waited_ms=ms, pictures=tuple(pictures)
            )

    def _back(self, step: Step, cancel: threading.Event | None) -> Result:
        """Scroll the last scan's list back to where picture `step.amount` showed it, and return the picture to plan by.

        The list must line up with the picture again. One that came back off by a notch or more, as after a scan that
        stopped at the list's end, is scrolled by the notches that bring it closest. What remains, less than a notch,
        moves the picture by as much, and later points from it are moved to fit.
        """
        with self._acting:
            started = time.monotonic()
            scanned, number = self._scanned, step.amount
            if scanned is None or not 1 <= number <= len(scanned.pictures):
                count = len(scanned.pictures) if scanned else 0
                problem = f"back needs the number of a picture of the last scan, which took {count}"
                return _refuse(problem, started=started, waited=0.0)
            picture, box = scanned.pictures[number - 1], scanned.box
            notches = self._offset - scanned.offsets[number - 1]
            for _ in range(2):
                if cancel and cancel.is_set():
                    return _refuse("cancelled", started=started, waited=time.monotonic() - started)
                if notches:
                    scrolled = self._scroll_list(scanned, notches=notches, step=step, cancel=cancel)
                    if not scrolled.ok:
                        return _refuse(scrolled.note, started=started, waited=time.monotonic() - started)
                now = self.frame()
                moved, share = lists.find_shift(picture.pixels, now.pixels, box)
                notches = round(moved / scanned.per_notch) if scanned.per_notch and share >= lists.MATCH else 0
                if not notches:
                    break
            waited = time.monotonic() - started
            if share < lists.MATCH or abs(moved) * 2 > box[3] - box[1]:
                problem = f"the list did not come back to picture {number}, so its points would not fit"
                return _refuse(problem, started=started, waited=waited)
            seen = picture
            if moved:
                pixels = lists.shift_picture(picture.pixels, box=box, distance=moved, filler=now.pixels)
                seen = Frame.from_pixels(pixels, like=now, taken=time.monotonic())
            self._shifted = (seen, box, moved) if moved else None
            ms = (time.monotonic() - started) * 1000
            note = f"the list is back where picture {number} showed it"
            if moved:
                note += f", {abs(moved)} pixels {'higher' if moved > 0 else 'lower'}, so its points are moved to fit"
            return Result(ok=True, changed=bool(notches), region=box, ms=ms, note=note, waited_ms=ms, pictures=(seen,))

    def _scroll_list(self, scanned: Scanned, *, notches: int, step: Step, cancel: threading.Event | None) -> Result:
        """Scroll the scanned list up by `notches`, or down for a negative number, and count them in the offset."""
        x, y = scanned.point
        mode = "up" if notches > 0 else "down"
        line = f"scroll {x} {y} {mode} {abs(notches)}"
        scroll = replace(step, verb="scroll", line=line, point=(x, y), mode=mode, amount=abs(notches))
        scrolled = self.act(scroll, cancel)
        if scrolled.ok:
            self._offset -= notches
        return scrolled

    def _fit_to_list(self, step: Step, seen: Frame) -> Step:
        """Move a point planned from the picture that `back` returned by as much as the list came back off."""
        if self._shifted is None or seen is not self._shifted[0] or step.point is None:
            return step
        _, box, moved = self._shifted
        point, end = (_fit_point(point, box=box, moved=moved) for point in (step.point, step.end))
        return replace(step, point=point, end=end)

    def _flow_to_label(self, step: Step, seen: Frame, cancel: threading.Event | None) -> Result:
        """Click the one place where the screen shows the step's label, as a click planned from that screen.

        After input since the picture `seen`, the screen first reacts and settles, as before a picture. A label found
        nowhere or more than once is not clicked. Neither is one that the steps did not visibly bring: one that looks
        as it did in `seen` while the screen changed less than a new page or dialog does, since the screen may not
        have caught up with the steps yet. The click then goes through the usual check against the picture read.
        """
        with self._acting:
            started = time.monotonic()
            acted = self._acted_at > seen.taken
            settled = self.catch_up(cancel, expecting=True) if acted else None
            waited = time.monotonic() - started
            named = f"“{step.label}”"
            if settled and settled.reason == "cancelled":
                return _refuse("cancelled", started=started, waited=waited)
            frame = self.frame()
            try:
                boxes = labels.find(labels.read(frame.image()), step.label)
            except labels.LabelError as error:
                return _refuse(str(error), started=started, waited=waited, read=time.monotonic() - started - waited)
            read = time.monotonic() - started - waited
            if cancel and cancel.is_set():
                return _refuse("cancelled", started=started, waited=waited, read=read)
            if len(boxes) != 1:
                problem = f"{named} is on the screen {len(boxes)} times" if boxes else f"no {named} on the screen"
                return _refuse(f"{problem}, so nothing was clicked", started=started, waited=waited, read=read)
            left, top, right, bottom = boxes[0]
            point = ((left + right) // 2, (top + bottom) // 2)
            tiles = self._motion.shape[0] * self._motion.shape[1]
            small = settled is not None and settled.tiles < round(REACTION * tiles)
            if small and not self._is_changed(point, seen):
                return _refuse(STALE.format(label=named), started=started, waited=waited, read=read)
            clicked = self.flow(replace(step, point=point, label=""), frame, cancel)
            note = clicked.note or f"found at {point[0]} {point[1]}"
            ms = (time.monotonic() - started) * 1000
            return replace(clicked, ms=ms, waited_ms=waited * 1000 + clicked.waited_ms, read_ms=read * 1000, note=note)

    def catch_up(self, cancel: threading.Event | None = None, *, expecting: bool = False) -> Settled:
        """Wait until the screen has settled after the last step of a flow.

        `expecting` says that the steps should show a reaction, as before the next picture: then a small change, such
        as a hover highlight, does not end the wait until `EXPECT` seconds have passed or more has changed. After a
        shortcut the wait lasts `EXPECT` seconds at least.
        """
        with self._acting:
            expect, reaction = (self._spent + EXPECT, self._reaction_tiles()) if expecting else (0.0, 0)
            settled = self._settle(
                self._acted_at,
                first=self._spent + FIRST,
                cap=self._spent + CAP,
                cancel=cancel,
                expect=expect,
                reaction=reaction,
            )
            self._busy = False
            self._settled_at = time.monotonic()
            return settled

    def _reaction_tiles(self) -> int:
        """Return how many changed tiles count as more than a small change on this screen; after a shortcut none do."""
        tiles = self._motion.shape[0] * self._motion.shape[1]
        return tiles + 1 if self._shortcut else round(REACTION * tiles)

    def _wait_for_focus(self, cancel: threading.Event | None) -> None:
        spent = self._spent
        self._settle(
            self._acted_at, quiet=FOCUS_QUIET, first=spent + FOCUS_FIRST, cap=spent + FOCUS_CAP, cancel=cancel
        )

    def _is_changed(self, point: tuple[int, int], seen: Frame) -> bool:
        """Compare the area around `point` now with the same area in the picture `seen`."""
        x, y = point
        box = (x - GUARD_X, y - GUARD_Y, x + GUARD_X, y + GUARD_Y)
        now, before = self.frame().area(box), seen.area(box)
        if now.shape != before.shape:
            return True
        change = np.abs(now.astype(np.int16) - before).max(axis=2)
        return float((change > GUARD_LEVEL).mean()) > GUARD_SHARE

    def settle(
        self, quiet_ms: int = 60, first_ms: int = 150, cap_ms: int = 1500, cancel: threading.Event | None = None
    ) -> Settled:
        """Wait until the screen has been quiet for `quiet_ms`.

        Return after `first_ms` when nothing changes at all and after `cap_ms` at the latest. Spinners, videos and
        blinking carets do not count as change.
        """
        return self._settle(
            time.monotonic(), quiet=quiet_ms / 1000, first=first_ms / 1000, cap=cap_ms / 1000, cancel=cancel
        )

    def keep_out(self, box: Box | None) -> None:
        """Send no input into `box`, in logical pixels, and leave its changes out of every settle; None gives it back.

        Wingsuit's own window uses this when it shares the screen with the work.
        """
        self._kept_out, self._kept_out_raw = self._screen.from_logical(box) if box else (None, None)

    def close(self) -> None:
        """Remove the virtual devices and close the connection."""
        self._connection.close()

    def _find_problem(self, step: Step) -> str | None:
        width, height = self.size
        for point in (step.point, step.end):
            if point and not (0 <= point[0] < width and 0 <= point[1] < height):
                return f"{point[0]},{point[1]} is outside the {width} x {height} screen"
            if point and self._kept_out and _is_inside(point, self._kept_out):
                return KEPT_OUT
        if self._is_blocked() and step.verb != "wait":
            return TAKEN_OVER
        try:
            if step.verb == "type":
                self._keyboard.check_text(step.text)
            for combination in step.text.split() if step.verb == "key" else ():
                self._keyboard.check_combination(combination)
        except InputError as error:
            return str(error)
        return None

    def _perform(self, step: Step, cancel: threading.Event | None) -> tuple[Settled, bool, str]:
        if step.verb == "wait":
            return self._wait(step, cancel)
        started = time.monotonic()
        self._input(step, cancel)
        spent = time.monotonic() - started  # sending the input must not use up the time the app has to react
        settled = self._settle(started, first=spent + FIRST, cap=spent + CAP, cancel=cancel)
        if self._is_blocked():
            return settled, False, TAKEN_OVER
        notes = [] if settled.changed else ["nothing changed on the screen"]
        if step.verb == "type" and max(step.text) > "\uffff":
            notes.append("emoji arrive garbled in Chromium browsers; check them")
        return settled, True, "; ".join(notes)

    def _input(self, step: Step, cancel: threading.Event | None) -> None:
        """Send the pointer or keyboard events of one step."""
        actions: dict[str, Callable[[Step, threading.Event | None], None]] = {
            "move": lambda step, cancel: self._move(step.point),
            "click": lambda step, cancel: self._click(step.point, button="left", count=1),
            "double": lambda step, cancel: self._click(step.point, button="left", count=2),
            "triple": lambda step, cancel: self._click(step.point, button="left", count=3),
            "right": lambda step, cancel: self._click(step.point, button="right", count=1),
            "drag": self._drag,
            "scroll": self._scroll,
            "type": self._type,
            "key": self._key,
        }
        actions[step.verb](step, cancel)

    def _move(self, point: tuple[int, int]) -> None:
        """Move the pointer to `point`, the first time by way of the pixel beside it.

        The desktop's cursor may already rest on `point`, and a move that goes nowhere tells no window that the
        pointer is over it: Chromium then ignores the wheel.
        """
        origin = self._pointer.position
        if origin is None:
            beside = (point[0] + 1 if point[0] + 1 < self.size[0] else point[0] - 1, point[1])
            self._pointer.move(beside, size=self.size)
        if self._glide and origin and origin != point:
            count = max(2, round(self._glide * 90))
            for i in range(1, count):
                eased = (1 - math.cos(math.pi * i / count)) / 2
                between = (
                    round(origin[0] + (point[0] - origin[0]) * eased),
                    round(origin[1] + (point[1] - origin[1]) * eased),
                )
                self._pointer.move(between, size=self.size)
                time.sleep(self._glide / count)
        self._pointer.move(point, size=self.size)

    def _click(self, point: tuple[int, int], *, button: str, count: int) -> None:
        self._move(point)
        for i in range(count):
            if i:
                time.sleep(DOUBLE_GAP)
            self._pointer.press(button, down=True)
            time.sleep(HOLD)
            self._pointer.press(button, down=False)

    def _drag(self, step: Step, cancel: threading.Event | None) -> None:
        self._move(step.point)
        self._pointer.press("left", down=True)
        try:
            for i in range(1, DRAG_STEPS + 1):
                if self._is_blocked():
                    break
                time.sleep(DRAG_STEP_TIME)
                x, y = (round(a + (b - a) * i / DRAG_STEPS) for a, b in zip(step.point, step.end, strict=True))
                self._pointer.move((x, y), size=self.size)
            time.sleep(DRAG_STEP_TIME)
        finally:
            self._pointer.press("left", down=False)

    def _scroll(self, step: Step, cancel: threading.Event | None) -> None:
        self._move(step.point)
        for i in range(step.amount):
            if i:
                time.sleep(SCROLL_GAP)
                if self._is_blocked():
                    break
            self._pointer.scroll(step.mode)

    def _type(self, step: Step, cancel: threading.Event | None) -> None:
        for i in range(0, len(step.text), TYPE_PIECE):
            if (cancel and cancel.is_set()) or self._is_blocked():
                break
            self._keyboard.type(step.text[i : i + TYPE_PIECE])
            self._connection.roundtrip()

    def _key(self, step: Step, cancel: threading.Event | None) -> None:
        for combination in step.text.split():
            self._keyboard.press(combination)

    def _wait(self, step: Step, cancel: threading.Event | None) -> tuple[Settled, bool, str]:
        seconds = step.amount / 1000
        now = time.monotonic()
        if step.mode == "change":
            since = min(self._settled_at, now)
            settled = self._settle(since, first=now - since + seconds, cap=now - since + seconds + CAP, cancel=cancel)
            return settled, settled.changed, "" if settled.changed else f"nothing changed within {step.amount} ms"
        if step.mode == "still":
            quiet = STILL_QUIET_MS / 1000
            settled = self._settle(now, quiet=quiet, first=quiet, cap=seconds, cancel=cancel)
            return settled, settled.reason != "cap", "" if settled.reason != "cap" else "the screen is still changing"
        return self._settle(now, quiet=seconds, first=seconds, cap=seconds, cancel=cancel), True, ""

    def _settle(
        self,
        started: float,
        *,
        quiet: float = QUIET,
        first: float = FIRST,
        cap: float = CAP,
        cancel: threading.Event | None = None,
        expect: float = 0.0,
        reaction: int = 0,
    ) -> Settled:
        """Follow the changes since `started` until the settler is satisfied."""
        changed, changes = self._screen.changed, self._screen.changes
        with changed:
            moving = self._motion.moving(started)
            settler = Settler(
                started, quiet=quiet, first=first, cap=cap, moving=moving, expect=expect, reaction=reaction
            )
            taken = next((change.serial for change in reversed(changes) if change.at < started), -1)
            while True:
                for change in _list_after(changes, taken):
                    settler.add(change)
                    taken = change.serial
                if self._connection.error:
                    raise WaylandError(self._connection.error)
                now = time.monotonic()
                cancelled = cancel is not None and cancel.is_set()
                remaining = settler.deadline() - now
                if cancelled or remaining <= 0:
                    settled = settler.finish(now, cancelled=cancelled)
                    return replace(settled, region=settled.region and self._screen.to_picture(settled.region))
                changed.wait(min(remaining, CANCEL_POLL) if cancel else remaining)

    def _sort_change(self, change: Change) -> Change:
        """Drop the kept-out tiles, mark a blinking caret and remember idle motion, on the reader thread."""
        if self._kept_out_raw:
            change = replace(change, tiles=change.tiles & ~_cover(self._kept_out_raw, change.tiles.shape, change.tile))
        if self._motion.shape != change.tiles.shape:
            self._motion = Motion(change.tiles.shape)
        if self._motion.is_blink(change):
            return replace(change, blink=True)
        if not self._busy:
            self._motion.note_idle(change)
        return change

    def _wake(self) -> None:
        with self._screen.changed:
            self._screen.changed.notify_all()


def _check_protocols(connection: Connection) -> None:
    """Raise WaylandError naming what the desktop lacks, when it cannot give wingsuit its eyes and hands."""
    missing = [what for name, what in NEEDED.items() if not connection.version(name)]
    if not any(connection.version(name) for name in CAPTURE):
        missing.insert(0, "see the screen")
    if missing:
        uses = ", ".join(what if what == "see the screen" else f"use {what}" for what in missing)
        raise WaylandError(UNSUPPORTED.format(missing=uses))


def _fit_point(point: tuple[int, int] | None, *, box: Box, moved: int) -> tuple[int, int] | None:
    """Move a point inside the list's `box` up by `moved` pixels, as far as the list scrolled past its picture."""
    if point is None or not _is_inside(point, box):
        return point
    return point[0], point[1] - moved


def _refuse(note: str, *, started: float, waited: float, read: float = 0.0) -> Result:
    """Return the result of a step that sent no input, with the time it spent waiting for the screen and reading it."""
    ms = (time.monotonic() - started) * 1000
    return Result(ok=False, changed=False, region=None, ms=ms, note=note, waited_ms=waited * 1000, read_ms=read * 1000)


def _list_after(changes: deque[Change], serial: int) -> list[Change]:
    """Return the changes newer than `serial`, oldest first, without walking through the older ones."""
    newer = itertools.takewhile(lambda change: change.serial > serial, reversed(changes))
    return list(newer)[::-1]


def _ends_with_return(step: Step) -> bool:
    """Say whether a typing or key step ends with Return, which often submits a form or gives the focus back elsewhere."""
    if step.verb == "type":
        return step.text.endswith("\n")
    return step.verb == "key" and step.text.split()[-1].lower() in ("return", "enter", "kp_enter")


def _is_inside(point: tuple[int, int], box: Box) -> bool:
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


def _cover(box: Box, shape: tuple[int, int], tile: int) -> np.ndarray[tuple[int, int], np.dtype[np.bool_]]:
    """Mark the tiles of side `tile` that `box` touches, in a grid of `shape` tiles."""
    covered = np.zeros(shape, dtype=np.bool_)
    left, top, right, bottom = box
    covered[top // tile : -(-bottom // tile), left // tile : -(-right // tile)] = True
    return covered
