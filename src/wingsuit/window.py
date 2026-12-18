"""Show what wingsuit does in a small panel that stays on top, takes no keyboard focus and offers Stop, Yes and No.

The panel is a wlr-layer-shell overlay surface at the bottom of the first output, drawn with Pillow into shared memory
and spoken to over the engine's own wire module, so it needs no toolkit. Sway, Hyprland and KDE offer that protocol;
GNOME does not, and there the terminal does the panel's work. The surface keeps one size; the box is drawn where it
rests in it, the rest stays clear, and only what is drawn takes the pointer, so that a click beside the box reaches
the window below. `panel` decides what a picture shows; this module puts it on the screen and moves it: the box rises
as it appears for his words and sinks as it goes, the light breathes while he speaks, corrected words settle and a new
line glides in. All of it runs on the drawing thread, and nothing moves while work runs.
"""

import math
import mmap
import os
import struct
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from functools import lru_cache

import numpy as np
from PIL import Image

from wingsuit.outputs import Output
from wingsuit.panel import (
    ARRIVE,
    BREATH,
    GUARD,
    KINDS,
    LEVEL_STEPS,
    LIGHT_BOX,
    LINE,
    MAX_WIDTH,
    RISE,
    ROOM,
    SETTLE,
    Motion,
    Shape,
    View,
    find_button,
    light_ink,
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
from wingsuit.settle import Box
from wingsuit.theme import Theme, load_theme
from wingsuit.wire import Connection, WaylandError, pack_string, pack_uints

__all__ = ["Window", "find_buttons", "find_damage", "to_view"]

REDRAW_GAP = 0.15
"""Shortest time between two pictures while work runs; steps that come faster show only the newest.

Each picture widens the area the engine compares in the next frame; at 0.03 s the form's visible work took about 30 ms
longer, at 0.15 s the difference is within noise.
"""
QUICK_GAP = 0.05
"""Shortest time between two pictures while no work runs, as words come in; Mluva shows at most twenty a second."""
FRAME, BREATH_FRAME, COUNTDOWN_FRAME = 1 / 30, 1 / 20, 0.25
"""Seconds between the frames of appearing, going, settling, gliding, arriving and his voice's level, of the light's
breath, and of a question's ring."""
ATTACK, RELEASE = 0.05, 0.25
"""Seconds in which the light and the line at the box's foot follow his voice up, and let go of it down."""
QUIET_LEVEL = 0.01
"""Below this level of his voice the frames come at the breath's pace, not the voice's."""
APPEAR, VANISH, GLIDE = 0.14, 0.22, 0.2
"""Seconds the box takes to rise into place as his words begin, to sink away when nothing is left to show, and a new
line takes to glide in."""
HEAD_START = 0.3
"""Share of the rise already behind the first frame, so that the first frame his words bring shows them."""
ARGB8888, OVERLAY, ANCHOR_BOTTOM, NO_KEYBOARD = 0, 3, 2, 0
LEFT_BUTTON, PRESSED, POINTER_CAPABILITY, DEFAULT_CURSOR = 0x110, 1, 1, 1


class Window:
    """The panel on one Wayland desktop, with its own connection, a reader thread for input and a drawing thread."""

    def __init__(
        self,
        display: str | None = None,
        *,
        on_press: Callable[[str], None],
        reserve: bool,
        bypass: bool = False,
        theme: Theme | None = None,
        level: Callable[[], float] | None = None,
        output: str | None = None,
    ) -> None:
        """Open the panel on `display`, or else on WAYLAND_DISPLAY, and return once it is on the screen, empty.

        `reserve` keeps other windows out of the strip the panel sits in, for when it shares the screen with the work.
        `on_press` gets `stop`, `yes` or `no` on the reader thread as soon as the user presses that button. `bypass`
        keeps a small mark on the screen the whole time that says nothing is asked. `theme` defaults to the
        desktop's. `level` says how loud his voice is now, from 0 to 1, for the light and the line at the box's foot;
        it is asked only by the drawing thread while his words show and no work runs. The panel sits on the output
        called `output`, such as `DP-1`, or else on the first. Raise WaylandError when the desktop has no
        layer-shell, as GNOME has not.
        """
        self._on_press = on_press
        self._bypass, self._level_source, self._wanted = bypass, level, output
        self._theme = theme or load_theme()
        self._connection = Connection(display)
        try:
            self._open(reserve=reserve)
        except BaseException:
            self._connection.close()
            raise

    @property
    def box(self) -> Box:
        """Return the area of the widest, tallest box in logical pixels, a little larger and down to the bottom edge.

        The shadow around it takes no pointer, so the agent may click there; the box and the mark are kept clear.
        """
        width, height = self._output.logical_size
        left, top = _find_surface((width, height), bypass=self._bypass)
        left, top = left + ROOM, top + ROOM
        return (max(0, left - GUARD), max(0, top - GUARD), min(width, left + MAX_WIDTH + GUARD), height)

    def show(self, text: str, tone: str = "working") -> None:
        """Show `text` as what runs, `working`, or as how it ended, `done` or `stopped`; this ends any question."""
        self._update(to_view(text, tone))

    def ask(self, question: str, deadline: float, *, goes_on: bool = False) -> None:
        """Show `question` with Yes, No and Stop, counting down to `deadline`; `goes_on` says that silence is yes."""
        timeout = max(1.0, deadline - time.monotonic())
        self._update(
            View(kind="asking", text=question, stop=True, deadline=deadline, timeout=timeout, goes_on=goes_on)
        )

    def show_view(self, view: View) -> None:
        """Show `view` as it is: his words, what runs, a question, a result, or nothing when it is hidden."""
        self._update(view)

    def close(self) -> None:
        """Take the panel off the screen and close the connection."""
        with self._changed:
            self._closing = True
            self._changed.notify_all()
        self._drawer.join(timeout=1)
        try:
            self._connection.send(self._layer, 7)
            self._connection.send(self._surface, 0)
            self._connection.roundtrip(timeout=1)
        except WaylandError:
            pass
        self._connection.close()

    def _open(self, *, reserve: bool) -> None:
        connection = self._connection
        if not connection.version("zwlr_layer_shell_v1"):
            raise WaylandError("this desktop offers no wlr-layer-shell, so wingsuit cannot keep a panel on top")
        self._changed = threading.Condition()
        self._view = View()
        self._dirty, self._closing, self._closed = False, False, False
        self._seat = self._pointer = self._shapes = self._shape_device = self._capabilities = 0
        self._point: tuple[float, float] | None = None
        self._hits: tuple[tuple[int, int], Shape] | None = None
        """Where the box rests and how it is laid out, for the pointer, while it takes the pointer."""
        self._configured = threading.Event()
        self._output = Output.choose(connection, self._wanted)
        self._compositor = connection.bind("wl_compositor", 4)
        self._shm = connection.bind("wl_shm", 1)
        layers = connection.bind("zwlr_layer_shell_v1", 4)
        if connection.version("wp_cursor_shape_manager_v1"):
            self._shapes = connection.bind("wp_cursor_shape_manager_v1", 1)
        seat = connection.bind("wl_seat", 5, handler=self._handle_seat)
        connection.roundtrip()
        self._scale = self._output.scale
        with self._changed:
            self._seat = seat
        self._ensure_pointer()
        width, height = surface_size(bypass=self._bypass)
        self._surface = connection.create(self._compositor, 0)
        after = pack_uints(self._surface, self._output.id, OVERLAY) + pack_string("wingsuit")
        self._layer = connection.create(layers, 0, after=after, handler=self._handle_layer)
        connection.send(self._layer, 0, pack_uints(width, height))
        connection.send(self._layer, 1, pack_uints(ANCHOR_BOTTOM))
        connection.send(self._layer, 2, pack_uints(height if reserve else 0))
        connection.send(self._layer, 3, pack_uints(0, 0, 0, 0))
        connection.send(self._layer, 4, pack_uints(NO_KEYBOARD))
        connection.send(self._surface, 8, pack_uints(self._scale))
        connection.send(self._surface, 6)
        if not self._configured.wait(timeout=2):
            raise WaylandError(connection.error or "the compositor never placed the panel")
        self._allocate()
        self._motion = _Motion(moves=self._theme.motion, level=self._level_source)
        self._draw(self._view, now=time.monotonic())
        connection.roundtrip()
        self._drawer = threading.Thread(target=self._draw_changes, name="wingsuit-window", daemon=True)
        self._drawer.start()

    def _update(self, view: View) -> None:
        with self._changed:
            self._view = replace(view, hover=self._view.hover)
            self._dirty = True
            self._changed.notify_all()

    def _draw_changes(self) -> None:
        """Draw the newest view when it changes, at most every REDRAW_GAP while work runs, and the motion's frames."""
        drawn_at = 0.0
        while True:
            with self._changed:
                while not (self._dirty or self._closing):
                    pause = self._motion.pause(self._view, now=time.monotonic())
                    if not self._changed.wait(timeout=pause) and pause is not None:
                        break
                gap = REDRAW_GAP if _is_working(self._view) else QUICK_GAP
            if self._dirty:
                time.sleep(max(0.0, drawn_at + gap - time.monotonic()))
            with self._changed:
                if self._closing or self._closed:
                    return
                view, self._dirty = self._view, False
            try:
                self._draw(view, now=time.monotonic())
            except WaylandError:
                return
            drawn_at = time.monotonic()

    def _allocate(self) -> None:
        """Make two buffers in one shared memory pool, so that one can be drawn while the compositor shows the other."""
        width, height = (side * self._scale for side in surface_size(bypass=self._bypass))
        length = width * height * 4
        descriptor = os.memfd_create("wingsuit-window", os.MFD_CLOEXEC)
        os.ftruncate(descriptor, length * 2)
        self._memory = mmap.mmap(descriptor, length * 2)
        pool = self._connection.create(self._shm, 0, after=pack_uints(length * 2), fds=(descriptor,))
        os.close(descriptor)
        shape = pack_uints(width, height, width * 4, ARGB8888)
        self._buffers = [
            self._connection.create(pool, 0, after=pack_uints(i * length) + shape, handler=self._make_release(i))
            for i in range(2)
        ]
        self._connection.send(pool, 1)
        self._free, self._length = [True, True], length
        self._blank = np.zeros((height, width, 4), dtype=np.uint8)
        if self._bypass:
            left, top, _, _ = mark_box(scale=self._scale)
            mark = _to_wayland_pixels(paint_mark(scale=self._scale, theme=self._theme))
            _put(self._blank, mark, (left - ROOM) * self._scale, (top - ROOM) * self._scale, over=False)
        self._shown = np.full_like(self._blank, 1)
        self._shown_key: tuple[object, ...] | None = None
        self._box_key: tuple[object, ...] | None = None
        self._box_image = Image.new("RGBA", (1, 1))
        self._region_key: tuple[Box, ...] | None = None
        self._box_rect: Box | None = (0, 0, width, height)
        """Where the box was last drawn, in buffer pixels; only there and where it goes now can pixels change."""

    def _make_release(self, index: int) -> Callable[[int, bytes], None]:
        def release(opcode: int, body: bytes) -> None:
            with self._changed:
                self._free[index] = True
                self._changed.notify_all()

        return release

    def _draw(self, view: View, *, now: float) -> None:
        """Draw one frame of `view`: only the light when a breath is all that changed, else the whole picture.

        The box is drawn where it rests, risen or sunk and faded by the motion, the bypass mark below it. Only the
        pixels that differ from the frame on the screen are marked as damaged, so that the engine, which compares
        what the compositor redraws, compares as little as it can.
        """
        scale = self._scale
        shape = measure(view, scale=scale, floor=self._motion.floor(view))
        motion = self._motion.frame(view, shape, now=now)
        drawn, laid = self._motion.drawn
        tick = math.floor(now / COUNTDOWN_FRAME) if drawn.kind == "asking" else 0
        still = replace(motion, breath=None)
        key = (drawn, laid, still, tick)
        left, top = place(laid, bypass=self._bypass)
        if key != self._box_key:
            self._box_image = paint(drawn, laid, scale=scale, now=now, theme=self._theme, motion=still, light=False)
            self._box_key = key
        slot = LIGHT_BOX
        if self._shown_key == key and motion.breath is not None and motion.alpha == 1 and motion.drop == 0:
            light = paint_light(
                light_ink(drawn, self._theme), active=True, phase=motion.breath, scale=scale, level=motion.level
            )
            pixels = self._shown.copy()
            spot = self._box_image.crop((slot[0] * scale, slot[1] * scale, slot[2] * scale, slot[3] * scale))
            spot.alpha_composite(light)
            x, y = (left + slot[0]) * scale, (top + slot[1]) * scale
            pixels[y : y + spot.size[1], x : x + spot.size[0]] = _to_wayland_pixels(spot)
            damage: Box | None = (x, y, x + spot.size[0], y + spot.size[1])
            rect = self._box_rect
        else:
            pixels = self._blank.copy()
            rect = None
            if drawn.kind != "hidden" and motion.alpha > 0:
                light = paint_light(
                    light_ink(drawn, self._theme), active=True, phase=motion.breath, scale=scale, level=motion.level
                )
                picture = self._box_image.copy()
                lifted = round(motion.glide * LINE * scale) if motion.grew else 0
                picture.alpha_composite(light, (slot[0] * scale, slot[1] * scale + lifted))
                box = _shadow_pixels(laid.width, laid.height, scale, self._theme.radius).copy()
                _put(box, _to_wayland_pixels(picture), ROOM * scale, ROOM * scale, over=True)
                if motion.alpha < 1:
                    box = (box.astype(np.uint16) * round(motion.alpha * 256) >> 8).astype(np.uint8)
                x, y = (left - ROOM) * scale, (top - ROOM) * scale + round(motion.drop * scale)
                rect = _put(pixels, box, x, y, over=self._bypass)
            damage = _find_damage_in(self._shown, pixels, (self._box_rect, rect))
        visible = view.kind != "hidden"
        with self._changed:
            self._hits = ((left, top), shape) if visible else None
        region = ((left, top, left + shape.width, top + shape.height),) if visible else ()
        region += (mark_box(scale=scale),) if self._bypass else ()
        if damage is None and region == self._region_key:
            self._shown_key, self._box_rect = key, rect
            return
        with self._changed:
            if not self._changed.wait_for(lambda: any(self._free), timeout=0.2):
                self._dirty = True
                return
            index = self._free.index(True)
            self._free[index] = False
        self._memory[index * self._length : (index + 1) * self._length] = pixels.tobytes()
        self._shown, self._shown_key, self._box_rect = pixels, key, rect
        if region != self._region_key:
            self._set_input_region(region)
        left, top, right, bottom = damage or (0, 0, 1, 1)
        self._connection.send(self._surface, 1, pack_uints(self._buffers[index], 0, 0))
        self._connection.send(self._surface, 9, pack_uints(left, top, right - left, bottom - top))
        self._connection.send(self._surface, 6)

    def _set_input_region(self, boxes: tuple[Box, ...]) -> None:
        """Let only `boxes`, in logical pixels of the surface, take the pointer; clicks anywhere else pass through."""
        region = self._connection.create(self._compositor, 1)
        for left, top, right, bottom in boxes:
            self._connection.send(region, 1, pack_uints(left, top, right - left, bottom - top))
        self._connection.send(self._surface, 5, pack_uints(region))
        self._connection.send(region, 0)
        self._region_key = boxes

    # --- events, on the reader thread ---

    def _handle_layer(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            serial = struct.unpack_from("<I", body)[0]
            self._connection.send(self._layer, 6, pack_uints(serial))
            self._configured.set()
        elif opcode == 1:
            with self._changed:
                self._closed = True
                self._changed.notify_all()

    def _handle_seat(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            self._capabilities = struct.unpack("<I", body)[0]
            self._ensure_pointer()

    def _ensure_pointer(self) -> None:
        """Listen to the pointer once the seat has one; a seat that never had one must not be asked for it."""
        with self._changed:
            if self._pointer or not self._seat or not self._capabilities & POINTER_CAPABILITY:
                return
            self._pointer = self._connection.create(self._seat, 0, handler=self._handle_pointer)
            if self._shapes:
                self._shape_device = self._connection.create(self._shapes, 1, after=pack_uints(self._pointer))

    def _handle_pointer(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            serial, surface, x, y = struct.unpack_from("<IIii", body)
            self._point = (x / 256, y / 256) if surface == self._surface else None
            if self._point and self._shape_device:
                self._connection.send(self._shape_device, 1, pack_uints(serial, DEFAULT_CURSOR))
        elif opcode == 1:
            self._point = None
        elif opcode == 2 and self._point:
            x, y = struct.unpack_from("<ii", body, 4)
            self._point = (x / 256, y / 256)
        elif opcode == 3 and self._point:
            button, state = struct.unpack_from("<II", body, 8)
            name = self._button_under(self._point)
            if button == LEFT_BUTTON and state == PRESSED and name:
                self._on_press(name)
        hover = self._button_under(self._point)
        if hover != self._view.hover:
            with self._changed:
                self._view, self._dirty = replace(self._view, hover=hover), True
                self._changed.notify_all()

    def _button_under(self, point: tuple[float, float] | None) -> str:
        """Return the button under `point`, in logical pixels of the surface, while the box takes the pointer."""
        hits = self._hits
        if point is None or hits is None:
            return ""
        (left, top), shape = hits
        return find_button((point[0] - left, point[1] - top), shape)


def find_buttons(view: View, *, output: tuple[int, int], bypass: bool, scale: int = 1) -> dict[str, Box]:
    """Return where the buttons of `view` are on an output of `output` logical pixels, for a person or a bench to press.

    While something runs they stay in one place, whatever the panel says.
    """
    shape = measure(view, scale=scale)
    surface_left, surface_top = _find_surface(output, bypass=bypass)
    left, top = place(shape, bypass=bypass)
    x, y = surface_left + left, surface_top + top
    return {name: (x + box[0], y + box[1], x + box[2], y + box[3]) for name, box in shape.buttons}


def to_view(text: str, tone: str) -> View:
    """Return the view of `text` in `tone`: what runs, with Stop, or how it ended; `listening` means his words."""
    kind = "hearing" if tone == "listening" else tone if tone in KINDS else "working"
    return View(kind=kind, text=text, stop=kind == "working")


def find_damage(
    before: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
    after: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
) -> Box | None:
    """Return the smallest box of buffer pixels in which `after` differs from `before`, or None when nothing does."""
    differs = np.any(before != after, axis=2)
    rows, columns = np.flatnonzero(differs.any(axis=1)), np.flatnonzero(differs.any(axis=0))
    if not rows.size:
        return None
    return (int(columns[0]), int(rows[0]), int(columns[-1]) + 1, int(rows[-1]) + 1)


class _Motion:
    """The panel's motion over time: when the box began to appear or go, and which words settle or glide since when.

    Only his words move, while nothing else runs: the box rises in as they begin, a corrected word settles and a new
    line glides in. Work shows at once and stays still. A box sinks away when nothing is left to show, and a new view
    during that brings it back at once. With the desktop's animations off nothing moves at all.
    """

    def __init__(self, *, moves: bool, level: Callable[[], float] | None = None) -> None:
        self._moves = moves
        self._level_source, self._level = level, 0.0
        self._level_at: float | None = None
        self._arrive_from, self._fresh = -math.inf, frozenset[int]()
        self._visible = False
        self._last: tuple[View, Shape] = (View(), Shape())
        self._appear_from = self._hide_from = -math.inf
        self._kind, self._words, self._rows, self._height, self._width = "hidden", "", 0, 0, 0
        self._settle_from, self._changed = -math.inf, frozenset[int]()
        self._glide_from, self._grew = -math.inf, False
        self._breath_from: float | None = None

    @property
    def drawn(self) -> tuple[View, Shape]:
        """Return the view the frame shows and its shape: the one now, or the one that still sinks away."""
        return self._last

    def floor(self, view: View) -> int:
        """Return the narrowest the box of `view` may be: as wide as his words were so far, while he speaks on."""
        return self._width if view.kind == self._kind == "hearing" else 0

    def frame(self, view: View, shape: Shape, *, now: float) -> Motion:
        """Return the motion of `view` laid out as `shape` at `now`, starting what its change starts."""
        quiet = self._moves and view.kind == "hearing" and not view.stop
        if view.kind != "hidden":
            if not self._visible:
                gone = now - self._hide_from >= VANISH
                self._appear_from = now - APPEAR * HEAD_START if quiet and gone else -math.inf
                self._visible = True
            self._last = (view, shape)
        elif self._visible:
            self._visible = False
            self._hide_from = now if self._moves else -math.inf
        if quiet and view.kind == "hearing" and view.text != self._words:
            fresh = new_words(self._words if self._kind == "hearing" else "", view.text)
            if fresh:
                self._arrive_from, self._fresh = now, fresh
        if view.kind == self._kind == "hearing" and quiet and view.text != self._words:
            changed = settle_words(self._words, view.text)
            if changed:
                self._settle_from, self._changed = now, changed
            if len(shape.rows) > self._rows:
                self._glide_from, self._grew = now, shape.height > self._height
        elif view.kind != self._kind or not quiet:
            self._settle_from = self._glide_from = -math.inf
        if not quiet:
            self._arrive_from = -math.inf
        self._kind, self._words, self._rows = view.kind, view.text, len(shape.rows)
        self._height, self._width = shape.height, shape.width
        if not (quiet and view.text):
            self._breath_from = None
        elif self._breath_from is None:
            self._breath_from = now
        if self._visible:
            risen = _ease_out(min(1.0, (now - self._appear_from) / APPEAR))
            alpha, drop = risen, RISE * (1 - risen)
        else:
            sunk = min(1.0, (now - self._hide_from) / VANISH)
            alpha, drop = 1 - sunk**2, RISE * _ease_out(sunk)
        settle = min(1.0, (now - self._settle_from) / SETTLE)
        glide = max(0.0, 1 - (now - self._glide_from) / GLIDE)
        arrive = min(1.0, (now - self._arrive_from) / ARRIVE)
        level = None
        if self._breath_from is not None and self._level_source is not None:
            target = min(1.0, max(0.0, self._level_source()))
            if self._level_at is not None:
                gap = max(0.0, now - self._level_at)
                self._level += (target - self._level) * (1 - math.exp(-gap / (ATTACK if target > self._level else RELEASE)))
            self._level_at = now
            level = round(self._level * LEVEL_STEPS) / LEVEL_STEPS
        else:
            self._level, self._level_at = 0.0, None
        return Motion(
            alpha=alpha,
            drop=drop,
            breath=(now - self._breath_from) / BREATH * math.tau if self._breath_from is not None else None,
            settle=settle,
            changed=self._changed if settle < 1 else frozenset(),
            glide=1 - _ease_out(1 - glide) if glide > 0 else 0.0,
            grew=self._grew and glide > 0,
            level=level,
            fresh=self._fresh if arrive < 1 else frozenset(),
            arrive=arrive,
        )

    def pause(self, view: View, *, now: float) -> float | None:
        """Return the seconds until the next frame of motion, or None when nothing moves."""
        moving = (
            now - self._appear_from < APPEAR
            or now - self._hide_from < VANISH
            or now - self._settle_from < SETTLE
            or now - self._glide_from < GLIDE
            or now - self._arrive_from < ARRIVE
        )
        if moving:
            return FRAME
        if self._breath_from is not None and view.kind == "hearing":
            return FRAME if self._level_source is not None and self._level > QUIET_LEVEL else BREATH_FRAME
        if view.kind == "asking":
            return COUNTDOWN_FRAME
        return None


def _is_working(view: View) -> bool:
    """Say whether work runs in `view`, so that it is drawn only as often as the engine can afford."""
    return view.stop or view.kind in ("working", "asking")


def _find_damage_in(
    before: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
    after: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
    rects: tuple[Box | None, ...],
) -> Box | None:
    """Return the damage between `before` and `after` within the box around `rects`, the only pixels that can differ."""
    present = [rect for rect in rects if rect is not None]
    if not present:
        return None
    left, top = min(rect[0] for rect in present), min(rect[1] for rect in present)
    right, bottom = max(rect[2] for rect in present), max(rect[3] for rect in present)
    found = find_damage(before[top:bottom, left:right], after[top:bottom, left:right])
    return found and (found[0] + left, found[1] + top, found[2] + left, found[3] + top)


def _find_surface(output: tuple[int, int], *, bypass: bool) -> tuple[int, int]:
    """Return the top left corner of the panel's surface on an output of `output` logical pixels, as it is anchored."""
    width, height = surface_size(bypass=bypass)
    return (output[0] - width) // 2, output[1] - height


def _ease_out(share: float) -> float:
    return 1 - (1 - share) ** 3


def _put(
    pixels: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
    picture: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]],
    x: int,
    y: int,
    *,
    over: bool,
) -> Box | None:
    """Put `picture` into `pixels` at (x, y), cut to the buffer; over what is there when `over`, else in its place.

    Both are wl_shm's premultiplied pixels. Return the box of the buffer that changed, or None when none did.
    """
    height, width = pixels.shape[:2]
    left, top = max(0, x), max(0, y)
    right, bottom = min(width, x + picture.shape[1]), min(height, y + picture.shape[0])
    if right <= left or bottom <= top:
        return None
    part = picture[top - y : bottom - y, left - x : right - x]
    if over:
        below = pixels[top:bottom, left:right].astype(np.uint16)
        part = np.minimum(255, part.astype(np.uint16) + below * (255 - part[..., 3:4]) // 255).astype(np.uint8)
    pixels[top:bottom, left:right] = part
    return (left, top, right, bottom)


@lru_cache(maxsize=48)
def _shadow_pixels(
    width: int, height: int, scale: int, radius: int
) -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
    """Return the shadow of a box `width` by `height` as wl_shm pixels, once for each size; copy it before drawing."""
    return _to_wayland_pixels(paint_shadow(width, height, scale=scale, radius=radius))


def _to_wayland_pixels(image: Image.Image) -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
    """Turn RGBA into wl_shm's ARGB8888: premultiplied alpha, stored blue, green, red, alpha."""
    rgba = np.asarray(image, dtype=np.uint16)
    alpha = rgba[..., 3:4]
    return np.concatenate([rgba[..., 2::-1] * alpha // 255, alpha], axis=2).astype(np.uint8)

