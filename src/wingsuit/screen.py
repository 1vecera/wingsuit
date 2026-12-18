"""Keep the newest screen in memory: each time the compositor draws, the new frame is copied and compared."""

import io
import math
import mmap
import os
import struct
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from PIL import Image

from wingsuit.outputs import Output, fit_picture
from wingsuit.settle import TILE, Box, Change, find_change
from wingsuit.wire import Connection, WaylandError, pack_uints

__all__ = ["Frame", "Screen"]

PIXEL_ORDER = {1: "BGRX", 0: "BGRX", 0x34324258: "RGBX", 0x34324241: "RGBX"}
"""The 8-bit wl_shm formats in order of preference, with the byte order Pillow calls them by."""
PAINT_CURSOR = 0
"""Frames leave the pointer out, so that moving it never counts as a change."""
KEEP_CHANGES = 2000
KEEP_REPLACED = 4
"""Frames kept that a large change replaced: mostly pages that were left, as they looked last."""
LARGE_AREA, LARGE_TILES = 0.1, 0.05
"""Shares of the screen that both the box of a change and its changed tiles reach when it counts as large.

A new page reaches both. The pointer moving far spans a large box over few tiles, a drop-down list covers less of the
screen, and typing changes few tiles.
"""


@dataclass(frozen=True)
class Frame:
    """One copy of the screen; `at` is its time.monotonic moment and `serial` counts the frames.

    `raw` holds the output's own pixels. The frame shows them as a picture of `size`, the output's logical size, which
    on a HiDPI screen is smaller: the planner sees that picture, and every point and box above the screen is in it.
    """

    raw: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]
    order: str
    at: float
    serial: int
    taken: float = 0.0
    """The time.monotonic moment it was copied out of shared memory, as a picture for the planner is taken."""
    size: tuple[int, int] | None = None
    """Width and height of the picture, or None for the size of `raw`."""

    @classmethod
    def from_pixels(cls, pixels: np.ndarray, *, like: "Frame", taken: float) -> "Frame":
        """Make a frame that shows `pixels`, height x width x RGB, with the moment and serial of the frame `like`."""
        raw = np.zeros((*pixels.shape[:2], 4), np.uint8)
        raw[..., :3] = pixels[..., ::-1]
        return cls(raw, "BGRX", like.at, like.serial, taken=taken)

    @property
    def picture_size(self) -> tuple[int, int]:
        """Width and height of the picture."""
        return self.size or (self.raw.shape[1], self.raw.shape[0])

    @cached_property
    def pixels(self) -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
        """The picture, height x width x RGB, made once."""
        return np.asarray(_shrink(self.raw, order=self.order, size=self.picture_size))

    def image(self) -> Image.Image:
        """Return the picture as a Pillow image of its own."""
        return Image.fromarray(self.pixels)

    def area(self, box: Box) -> np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]:
        """Return the part of the picture inside `box`, made from the matching pixels alone unless the whole is made.

        A small area costs a fraction of a millisecond where the whole picture of a 4K screen costs about 12.
        """
        width, height = self.picture_size
        left, top, right, bottom = max(0, box[0]), max(0, box[1]), min(width, box[2]), min(height, box[3])
        if right <= left or bottom <= top:
            return np.zeros((max(0, bottom - top), max(0, right - left), 3), np.uint8)
        if "pixels" in self.__dict__:
            return self.pixels[top:bottom, left:right]
        across, down = self.raw.shape[1] / width, self.raw.shape[0] / height
        rows = slice(math.floor(top * down), math.ceil(bottom * down))
        columns = slice(math.floor(left * across), math.ceil(right * across))
        return np.asarray(_shrink(self.raw[rows, columns], order=self.order, size=(right - left, bottom - top)))

    def jpeg(self, quality: int = 80, max_side: int | None = None) -> bytes:
        """Encode as JPEG, first shrunk so that the longer side is at most `max_side`."""
        image = self.image()
        if max_side and max(image.size) > max_side:
            image.thumbnail((max_side, max_side), Image.Resampling.BILINEAR, reducing_gap=2.0)
        encoded = io.BytesIO()
        image.save(encoded, "JPEG", quality=quality)
        return encoded.getvalue()


class Screen:
    """The live picture of one output, refreshed on the connection's reader thread.

    Two shared buffers take turns: the compositor fills one while the other holds the newest frame. `changed` is
    notified for every frame that differs from the one before it, and `changes` lists those differences as
    `sort_change` returned them. `replaced` keeps the moment and the frame that each large change replaced, once
    for a run of large changes such as an animated page switch.
    """

    def __init__(self, connection: Connection, *, output: str | None = None) -> None:
        """Start the capture of the output called `output`, or else of the first, and wait for its first frame."""
        self.changed = threading.Condition()
        self.changes: deque[Change] = deque(maxlen=KEEP_CHANGES)
        self.sort_change: Callable[[Change], Change] = lambda change: change
        self.replaced: deque[tuple[float, Frame]] = deque(maxlen=KEEP_REPLACED)
        self.size = (0, 0)
        self._connection = connection
        self._formats: list[int] = []
        self._wanted = (0, 0)
        self._format = -1
        self._buffers: list[int] = []
        self._views: list[np.ndarray[tuple[int, int], np.dtype[np.uint32]]] = []
        self._newest: np.ndarray[tuple[int, int], np.dtype[np.uint32]] = np.zeros((0, 0), dtype=np.uint32)
        self._order = ""
        self._filling = 0
        self._serial = 0
        self._at = 0.0
        self._large = False
        self._drawn_at: float | None = None
        self._damage: list[Box] = []
        self._frame_id = 0
        self._shm = connection.bind("wl_shm", 1)
        self._output = Output.choose(connection, output)
        self.output = self._output.id
        self._modern = bool(
            connection.version("ext_image_copy_capture_manager_v1")
            and connection.version("ext_output_image_capture_source_manager_v1")
        )
        if self._modern:
            sources = connection.bind("ext_output_image_capture_source_manager_v1", 1)
            copies = connection.bind("ext_image_copy_capture_manager_v1", 1)
            source = connection.create(sources, 0, after=pack_uints(self.output))
            after = pack_uints(source, PAINT_CURSOR)
            self._session = connection.create(copies, 0, after=after, handler=self._handle_session)
        else:
            self._manager = connection.bind("zwlr_screencopy_manager_v1", 3)
            self._request_old_frame()
        self._wait_for_first_frame()

    @property
    def name(self) -> str:
        """Return the name of the output that is captured, such as `DP-1`, or an empty string when it has none."""
        return self._output.name

    def describe(self) -> str:
        """Say which output is captured: its name, its size in logical pixels and its scale."""
        return self._output.describe()

    @property
    def picture_size(self) -> tuple[int, int]:
        """Width and height of the frames' pictures: the output's logical size, smaller where a model would shrink it."""
        width, height = self._output.logical_size
        if not 0 < width <= self.size[0] or not 0 < height <= self.size[1]:
            width, height = self.size
        return fit_picture(width, height)

    @property
    def tile(self) -> int:
        """Side in the output's own pixels of the tiles that changes are counted in: TILE logical pixels."""
        return TILE * max(1, round(self.size[0] / max(1, self.picture_size[0])))

    def to_picture(self, box: Box) -> Box:
        """Turn a box in the output's own pixels, such as a change's, into the pixels of the picture."""
        return _rescale(box, self.picture_size, self.size)

    def from_logical(self, box: Box) -> tuple[Box, Box]:
        """Turn a box in logical pixels, such as a panel's, into the picture's pixels and the output's own."""
        logical = self._output.logical_size
        return _rescale(box, self.picture_size, logical), _rescale(box, self.size, logical)

    def frame(self) -> Frame:
        """Copy the newest frame out of shared memory."""
        with self.changed:
            if self._connection.error:
                raise WaylandError(self._connection.error)
            raw = self._newest.copy().view(np.uint8).reshape(*self._newest.shape, 4)
            return Frame(raw, self._order, self._at, self._serial, taken=time.monotonic(), size=self.picture_size)

    def _wait_for_first_frame(self) -> None:
        with self.changed:
            self.changed.wait_for(lambda: self._serial or self._connection.error, timeout=4)
        if self._connection.error:
            raise WaylandError(self._connection.error)
        if not self._serial:
            raise WaylandError("the compositor sends no picture; its window may be hidden or its output switched off")

    # --- ext-image-copy-capture-v1: the session itself waits for the next damage ---

    def _handle_session(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            self._wanted = struct.unpack("<II", body)
        elif opcode == 1:
            self._formats.append(struct.unpack("<I", body)[0])
        elif opcode == 4:
            width, height = self._wanted
            self._allocate(width, height, stride=width * 4, formats=self._formats)
            self._formats = []
            if not self._frame_id:
                self._request_frame()
        elif opcode == 5:
            raise WaylandError("the compositor ended the screen capture; the output is gone")

    def _request_frame(self) -> None:
        self._damage, self._drawn_at = [], None
        width, height = self.size
        self._frame_id = self._connection.create(self._session, 0, handler=self._handle_frame)
        self._connection.send(self._frame_id, 1, pack_uints(self._buffers[self._filling]))
        self._connection.send(self._frame_id, 2, pack_uints(0, 0, width, height))
        self._connection.send(self._frame_id, 3)

    def _handle_frame(self, opcode: int, body: bytes) -> None:
        if opcode == 1:
            self._add_damage(body)
        elif opcode == 2:
            self._drawn_at = _read_time(body)
        elif opcode in (3, 4):
            self._connection.send(self._frame_id, 0)
            if opcode == 3:
                self._publish()
            elif struct.unpack("<I", body)[0] == 2:
                raise WaylandError("the compositor ended the screen capture; the output is gone")
            else:
                time.sleep(0.005)
            self._request_frame()

    # --- wlr-screencopy-v1: each frame asks to be sent on the next damage ---

    def _request_old_frame(self) -> None:
        self._damage, self._drawn_at = [], None
        after = pack_uints(PAINT_CURSOR, self.output)
        self._frame_id = self._connection.create(self._manager, 0, after=after, handler=self._handle_old_frame)

    def _handle_old_frame(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            shm_format, width, height, stride = struct.unpack("<IIII", body)
            self._allocate(width, height, stride=stride, formats=[shm_format])
        elif opcode == 6:
            copy = 2 if self._serial else 0
            self._connection.send(self._frame_id, copy, pack_uints(self._buffers[self._filling]))
        elif opcode == 4:
            self._add_damage(body)
        elif opcode in (2, 3):
            self._connection.send(self._frame_id, 1)
            if opcode == 2:
                self._drawn_at = _read_time(body)
                self._publish()
            else:
                time.sleep(0.005)
            self._request_old_frame()

    # --- shared by both ---

    def _add_damage(self, body: bytes) -> None:
        x, y, width, height = struct.unpack("<iiii", body)
        self._damage.append((max(0, x), max(0, y), min(self.size[0], x + width), min(self.size[1], y + height)))

    def _allocate(self, width: int, height: int, *, stride: int, formats: list[int]) -> None:
        usable = [known for known in PIXEL_ORDER if known in formats]
        if not usable:
            raise WaylandError(f"the compositor offers no 8-bit RGB capture, only {[hex(item) for item in formats]}")
        if (width, height) == self.size and usable[0] == self._format:
            return
        length = stride * height
        descriptor = os.memfd_create("wingsuit-screen", os.MFD_CLOEXEC)
        os.ftruncate(descriptor, length * 2)
        memory = mmap.mmap(descriptor, length * 2)
        pool = self._connection.create(self._shm, 0, after=pack_uints(length * 2), fds=(descriptor,))
        os.close(descriptor)
        for buffer in self._buffers:
            self._connection.send(buffer, 0)
        shape = pack_uints(width, height, stride, usable[0])
        buffers = [self._connection.create(pool, 0, after=pack_uints(i * length) + shape) for i in range(2)]
        self._connection.send(pool, 1)
        pixels = np.frombuffer(memory, dtype=np.uint32).reshape(2, height, stride // 4)[:, :, :width]
        self._buffers, self._views, self._format = buffers, [pixels[0], pixels[1]], usable[0]
        self.size = (width, height)
        self._tile = self.tile

    def _publish(self) -> None:
        now = time.monotonic()
        at = self._drawn_at if self._drawn_at and 0 <= now - self._drawn_at < 0.5 else now
        width, height = self.size
        box = (0, 0, width, height)
        if self._damage:
            lefts, tops, rights, bottoms = zip(*self._damage, strict=True)
            box = (min(lefts), min(tops), max(rights), max(bottoms))
        new, old = self._views[self._filling], self._newest
        resized = new.shape != old.shape
        if resized:
            box, old = (0, 0, width, height), ~new
        change = find_change(new, old, within=box, at=at, serial=self._serial + 1, tile=self._tile)
        large = change is not None and _is_large(change.box, change.tiles, size=self.size)
        keep = large and not self._large and not resized
        order, drawn, serial = self._order, self._at, self._serial
        with self.changed:
            self._filling = 1 - self._filling
            self._newest, self._order = new, PIXEL_ORDER[self._format]
            self._serial += 1
            self._at = at
            if change:
                self._large = large
                self.changes.append(self.sort_change(change))
            self.changed.notify_all()
        if keep:  # after waking the waiters; the compositor fills the old buffer only once this returns
            left = Frame(old.copy().view(np.uint8).reshape(*old.shape, 4), order, drawn, serial, size=self.picture_size)
            with self.changed:
                self.replaced.append((at, left))


def _rescale(box: Box, to: tuple[int, int], source: tuple[int, int]) -> Box:
    """Scale `box` from a space of size `source` to one of size `to`, rounding outwards and keeping it inside."""
    across, down = to[0] / source[0], to[1] / source[1]
    left, top, right, bottom = box
    return (
        max(0, math.floor(left * across)),
        max(0, math.floor(top * down)),
        min(to[0], math.ceil(right * across)),
        min(to[1], math.ceil(bottom * down)),
    )


def _shrink(raw: np.ndarray, *, order: str, size: tuple[int, int]) -> Image.Image:
    """Turn 32-bit pixels in `order` into an RGB picture of `size`, each picture pixel the mean of the pixels it covers.

    A whole-number ratio, such as 2 at scale 2, averages square blocks, which is fast; any other is resampled.
    """
    raw = np.ascontiguousarray(raw)
    height, width = raw.shape[:2]
    image = Image.frombuffer("RGB", (width, height), raw, "raw", order, width * 4, 1)
    if (width, height) == size:
        return image
    factor = width // size[0]
    if factor * size[0] == width and factor * size[1] == height:
        return image.reduce(factor)
    return image.resize(size, Image.Resampling.BOX)


def _is_large(
    box: Box, tiles: np.ndarray[tuple[int, int], np.dtype[np.bool_]], *, size: tuple[int, int]
) -> bool:
    """Say whether a change with `box` and `tiles` covers enough of a screen of `size` to be a new page."""
    left, top, right, bottom = box
    return (right - left) * (bottom - top) >= LARGE_AREA * size[0] * size[1] and tiles.mean() >= LARGE_TILES


def _read_time(body: bytes) -> float:
    high, low, nanoseconds = struct.unpack_from("<III", body)
    return (high << 32 | low) + nanoseconds / 1e9
