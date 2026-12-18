"""Decide when the screen has settled after an action, from the list of areas that changed."""

from dataclasses import dataclass

import numpy as np

__all__ = ["TILE", "Change", "Motion", "Settled", "Settler", "find_change"]

TILE = 32
"""Side in logical pixels of the squares in which changes are counted and repeated motion is tracked.

On a HiDPI output a tile has as many more pixels as the scale, so that a page's change fills the same share of the
tiles at every scale: with tiles of 32 device pixels at scale 2, a new page counted as a small change.
"""
CARET_WIDTH, CARET_HEIGHTS = 4, (8, 80)
"""Most width and least and most height of a text caret, in pixels at scale 1."""
CARET_MEMORY = 2.0
REPEAT_GAP, REPEAT_SPAN, REPEAT_COUNT, REPEAT_FRESH = 1.2, 0.4, 3, 0.7
LONG_AGO = -1e9
ANIMATION_SPAN, ANIMATION_COUNT = 0.5, 5

Box = tuple[int, int, int, int]
"""Left, top, right and bottom in pixels, right and bottom excluded."""


@dataclass(frozen=True, kw_only=True)
class Change:
    """One new frame that differs from the one before it."""

    at: float
    serial: int
    box: Box
    tiles: np.ndarray[tuple[int, int], np.dtype[np.bool_]]
    blink: bool = False
    """The change is only a text caret that blinks in its place."""
    tile: int = TILE
    """Side of a tile in the frame's own pixels."""


@dataclass(frozen=True, kw_only=True)
class Settled:
    """How the screen reacted: what changed, for how long and why the wait ended."""

    changed: bool
    region: Box | None
    ms: float
    reason: str
    """`quiet`, `unchanged`, `moving` (only an animation goes on), `cap` or `cancelled`."""
    tiles: int = 0
    """How many tiles changed, leaving out those that only went on moving."""


class Motion:
    """Remember what moves without any action, such as spinners, videos and blinking carets."""

    def __init__(self, shape: tuple[int, int]) -> None:
        """Start with a still screen of `shape` tiles."""
        self.shape = shape
        self._started = np.full(shape, LONG_AGO)
        self._last = np.full(shape, LONG_AGO)
        self._count = np.zeros(shape, dtype=np.int64)
        self._carets: dict[Box, float] = {}

    def note_idle(self, change: Change) -> None:
        """Count a change that no action caused towards repeated motion in its tiles."""
        fresh = change.tiles & (change.at - self._last > REPEAT_GAP)
        self._started[fresh] = change.at
        self._count[fresh] = 0
        self._count[change.tiles] += 1
        self._last[change.tiles] = change.at

    def moving(self, now: float) -> np.ndarray[tuple[int, int], np.dtype[np.bool_]]:
        """Return the tiles that have kept changing on their own until just before `now`."""
        lasting = self._last - self._started >= REPEAT_SPAN
        return (self._count >= REPEAT_COUNT) & lasting & (now - self._last < REPEAT_FRESH)

    def is_blink(self, change: Change) -> bool:
        """Say whether `change` is a text caret that was seen at this place moments ago, and remember it."""
        left, top, right, bottom = change.box
        scale = change.tile / TILE
        low, high = CARET_HEIGHTS[0] * scale, CARET_HEIGHTS[1] * scale
        if right - left > CARET_WIDTH * scale or not low <= bottom - top <= high:
            return False
        self._carets = {box: at for box, at in self._carets.items() if change.at - at <= CARET_MEMORY}
        known = change.box in self._carets
        self._carets[change.box] = change.at
        return known


class Settler:
    """Follow the changes after one action until the screen is quiet, or shows nothing but repeated motion."""

    def __init__(
        self,
        started: float,
        *,
        quiet: float,
        first: float,
        cap: float,
        moving: np.ndarray[tuple[int, int], np.dtype[np.bool_]],
        expect: float = 0.0,
        reaction: int = 0,
    ) -> None:
        """Set the waits in seconds: `first` for a first change, `quiet` after the last one, `cap` in all.

        `moving` marks the tiles that moved before the action and so say nothing about its effect. Until changes
        have reached `reaction` tiles in all, the wait lasts at least `expect`: a hover highlight or a moved pointer
        that shows at once does not end it before the menu or dialog that the action opens.
        """
        self._start, self._quiet, self._first, self._cap = started, quiet, first, cap
        self._expect, self._reaction = expect, reaction
        self._forget_tiles(moving.shape)
        self._ignored = moving.copy()
        self._last: float | None = None
        self._region: Box | None = None
        self._animated = False

    def add(self, change: Change) -> None:
        """Take one change into account, unless it is older than the action or only a caret that blinks."""
        if change.blink or change.at < self._start:
            return
        if change.tiles.shape != self._seen.shape:
            self._forget_tiles(change.tiles.shape)
        self._seen[change.tiles] += 1
        self._since = np.where(change.tiles, np.minimum(self._since, change.at), self._since)
        repeated = change.tiles & (self._seen >= ANIMATION_COUNT) & (change.at - self._since >= ANIMATION_SPAN)
        if repeated.any():
            self._ignored |= repeated
            self._animated = True
        news = change.tiles & ~self._ignored
        if not news.any():
            return
        self._reacted |= news
        self._last = change.at
        box = change.box if not (change.tiles & self._ignored).any() else _clip_to_tiles(change.box, news, change.tile)
        self._region = box if self._region is None else _join(self._region, box)

    def deadline(self) -> float:
        """Return the moment at which the wait ends unless something else changes."""
        end = self._start + self._first if self._last is None else self._last + self._quiet
        if self._reacted.sum() < self._reaction:
            end = max(end, self._start + self._expect)
        return min(end, self._start + self._cap)

    def finish(self, now: float, *, cancelled: bool = False) -> Settled:
        """Describe the outcome as of `now`."""
        if cancelled:
            reason = "cancelled"
        elif self._last is None:
            reason = "unchanged"
        elif now >= self._start + self._cap and now < self._last + self._quiet:
            reason = "cap"
        else:
            reason = "moving" if self._animated else "quiet"
        elapsed = (now - self._start) * 1000
        return Settled(
            changed=self._last is not None, region=self._region, ms=elapsed, reason=reason, tiles=int(self._reacted.sum())
        )

    def _forget_tiles(self, shape: tuple[int, int]) -> None:
        self._ignored = np.zeros(shape, dtype=np.bool_)
        self._seen = np.zeros(shape, dtype=np.int64)
        self._since = np.full(shape, np.inf)
        self._reacted = np.zeros(shape, dtype=np.bool_)


def find_change(
    new: np.ndarray[tuple[int, int], np.dtype[np.uint32]],
    old: np.ndarray[tuple[int, int], np.dtype[np.uint32]],
    *,
    within: Box,
    at: float,
    serial: int,
    tile: int = TILE,
) -> Change | None:
    """Compare two frames inside `within` and return the area and the tiles of side `tile` that differ, or None."""
    left, top, right, bottom = within
    left -= left % tile
    top -= top % tile
    differs = new[top:bottom, left:right] != old[top:bottom, left:right]
    if not differs.size:
        return None
    by_tile_row = np.logical_or.reduceat(differs, np.arange(0, differs.shape[0], tile), axis=0)
    columns = np.flatnonzero(by_tile_row.any(axis=0))
    if not columns.size:
        return None
    rows = np.flatnonzero(differs.any(axis=1))
    tiles = np.zeros((-(-new.shape[0] // tile), -(-new.shape[1] // tile)), dtype=np.bool_)
    part = np.logical_or.reduceat(by_tile_row, np.arange(0, differs.shape[1], tile), axis=1)
    tiles[top // tile : top // tile + part.shape[0], left // tile : left // tile + part.shape[1]] = part
    box = (left + int(columns[0]), top + int(rows[0]), left + int(columns[-1]) + 1, top + int(rows[-1]) + 1)
    return Change(at=at, serial=serial, box=box, tiles=tiles, tile=tile)


def _clip_to_tiles(box: Box, tiles: np.ndarray[tuple[int, int], np.dtype[np.bool_]], tile: int = TILE) -> Box:
    rows, columns = np.flatnonzero(tiles.any(axis=1)), np.flatnonzero(tiles.any(axis=0))
    return (
        max(box[0], int(columns[0]) * tile),
        max(box[1], int(rows[0]) * tile),
        min(box[2], (int(columns[-1]) + 1) * tile),
        min(box[3], (int(rows[-1]) + 1) * tile),
    )


def _join(one: Box, other: Box) -> Box:
    return min(one[0], other[0]), min(one[1], other[1]), max(one[2], other[2]), max(one[3], other[3])
