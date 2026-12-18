"""Line up two pictures of a scrolled list, to know how far it moved and where an earlier picture's rows are now.

Scrolling moves a list's rows, so a row of pixels in one picture appears in the other, some distance higher or lower.
Rows of a single colour, such as the gaps between items, fit anywhere and are left out.
"""

import numpy as np

from wingsuit.settle import Box

__all__ = ["MATCH", "find_shift", "find_strip", "shift_picture"]

MATCH = 0.6
"""The share of the distinct rows that must line up for two pictures to show the same list at some distance.

A row under the pointer may light up and the pointer's label covers a few rows, so a full match is not to be had.
"""
LEAST_OVERLAP = 40
"""Rows that two pictures must share for a distance to count."""
STRETCHES, TOLERANCE = 24, 3.0
"""Stretches a row is cut into for comparing, and the mean difference in brightness, of 255, that still agrees."""
STRIP, SCROLL_BAR = 300, 20
"""Half the width of the columns compared around the point that scrolls, and the room left for a scroll bar."""


def find_shift(before: np.ndarray, after: np.ndarray, box: Box) -> tuple[int, float]:
    """Return how many pixels the list inside `box` moved up from `before` to `after`, and the share of rows that agree.

    A positive distance means the list scrolled down: the row at y in `after` was at y + distance in `before`. Rows
    are compared by the brightness of a few dozen stretches each, within a tolerance, since a list that stopped at a
    fraction of a pixel draws its text a little differently. The distance with the most agreeing rows, less the rows
    that disagree, wins: a list's rows look alike, so a distance of a whole number of items lines up their borders,
    but not their texts.
    """
    left, top, right, bottom = box
    old, new = _sum_up_rows(before[top:bottom, left:right]), _sum_up_rows(after[top:bottom, left:right])
    distinct = _is_distinct(before[top:bottom, left:right])
    height = bottom - top
    best, best_score = (0, 0.0), -height
    for distance in range(-(height - LEAST_OVERLAP), height - LEAST_OVERLAP + 1):
        if distance >= 0:
            was, now, counted = old[distance:], new[: height - distance], distinct[distance:]
        else:
            was, now, counted = old[: height + distance], new[-distance:], distinct[: height + distance]
        if counted.sum() < LEAST_OVERLAP // 2:
            continue
        agree = np.abs(was[counted] - now[counted]).mean(axis=1) < TOLERANCE
        score = 2 * int(agree.sum()) - agree.size
        if score > best_score or (score == best_score and abs(distance) < abs(best[0])):
            best, best_score = (distance, float(agree.mean())), score
    return best


def find_strip(region: Box, point: tuple[int, int], *, half: int = STRIP) -> Box:
    """Return the columns around `point` that a scroll moved, inside the `region` that changed, all its rows kept.

    A narrow strip leaves out what does not scroll beside a list, such as its scroll bar.
    """
    left, top, right, bottom = region
    return max(left, point[0] - half), top, min(right - SCROLL_BAR, point[0] + half), bottom


def shift_picture(picture: np.ndarray, *, box: Box, distance: int, filler: np.ndarray) -> np.ndarray:
    """Return `picture` with the rows inside `box` moved up by `distance`, as the list shows them after that scroll.

    Rows that `picture` did not show are taken from `filler`, inverted, so that nothing there ever looks the same.
    """
    left, top, right, bottom = box
    moved = picture.copy()
    inside = moved[top:bottom, left:right]
    inside[:] = 255 - filler[top:bottom, left:right]
    height = bottom - top
    if distance >= 0:
        inside[: height - distance] = picture[top + distance : bottom, left:right]
    else:
        inside[-distance:] = picture[top : bottom + distance, left:right]
    return moved


def _sum_up_rows(pixels: np.ndarray) -> np.ndarray:
    """Return each row's mean brightness in `STRETCHES` stretches of equal width, the last few columns left out."""
    height, width = pixels.shape[:2]
    usable = width - width % STRETCHES
    gray = pixels[:, :usable].mean(axis=2, dtype=np.float32)
    return gray.reshape(height, STRETCHES, usable // STRETCHES).mean(axis=2)


def _is_distinct(pixels: np.ndarray) -> np.ndarray:
    """Mark the rows that hold more than one colour."""
    return (pixels != pixels[:, :1]).any(axis=(1, 2))
