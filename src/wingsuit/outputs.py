"""Learn an output's size in the compositor's logical pixels, which apps lay out in and the pointer moves through.

On a HiDPI screen the captured frames have more pixels than the logical layout: 3840 x 2400 at scale 2 is 1920 x 1200
logical pixels. xdg-output says the logical size exactly, also at fractional scales; without it the size follows from
the output's whole-number scale.
"""

import math
import struct
from dataclasses import dataclass

from wingsuit.wire import Connection, WaylandError, pack_uints, read_string

__all__ = ["MAX_EDGE", "MAX_TOKENS", "Output", "fit_picture"]

MAX_EDGE, MAX_TOKENS, TOKEN_SIDE = 2576, 4784, 28
"""The largest picture Claude takes in without shrinking it: the longer side, the image tokens, and the side of the
square each token covers, for Claude 4.7 and later. A picture that it shrinks would no longer match its coordinates.
"""
CURRENT_MODE = 1


@dataclass
class Output:
    """One wl_output, followed on the connection's reader thread: its mode in pixels, its scale and logical size."""

    id: int = 0
    mode: tuple[int, int] = (0, 0)
    scale: int = 1
    logical: tuple[int, int] | None = None
    """The size xdg-output gives, or None when the compositor does not offer it."""
    name: str = ""
    """The connector's name, such as `DP-1`, from wl_output version 4 or xdg-output version 2."""
    position: tuple[int, int] = (0, 0)
    """The top left corner in the layout's logical pixels, which is negative for a screen left of the first."""

    @classmethod
    def follow(cls, connection: Connection, *, index: int = 0) -> "Output":
        """Bind the `index`-th output and its xdg-output; call `connection.roundtrip()` before reading the sizes."""
        output = cls()
        output.id = connection.bind("wl_output", 4, index=index, handler=output._handle_output)
        if connection.version("zxdg_output_manager_v1"):
            manager = connection.bind("zxdg_output_manager_v1", 2)
            connection.create(manager, 1, after=pack_uints(output.id), handler=output._handle_xdg)
        return output

    @classmethod
    def choose(cls, connection: Connection, name: str | None = None) -> "Output":
        """Return the output called `name`, or the first when there is no `name`, ready to read once the connection
        has done a roundtrip.

        With a `name` every output is bound to learn its name; the ones not chosen only sit idle. Raise WaylandError,
        saying which there are, when none has that name. A compositor that tells no names has nothing to match, so it
        gives the first.
        """
        count = sum(1 for interface, _, _ in connection.globals if interface == "wl_output")
        if not name or count < 2:
            return cls.follow(connection)
        outputs = [cls.follow(connection, index=index) for index in range(count)]
        connection.roundtrip()
        chosen = next((output for output in outputs if output.name == name), None)
        if chosen is None and not any(output.name for output in outputs):
            return outputs[0]
        if chosen is None:
            raise WaylandError(f"no screen is called {name}; there are {', '.join(o.name or '?' for o in outputs)}")
        return chosen

    @property
    def logical_size(self) -> tuple[int, int]:
        """Return the output's size in logical pixels, from xdg-output or else from the mode and the scale."""
        if self.logical and min(self.logical) > 0:
            return self.logical
        width, height = self.mode
        return -(-width // self.scale), -(-height // self.scale)

    def describe(self) -> str:
        """Return what to say of the output: its name, its size in logical pixels and its scale."""
        width, height = self.logical_size
        return f"{self.name or 'the first screen'}, {width}x{height} at scale {self.scale}"

    def _handle_output(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            self.position = struct.unpack_from("<ii", body)
        elif opcode == 4:
            self.name = self.name or read_string(body, 0)[0]
        elif opcode == 1:
            flags, width, height = struct.unpack_from("<Iii", body)
            if flags & CURRENT_MODE:
                self.mode = (width, height)
        elif opcode == 3:
            self.scale = max(1, struct.unpack("<i", body)[0])

    def _handle_xdg(self, opcode: int, body: bytes) -> None:
        if opcode == 0:
            self.position = struct.unpack("<ii", body)
        elif opcode == 1:
            self.logical = struct.unpack("<ii", body)
        elif opcode == 3:
            self.name = read_string(body, 0)[0]


def fit_picture(width: int, height: int, *, max_edge: int = MAX_EDGE, max_tokens: int = MAX_TOKENS) -> tuple[int, int]:
    """Return the largest size of the same shape as `width` x `height` that a model takes in without shrinking it."""

    def fits(w: int, h: int) -> bool:
        across, down = math.ceil(w / TOKEN_SIDE), math.ceil(h / TOKEN_SIDE)
        return across * TOKEN_SIDE <= max_edge and down * TOKEN_SIDE <= max_edge and across * down <= max_tokens

    if fits(width, height):
        return width, height
    if height > width:
        tall, wide = fit_picture(height, width, max_edge=max_edge, max_tokens=max_tokens)
        return wide, tall
    low, high = 1, width
    while low + 1 < high:
        middle = (low + high) // 2
        if fits(middle, max(round(middle * height / width), 1)):
            low = middle
        else:
            high = middle
    return low, max(round(low * height / width), 1)
