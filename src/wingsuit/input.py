"""Send pointer and keyboard input straight to the compositor as virtual devices."""

import os
import time

from wingsuit.keymap import MODIFIERS, Key, Keymap
from wingsuit.wire import Connection, pack_fixed, pack_request, pack_uints

__all__ = ["BUTTONS", "InputError", "Keyboard", "Pointer"]

BUTTONS = {"left": 0x110, "right": 0x111}
WHEEL = 0
NOTCH = 15.0
"""Scroll distance of one wheel notch, as wlroots reports real wheels."""
XKB_V1 = 1
KEYMAP, KEY, SET_MODIFIERS = 0, 1, 2
MOTION, BUTTON, FRAME, AXIS_SOURCE, AXIS_DISCRETE = 1, 2, 4, 5, 7


class InputError(ValueError):
    """The keyboard has no such key or cannot type such a character."""


class Pointer:
    """A virtual mouse whose coordinates are the pixels of one output."""

    def __init__(self, connection: Connection, *, seat: int, output: int) -> None:
        """Create the device, tied to `output` where the compositor can do that."""
        self._connection = connection
        manager = connection.bind("zwlr_virtual_pointer_manager_v1", 2)
        if connection.version("zwlr_virtual_pointer_manager_v1") >= 2:
            self._id = connection.create(manager, 2, pack_uints(seat, output))
        else:
            self._id = connection.create(manager, 0, pack_uints(seat))
        self.position: tuple[int, int] | None = None

    def move(self, point: tuple[int, int], *, size: tuple[int, int]) -> None:
        """Jump to `point` on an output of `size` pixels."""
        self._send((MOTION, pack_uints(_now(), *point, *size)))
        self.position = point

    def press(self, button: str, *, down: bool) -> None:
        """Press or release a button where the pointer is."""
        self._send((BUTTON, pack_uints(_now(), BUTTONS[button], down)))

    def scroll(self, direction: str) -> None:
        """Turn the wheel by one notch."""
        axis, sign = int(direction in ("left", "right")), 1 if direction in ("down", "right") else -1
        notch = pack_uints(_now(), axis) + pack_fixed(NOTCH * sign) + pack_uints(sign)
        self._send((AXIS_SOURCE, pack_uints(WHEEL)), (AXIS_DISCRETE, notch))

    def _send(self, *requests: tuple[int, bytes]) -> None:
        packed = b"".join(pack_request(self._id, opcode, payload) for opcode, payload in (*requests, (FRAME, b"")))
        self._connection.send_raw(packed)


class Keyboard:
    """A virtual keyboard with one real layout, uploaded once and again only for characters it lacks."""

    def __init__(self, connection: Connection, *, seat: int) -> None:
        """Create the device and give it the layout."""
        self._connection = connection
        manager = connection.bind("zwp_virtual_keyboard_manager_v1", 1)
        self._id = connection.create(manager, 0, pack_uints(seat))
        self._keymap = Keymap()
        self._upload()

    def check_text(self, text: str) -> None:
        """Raise InputError when `text` holds a control character that no key types."""
        for character in text:
            if not character.isprintable() and not self._keymap.find_character(character) and ord(character) < 0xA0:
                raise InputError(f"cannot type the control character U+{ord(character):04X}")

    def type(self, text: str) -> None:
        """Type a short piece of text, at most EXTRA_SLOTS characters, with a key press for each character."""
        missing = [character for character in text if not self._keymap.find_character(character)]
        if missing:
            needed = [character for character in text if character in self._keymap.extra]
            self._keymap = Keymap([*missing, *needed, *self._keymap.extra])
            self._upload()
        requests, state = [], (0, 0)
        for character in text:
            key = self._keymap.find_character(character)
            if key is None:
                raise InputError(f"cannot type {character!r} (U+{ord(character):04X})")
            if (key.modifiers, key.group) != state:
                state = (key.modifiers, key.group)
                requests.append(self._pack_modifiers(*state))
            requests += [self._pack_key(key.code, down=True), self._pack_key(key.code, down=False)]
        self._connection.send_raw(b"".join([*requests, self._pack_modifiers(0, 0)]))

    def press(self, combination: str) -> None:
        """Press one combination such as `ctrl+shift+t`, `Return` or `alt`."""
        held, key = self._find_combination(combination)
        requests, active = [], 0
        for code, bit in held:
            active |= bit
            requests += [self._pack_key(code, down=True), self._pack_modifiers(active, 0)]
        if key:
            requests.append(self._pack_modifiers(active | key.modifiers, key.group))
            requests += [self._pack_key(key.code, down=True), self._pack_key(key.code, down=False)]
            requests.append(self._pack_modifiers(active, 0))
        for code, bit in reversed(held):
            active &= ~bit
            requests += [self._pack_key(code, down=False), self._pack_modifiers(active, 0)]
        self._connection.send_raw(b"".join(requests))

    def check_combination(self, combination: str) -> None:
        """Raise InputError when a part of `combination` is not a key."""
        self._find_combination(combination)

    def _find_combination(self, combination: str) -> tuple[list[tuple[int, int]], Key | None]:
        """Split a combination into its modifier keys, as code and bit, and the key they are held for."""
        names = combination.split("+")
        if combination.endswith("+"):
            names = [*combination[:-1].removesuffix("+").split("+"), "plus"] if combination != "+" else ["plus"]
        held: list[tuple[int, int]] = []
        for name in names[:-1]:
            if name.lower() not in MODIFIERS:
                raise InputError(f"{name!r} in {combination!r} is not a modifier; use ctrl, shift, alt or super")
            held.append(self._find_modifier(name))
        if names[-1].lower() in MODIFIERS:
            return [*held, self._find_modifier(names[-1])], None
        key = self._keymap.find_name(names[-1])
        if key is None:
            raise InputError(f"unknown key {names[-1]!r}; use names such as Return, Tab, Escape, Page_Down or F5")
        return held, key

    def _find_modifier(self, name: str) -> tuple[int, int]:
        symbol, bit = MODIFIERS[name.lower()]
        key = self._keymap.find_name(symbol)
        if key is None:
            raise InputError(f"the keyboard layout has no {symbol}")
        return key.code, bit

    def _upload(self) -> None:
        text = self._keymap.text.encode() + b"\0"
        descriptor = os.memfd_create("wingsuit-keymap", os.MFD_CLOEXEC)
        try:
            os.write(descriptor, text)
            self._connection.send(self._id, KEYMAP, pack_uints(XKB_V1, len(text)), fds=(descriptor,))
        finally:
            os.close(descriptor)

    def _pack_key(self, code: int, *, down: bool) -> bytes:
        return pack_request(self._id, KEY, pack_uints(_now(), code, down))

    def _pack_modifiers(self, active: int, group: int) -> bytes:
        return pack_request(self._id, SET_MODIFIERS, pack_uints(active, 0, 0, group))


def _now() -> int:
    return int(time.monotonic() * 1000) & 0xFFFFFFFF
