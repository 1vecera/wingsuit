"""Build one real keyboard layout and look up which key types which character, through the system's libxkbcommon."""

import ctypes
import functools
from collections.abc import Iterable
from dataclasses import dataclass

from wingsuit.wire import WaylandError

__all__ = ["EXTRA_SLOTS", "MODIFIERS", "Key", "Keymap"]

MODIFIERS = {
    "ctrl": ("Control_L", 4),
    "control": ("Control_L", 4),
    "shift": ("Shift_L", 1),
    "alt": ("Alt_L", 8),
    "super": ("Super_L", 64),
    "meta": ("Super_L", 64),
    "cmd": ("Super_L", 64),
    "win": ("Super_L", 64),
}
"""Modifier names with their key and their bit in the standard XKB modifier order."""
ALIASES = {
    "enter": "Return",
    "esc": "Escape",
    "del": "Delete",
    "ins": "Insert",
    "pageup": "Page_Up",
    "pagedown": "Page_Down",
    "pgup": "Page_Up",
    "pgdn": "Page_Down",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "backspace": "BackSpace",
    "plus": "plus",
}
CONTROL_CHARACTERS = {"\n": "Return", "\r": "Return", "\t": "Tab"}
PRINTABLE_KEYS = (
    *(f"AE{i:02}" for i in range(1, 13)),
    *(f"AD{i:02}" for i in range(1, 13)),
    *(f"AC{i:02}" for i in range(1, 12)),
    *(f"AB{i:02}" for i in range(1, 11)),
)
"""The keys that type a character on every keyboard, so no app gives their codes another meaning."""
TYPING_CODES = frozenset((*range(2, 14), *range(16, 28), *range(30, 42), *range(43, 54), 57))
"""Evdev codes of those keys and the space bar; text never comes from any other key but Return and Tab."""
LEVELS = 2
EXTRA_SLOTS = len(PRINTABLE_KEYS) * LEVELS
COMMON = "ěščřžýáíéúůďťňóĚŠČŘŽÝÁÍÉÚŮĎŤŇÓäöüßÄÖÜôľĺŕàâèêëîïçñąćęłńśźż„“”‚‘’–—…×÷°€£§©±•→"
"""Characters the US layout lacks and that text often needs, ready in the first keymap."""
XKB_OFFSET = 8
NO_SYMBOL = 0
CASE_INSENSITIVE = 1


@dataclass(frozen=True, kw_only=True)
class Key:
    """A physical key as an evdev code, with the layout group and the modifiers that give the wanted symbol."""

    code: int
    group: int = 0
    modifiers: int = 0


class Keymap:
    """The US layout plus a second group that holds other characters on the same ordinary keys.

    A synthetic keymap with one key per character puts text on codes such as Backspace, which Chromium and GTK act on.
    Here every character sits on a key that types characters anyway, as with a user who switches layouts.
    """

    def __init__(self, extra: Iterable[str] = COMMON) -> None:
        """Compile the layout with up to EXTRA_SLOTS characters of `extra` in the second group."""
        self.extra = list(dict.fromkeys(extra))[:EXTRA_SLOTS]
        library = _load_library()
        context = library.xkb_context_new(0)
        if not context:
            raise WaylandError("libxkbcommon found no keyboard data; install xkeyboard-config")
        keymap = library.xkb_keymap_new_from_string(context, self._write_source().encode(), 1, 0)
        if not keymap:
            library.xkb_context_unref(context)
            raise WaylandError("libxkbcommon could not compile the keyboard layout")
        self.text = _take_string(library, library.xkb_keymap_get_as_string(keymap, 1))
        self._by_symbol: dict[int, Key] = {}
        self._by_character: dict[str, Key] = {}
        symbols = ctypes.POINTER(ctypes.c_uint32)()
        for group in range(2):
            for level in range(LEVELS):
                for code in range(library.xkb_keymap_min_keycode(keymap), library.xkb_keymap_max_keycode(keymap) + 1):
                    if group >= library.xkb_keymap_num_layouts_for_key(keymap, code):
                        continue
                    count = library.xkb_keymap_key_get_syms_by_level(keymap, code, group, level, ctypes.byref(symbols))
                    if count == 1:
                        key = Key(code=code - XKB_OFFSET, group=group, modifiers=level)
                        self._by_symbol.setdefault(symbols[0], key)
                        if key.code in TYPING_CODES:
                            character = chr(library.xkb_keysym_to_utf32(symbols[0]))
                            self._by_character.setdefault(character, key)
        library.xkb_keymap_unref(keymap)
        library.xkb_context_unref(context)

    def find_character(self, character: str) -> Key | None:
        """Return the key that types `character`, or None when this keymap lacks it."""
        if character in CONTROL_CHARACTERS:
            return self.find_name(CONTROL_CHARACTERS[character])
        return self._by_character.get(character) if character != "\0" else None

    def find_name(self, name: str) -> Key | None:
        """Return the key for a name such as `Return`, `pageup`, `F5` or a single character."""
        name = ALIASES.get(name.lower(), name)
        if len(name) == 1:
            return self.find_character(name)
        symbol = _load_library().xkb_keysym_from_name(name.encode(), CASE_INSENSITIVE)
        return self._by_symbol.get(symbol) if symbol != NO_SYMBOL else None

    def _write_source(self) -> str:
        padded = [f"U{ord(character):04X}" for character in self.extra]
        padded += ["NoSymbol"] * (-len(padded) % LEVELS)
        pairs = zip(PRINTABLE_KEYS, zip(*[iter(padded)] * LEVELS, strict=True), strict=False)
        keys = "\n".join(
            f'key <{name}> {{ type[Group2]="TWO_LEVEL", symbols[Group2]=[ {", ".join(pair)} ] }};'
            for name, pair in pairs
        )
        return f"""xkb_keymap {{
            xkb_keycodes {{ include "evdev+aliases(qwerty)" }};
            xkb_types {{ include "complete" }};
            xkb_compat {{ include "complete" }};
            xkb_symbols {{ include "pc+us+inet(evdev)"
            name[Group2]="Other characters";
            {keys} }};
        }};"""


@functools.cache
def _load_library() -> ctypes.CDLL:
    """Open libxkbcommon and declare the few functions used here."""
    try:
        library = ctypes.CDLL("libxkbcommon.so.0")
    except OSError as error:
        raise WaylandError("typing needs libxkbcommon, which every Wayland desktop ships") from error
    pointer, number, unsigned = ctypes.c_void_p, ctypes.c_int, ctypes.c_uint32
    signatures = {
        "xkb_context_new": (pointer, [number]),
        "xkb_context_unref": (None, [pointer]),
        "xkb_keymap_new_from_string": (pointer, [pointer, ctypes.c_char_p, number, number]),
        "xkb_keymap_unref": (None, [pointer]),
        "xkb_keymap_get_as_string": (pointer, [pointer, number]),
        "xkb_keymap_min_keycode": (unsigned, [pointer]),
        "xkb_keymap_max_keycode": (unsigned, [pointer]),
        "xkb_keymap_num_layouts_for_key": (unsigned, [pointer, unsigned]),
        "xkb_keymap_key_get_syms_by_level": (
            number,
            [pointer, unsigned, unsigned, unsigned, ctypes.POINTER(ctypes.POINTER(unsigned))],
        ),
        "xkb_keysym_from_name": (unsigned, [ctypes.c_char_p, number]),
        "xkb_keysym_to_utf32": (unsigned, [unsigned]),
    }
    for name, (result, arguments) in signatures.items():
        function = getattr(library, name)
        function.restype, function.argtypes = result, arguments
    return library


def _take_string(library: ctypes.CDLL, address: int) -> str:
    """Copy a C string that libxkbcommon allocated and free the original."""
    text = ctypes.string_at(address).decode()
    release = ctypes.CDLL(None).free
    release.restype, release.argtypes = None, [ctypes.c_void_p]
    release(address)
    return text
