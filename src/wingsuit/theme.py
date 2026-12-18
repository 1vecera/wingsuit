"""Pick the panel's colours, corners, motion and type: the desktop's Omarchy theme when there is one, else a dark one.

Omarchy keeps its current theme in ~/.local/state/omarchy/current/theme. `colors.toml` holds the palette and
`shell.toml` the shell's surfaces, of which the panel takes the popups', as Mluva's recording overlay does. The
corners follow Hyprland's `decoration:rounding` and the motion its `animations:enabled`, as Omarchy's shell reads
them; the motion also stops when GTK's settings turn animations off, as on a Sway desktop set for reduced motion.
The type is Adwaita Sans, GNOME's version of Inter, bundled unchanged under the SIL Open Font License in `fonts/`.
"""

import json
import os
import re
import socket
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

from PIL import ImageFont

from wingsuit.hyprland import find_socket_directory
from wingsuit.wire import WaylandError

__all__ = ["DARK", "RGB", "SURFACE_ALPHA", "Theme", "load_font", "load_theme", "read_theme"]

RGB = tuple[int, int, int]
SURFACE_ALPHA = 0.82
"""Opacity of the panel's surface, as Mluva's recorder has it."""
FONT = Path(__file__).parent / "fonts" / "AdwaitaSans-Regular.ttf"
OPTICAL_SIZES = (14, 32)
"""The optical sizes the font is drawn for; a size outside them takes the nearest."""
GTK_SETTINGS = (Path("~/.config/gtk-3.0/settings.ini"), Path("~/.config/gtk-4.0/settings.ini"))
THEME_FOLDER = Path("~/.local/state/omarchy/current/theme")
COLOUR = re.compile(r"""^\s*([A-Za-z0-9_-]+)\s*=\s*["']?(#[0-9A-Fa-f]{6})["']?\s*(?:#.*)?$""")
SETTING = re.compile(r"""^\s*([A-Za-z0-9_-]+)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s#]+))\s*(?:#.*)?$""")
OMARCHY_DEFAULTS = {
    "foreground": "#cacccc",
    "background": "#101315",
    "accent": "#cacccc",
    "urgent": "#a55555",
    "warning": "#c4a35a",
    "success": "#8ca589",
}
"""Omarchy's shell falls back to these for keys a theme leaves out; `success` is wingsuit's own."""


@dataclass(frozen=True, kw_only=True)
class Theme:
    """The colours of the panel, as red, green and blue, its corner radius in logical pixels and whether it moves."""

    background: RGB
    text: RGB
    border: RGB
    accent: RGB
    urgent: RGB
    """Recording, stopping and bypass mode."""
    warning: RGB
    """A question that waits."""
    success: RGB
    muted: RGB
    radius: int
    motion: bool = True
    """False when the desktop turned its animations off: nothing fades, the light holds still and words do not settle."""


DARK = Theme(
    background=(26, 27, 38),
    text=(192, 202, 245),
    border=(122, 162, 247),
    accent=(122, 162, 247),
    urgent=(247, 118, 142),
    warning=(224, 175, 104),
    success=(158, 206, 106),
    muted=(86, 95, 137),
    radius=8,
)
"""Tokyo Night, the dark palette Mluva's own checks use, for desktops without an Omarchy theme."""


def load_theme() -> Theme:
    """Read the current Omarchy theme from the user's home and ask Hyprland for its corners and motion.

    Return DARK, with Hyprland's corners and motion when it runs, when there is no Omarchy theme.
    """
    folder = THEME_FOLDER.expanduser()
    radius, motion = _ask_hyprland()
    motion = motion and _gtk_animates(GTK_SETTINGS)
    try:
        colours = (folder / "colors.toml").read_text(encoding="utf-8")
    except OSError:
        return DARK if radius is None else replace(DARK, radius=radius, motion=motion)
    try:
        shell = (folder / "shell.toml").read_text(encoding="utf-8")
    except OSError:
        shell = ""
    return read_theme(colours=colours, shell=shell, radius=0 if radius is None else radius, motion=motion)


def read_theme(*, colours: str, shell: str, radius: int, motion: bool = True) -> Theme:
    """Turn the text of an Omarchy `colors.toml` and `shell.toml` into the panel's theme, as Omarchy's shell does.

    `colours` names the palette; foreground, background and accent fall back to their base16 numbers, red and
    yellow give urgent and warning. The `[popups]` section of `shell` may set the surface, its text and its border.
    """
    named = {match[1]: match[2] for line in colours.splitlines() if (match := COLOUR.match(line))}
    pick = lambda keys, default: _to_rgb(next((named[key] for key in keys if key in named), OMARCHY_DEFAULTS[default]))
    foreground, background = pick(("foreground", "color7"), "foreground"), pick(("background", "color0"), "background")
    accent = pick(("accent", "color4"), "accent")
    popups = _read_section(shell, "popups")
    hex_or = lambda key, fallback: _to_rgb(popups[key]) if popups.get(key, "").startswith("#") else fallback
    return Theme(
        background=hex_or("background", background),
        text=hex_or("text", foreground),
        border=hex_or("border", accent),
        accent=accent,
        urgent=pick(("red", "color1"), "urgent"),
        warning=pick(("yellow", "color3"), "warning"),
        success=pick(("green", "color2"), "success"),
        muted=pick(("muted", "color8", "foreground", "color7"), "foreground"),
        radius=radius,
        motion=motion,
    )


@cache
def load_font(size: int, *, weight: int = 400, scale: int = 1) -> ImageFont.FreeTypeFont:
    """Load the bundled Adwaita Sans at `size` logical pixels drawn at `scale`, in `weight` from 100 to 900.

    The optical size follows the logical size, so that 17 pixels at scale 2 keep the open shapes drawn for 17.
    """
    font = ImageFont.truetype(str(FONT), size * scale)
    font.set_variation_by_axes([min(max(size, OPTICAL_SIZES[0]), OPTICAL_SIZES[1]), weight])
    return font


def _ask_hyprland() -> tuple[int | None, bool]:
    """Return Hyprland's corner rounding, or None without Hyprland, and whether its animations are on."""
    try:
        directory = find_socket_directory()
        rounding = json.loads(_request(directory, "j/getoption decoration:rounding"))
        animations = json.loads(_request(directory, "j/getoption animations:enabled"))
    except (OSError, ValueError, AttributeError, WaylandError):
        return None, True
    return int(rounding.get("int", 0)), bool(animations.get("int", 1))


def _gtk_animates(paths: tuple[Path, ...]) -> bool:
    """Return False when a GTK settings file in `paths` turns animations off, the desktop-wide reduced-motion switch."""
    for path in paths:
        try:
            text = path.expanduser().read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "gtk-enable-animations" and value.strip().lower() in ("0", "false"):
                return False
    return True


def _request(directory: str, text: str) -> str:
    """Send one short request to Hyprland's socket in `directory` and return its answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.settimeout(1)
        connection.connect(os.path.join(directory, ".socket.sock"))
        connection.sendall(text.encode())
        return b"".join(iter(lambda: connection.recv(4096), b"")).decode(errors="replace")


def _read_section(text: str, name: str) -> dict[str, str]:
    """Return the plain settings of one `[name]` section of a TOML text."""
    found, inside = {}, False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("["):
            inside = stripped.split("]")[0] == f"[{name}"
        elif inside and (match := SETTING.match(line)):
            found[match[1]] = match[2] or match[3] or match[4] or ""
    return found


def _to_rgb(value: str) -> RGB:
    return int(value[1:3], 16), int(value[3:5], 16), int(value[5:7], 16)
