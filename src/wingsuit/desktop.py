"""Do the actions that need no picture of the screen: start programs, focus windows, open addresses and files, scroll,
press keys and run a program's own commands.

Programs start through Hyprland as children of the compositor, as a key binding would start them, with the command
of their desktop entry. Files open in the user's default program for their kind, and so do web addresses unless the
user chose a browser command, such as one profile of a browser, which then opens every one. Scrolling and typing go
through the engine's virtual pointer and keyboard.
"""

import mimetypes
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from wingsuit.catalogue import App, Apps
from wingsuit.hyprland import AppWindow, Hyprland, Place
from wingsuit.steps import parse

__all__ = ["Desktop", "HyprDesktop"]

RUN_TIMEOUT = 5.0
"""Seconds a program's own command may take before it counts as failed; they answer in milliseconds."""


class Hands(Protocol):
    """What scrolling and typing need from the engine."""

    @property
    def size(self) -> tuple[int, int]: ...

    def frame(self) -> object: ...
    def flow(self, step: object, seen: object, cancel: object = None) -> object: ...


class Desktop(Protocol):
    """The direct route to the desktop that the live conductor drives."""

    def windows(self) -> list[AppWindow]: ...
    def on_screen(self, windows: list[AppWindow]) -> list[AppWindow]: ...
    def place(self) -> Place: ...
    def under_pointer(self, windows: list[AppWindow]) -> AppWindow | None: ...
    def workspace(self) -> int: ...
    def launch(self, app_id: str) -> None: ...
    def open(self, target: str) -> None: ...
    def web_app(self) -> App | None: ...
    def focus(self, address: str) -> None: ...
    def close(self, address: str) -> None: ...
    def show_workspace(self, number: int) -> None: ...
    def scroll(self, direction: str, amount: int) -> None: ...
    def type(self, text: str) -> None: ...
    def key(self, combination: str) -> None: ...
    def run(self, command: str) -> None: ...


class HyprDesktop:
    """The direct route on Hyprland, with the engine for scrolling and typing."""

    def __init__(
        self, hyprland: Hyprland, *, apps: Apps, hands: Hands, browser: Sequence[str] = (), output: str | None = None
    ) -> None:
        """Use the engine `hands`; `browser`, when given, is the command that opens each web address.

        `output` names the screen the work is on, such as `DP-1`; without it the screen with the focus is meant.
        """
        self._hyprland, self._apps, self._hands, self._browser = hyprland, apps, hands, tuple(browser)
        self._output = output

    def windows(self) -> list[AppWindow]:
        """Return the open windows, the focused one first."""
        return self._hyprland.windows()

    def on_screen(self, windows: list[AppWindow]) -> list[AppWindow]:
        """Return those of `windows` that are on the workspace the working screen shows now.

        The others are on another workspace, or on another screen, and what he does here never touches them.
        """
        shown = self._hyprland.shown_workspace(self._output)
        return [window for window in windows if window.workspace == shown]

    def place(self) -> Place:
        """Return what the working screen shows and which window has the focus, for noticing a jump."""
        return self._hyprland.place(self._output)

    def workspace(self) -> int:
        """Return the number of the workspace on the screen."""
        return self._hyprland.shown_workspace(self._output)

    def launch(self, app_id: str) -> None:
        """Start the program of desktop entry `app_id`."""
        self._hyprland.run(self._apps.all[app_id].command)

    def open(self, target: str) -> None:
        """Open an address or a file in the default program for it, or else through xdg-open.

        A web address goes to the browser command, with the address after it, when there is one. When the program
        already has a window, which then gets the new tab or document, that window gets the focus.
        """
        if self._browser and _is_web_address(target):
            app, command = self.web_app(), f"{shlex.join(self._browser)} {shlex.quote(target)}"
        else:
            if "://" in target:
                kind = "x-scheme-handler/" + target.split("://", 1)[0]
            elif Path(target).is_dir():
                kind = "inode/directory"
            else:
                kind = mimetypes.guess_type(target)[0] or "application/octet-stream"
            app = self._apps.default(kind)
            command = app.command_for(target) if app and app.opens else f"xdg-open {shlex.quote(target)}"
        self._hyprland.run(command)
        showing = [window for window in self.windows() if app and self._apps.of_window(window) is app]
        if showing and showing[0].focus_order != 0:
            self._hyprland.focus(showing[0].address)

    def web_app(self) -> App | None:
        """Return the program that opens web addresses: the browser command's, else the default for https."""
        if self._browser:
            return self._apps.of_command(self._browser)
        return self._apps.default("x-scheme-handler/https")

    def focus(self, address: str) -> None:
        """Give the window at `address` the focus."""
        self._hyprland.focus(address)

    def close(self, address: str) -> None:
        """Ask the window at `address` to close."""
        self._hyprland.close(address)

    def show_workspace(self, number: int) -> None:
        """Switch to workspace `number`."""
        self._hyprland.show_workspace(number)

    def scroll(self, direction: str, amount: int) -> None:
        """Scroll the focused window: where the pointer is when it is over that window, else in its middle.

        `top` and `bottom` press Home and End instead.
        """
        if direction in ("top", "bottom"):
            self._hands.flow(parse(f"key {'Home' if direction == 'top' else 'End'}"), self._hands.frame())
            return
        x, y = self._find_scroll_point()
        self._hands.flow(parse(f"scroll {x} {y} {direction} {amount}"), self._hands.frame())

    def type(self, text: str) -> None:
        """Type `text` into the focused window, without pressing Return."""
        self._hands.flow(parse("type " + text.replace("\\", "\\\\").replace("\n", " ")), self._hands.frame())

    def key(self, combination: str) -> None:
        """Press `combination`, such as `ctrl+m` or `ctrl+shift+Page_Down`, in the window with the keyboard focus."""
        self._hands.flow(parse(f"key {combination}"), self._hands.frame())

    def run(self, command: str) -> None:
        """Run the shell-quoted `command` to its end, as a program's own command line does what a key might; raise when it fails.

        Its output is not shown: the program answers `{ "error": ... }` and a failing exit, and that line is the message.
        """
        words = shlex.split(command)
        done = subprocess.run(words, capture_output=True, text=True, timeout=RUN_TIMEOUT, check=False)
        if done.returncode:
            said = " ".join((done.stdout + done.stderr).split())[:200]
            raise RuntimeError(f"{words[0]} failed ({done.returncode}): {said}" if said else f"{words[0]} failed ({done.returncode})")

    def under_pointer(self, windows: list[AppWindow]) -> AppWindow | None:
        """Return the first of `windows`, in the order given, that the mouse pointer is over.

        Windows and the pointer are compared in the layout's own pixels, not the picture's: a screen to the left of
        the first has negative ones, and its picture's pixel 317 is a different place from the layout's.
        """
        x, y = self._hyprland.cursor()
        return next(
            (w for w in windows if w.at[0] <= x < w.at[0] + w.size[0] and w.at[1] <= y < w.at[1] + w.size[1]), None
        )

    def pointer(self) -> tuple[int, int] | None:
        """Return where the mouse pointer rests, in the picture's pixels, or None when it is off this screen."""
        (left, top), (wide, tall) = self._monitor()
        x, y = self._hyprland.cursor()
        if not (left <= x < left + wide and top <= y < top + tall):
            return None
        width, height = self._hands.size
        return round((x - left) * width / wide), round((y - top) * height / tall)

    def _monitor(self) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return the working screen's corner and size; with no `output` named, the focused monitor's."""
        return self._hyprland.monitor(self._output) if self._output else self._hyprland.monitor()

    def _find_scroll_point(self) -> tuple[int, int]:
        """Return the point to scroll at in the engine's pixels, which are logical ones in the picture's size."""
        (left, top), (wide, tall) = self._monitor()
        active = self._hyprland.active()
        x, y = self._hyprland.cursor()
        if active and not (active.at[0] <= x < active.at[0] + active.size[0] and active.at[1] <= y < active.at[1] + active.size[1]):
            x, y = active.at[0] + active.size[0] // 2, active.at[1] + active.size[1] // 2
        width, height = self._hands.size
        across, down = round((x - left) * width / wide), round((y - top) * height / tall)
        return min(width - 1, max(0, across)), min(height - 1, max(0, down))


def _is_web_address(target: str) -> bool:
    """Say whether `target` is an http or https address, which a browser opens."""
    return target.lower().startswith(("http://", "https://"))
