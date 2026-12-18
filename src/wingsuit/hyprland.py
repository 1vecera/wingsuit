"""Talk to Hyprland over its own sockets: open programs, focus windows and keep a live list of the windows.

Every request opens the control socket, writes one line and reads the answer, which takes well under a millisecond,
against several milliseconds for starting `hyprctl`. A reader thread follows the event socket, so that the list of
windows is current when a request needs it, without asking first.
"""

import contextlib
import json
import os
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from wingsuit.wire import WaylandError, find_display

__all__ = ["AppWindow", "Hyprland", "Place", "find_socket_directory", "focused_monitor", "pick_screen"]

LUA_REFUSAL = ("lua", "expected near", "attempt to call")
"""Parts of the answer of a Hyprland whose `dispatch` takes Lua when it was given the classic form, and the reverse."""
READ_LIMIT = 4_000_000


@dataclass(frozen=True, kw_only=True)
class AppWindow:
    """One toplevel window as Hyprland reports it; `at` and `size` are in the layout's logical pixels."""

    address: str
    app: str
    """The window's class, which is mostly the program's name or its desktop entry's id."""
    title: str
    pid: int
    workspace: int
    focus_order: int
    """0 for the focused window, 1 for the one focused before, and so on."""
    at: tuple[int, int]
    size: tuple[int, int]


@dataclass(frozen=True, kw_only=True)
class Place:
    """Where he is working: what the working screen shows and which window has the focus."""

    workspace: int
    """The number of the workspace shown on the working screen."""
    focused: str = ""
    """The address of the window in focus, or '' when none has the focus."""
    focused_workspace: int = 0
    """The workspace that window is on."""


NOT_HYPRLAND = (
    "wingsuit live needs Hyprland, and this desktop is not a Hyprland session; "
    'on Sway and other wlroots desktops, wingsuit "task" still works'
)


def find_socket_directory(signature: str | None = None, runtime: str | None = None, display: str | None = None) -> str:
    """Return the directory of the Hyprland instance `signature`, or else the one this session runs in.

    A terminal multiplexer may drop HYPRLAND_INSTANCE_SIGNATURE, so without it the instance is the one whose lock
    file names the Wayland socket `display`, by default WAYLAND_DISPLAY. Raise WaylandError when there is none.
    """
    runtime = runtime or os.environ.get("XDG_RUNTIME_DIR", "")
    signature = signature or os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    if signature:
        return os.path.join(runtime, "hypr", signature)
    if not display:
        with contextlib.suppress(WaylandError):
            display = find_display()
    for lock in sorted(Path(runtime, "hypr").glob("*/hyprland.lock")):
        with contextlib.suppress(OSError):
            if display and display in lock.read_text().split():
                return str(lock.parent)
    raise WaylandError(NOT_HYPRLAND)


def focused_monitor(display: str | None = None) -> str | None:
    """Return the name of the monitor that has the focus now, such as `DP-1`, on the Hyprland that `display` belongs to.

    Return None when there is no Hyprland to ask, as on Sway, or it names no focused monitor.
    """
    try:
        monitors = json.loads(_ask(find_socket_directory(display=display), "j/monitors"))
    except (WaylandError, OSError, ValueError):
        return None
    return next((monitor["name"] for monitor in monitors if monitor.get("focused")), None)


def pick_screen(chosen: str | None, display: str | None) -> tuple[str | None, str]:
    """Return the screen to work on and why: the one `--output` named, else the monitor with the focus now, else None.

    None means the compositor's first output, which is all there is to go by on Sway, or for another desktop than
    this session's, whose monitors are not the ones Hyprland here has the focus on.
    """
    if chosen:
        return chosen, "chosen with --output"
    if display not in (None, os.environ.get("WAYLAND_DISPLAY")):
        return None, "the first"
    focused = focused_monitor(display)
    return focused, "the one with the focus" if focused else "the first"


def _ask(directory: str, text: str) -> str:
    """Send one request to the Hyprland instance in `directory` and return its whole answer."""
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as connection:
        connection.connect(os.path.join(directory, ".socket.sock"))
        connection.sendall(text.encode())
        pieces, size = [], 0
        while piece := connection.recv(65536):
            pieces.append(piece)
            size += len(piece)
            if size > READ_LIMIT:
                break
    return b"".join(pieces).decode(errors="replace")


class Hyprland:
    """One Hyprland instance: requests, the window list and a callback for each event."""

    def __init__(self, directory: str | None = None, *, on_event: Callable[[str, str], None] | None = None) -> None:
        """Connect to the instance in `directory`, or else to this session's, and start following its events.

        `on_event` gets each event's name and data on the reader thread, after the window list has taken it in.
        """
        self._directory = directory or find_socket_directory()
        self._on_event = on_event or (lambda name, data: None)
        self._lua: bool | None = None
        self._lock = threading.Lock()
        self._windows: list[AppWindow] = []
        self.changed_at = time.monotonic()
        """When the window list last changed."""
        self._refresh()
        self._events = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._events.connect(os.path.join(self._directory, ".socket2.sock"))
        self._closing = False
        threading.Thread(target=self._follow_events, name="hyprland-events", daemon=True).start()

    def request(self, text: str) -> str:
        """Send one request, such as `j/clients`, and return Hyprland's whole answer."""
        return _ask(self._directory, text)

    def windows(self) -> list[AppWindow]:
        """Return the windows, the focused one first and then in the order they last had the focus."""
        with self._lock:
            return list(self._windows)

    def active(self) -> AppWindow | None:
        """Return the focused window, or None when no window has the focus."""
        found = self.windows()
        return found[0] if found and found[0].focus_order == 0 else None

    def cursor(self) -> tuple[int, int]:
        """Return the pointer's position in the layout's logical pixels."""
        position = json.loads(self.request("j/cursorpos"))
        return position["x"], position["y"]

    def monitor(self, name: str | None = None) -> tuple[tuple[int, int], tuple[int, int]]:
        """Return the top left corner and the size, in logical pixels, of the monitor `name`, or else of the focused one.

        A `name` that no monitor has gives the focused monitor too.
        """
        chosen = self._monitor(name)
        size = (round(chosen["width"] / chosen["scale"]), round(chosen["height"] / chosen["scale"]))
        return (chosen["x"], chosen["y"]), size

    def place(self, name: str | None = None) -> Place:
        """Return what the monitor `name`, or else the focused one, shows, and the window in focus."""
        shown = self._monitor(name)["activeWorkspace"]["id"]
        window = self.active()
        return Place(
            workspace=shown,
            focused=window.address if window else "",
            focused_workspace=window.workspace if window else 0,
        )

    def shown_workspace(self, name: str | None = None) -> int:
        """Return the number of the workspace that the monitor `name`, or else the focused one, shows."""
        return self._monitor(name)["activeWorkspace"]["id"]

    def _monitor(self, name: str | None) -> dict:
        monitors = json.loads(self.request("j/monitors"))
        named = next((monitor for monitor in monitors if name and monitor["name"] == name), None)
        return named or next((monitor for monitor in monitors if monitor["focused"]), monitors[0])

    def run(self, command: str) -> None:
        """Start `command` through a shell as a child of Hyprland, as a key binding would."""
        quoted = json.dumps(command)
        self._dispatch(lua=f"hl.dsp.exec_cmd({quoted})", classic=f"exec {command}")

    def focus(self, address: str) -> None:
        """Give the focus to the window at `address`, switching to its workspace."""
        self._dispatch(
            lua=f'hl.dsp.focus({{ window = "address:{address}" }})', classic=f"focuswindow address:{address}"
        )

    def close(self, address: str) -> None:
        """Ask the window at `address` to close, as its close button would."""
        self._dispatch(
            lua=f'hl.dsp.window.close({{ window = "address:{address}" }})', classic=f"closewindow address:{address}"
        )

    def show_workspace(self, number: int) -> None:
        """Switch to workspace `number`."""
        self._dispatch(lua=f'hl.dsp.focus({{ workspace = "{number}" }})', classic=f"workspace {number}")

    def close_connection(self) -> None:
        """Stop following events."""
        self._closing = True
        try:
            self._events.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        self._events.close()

    def _dispatch(self, *, lua: str, classic: str) -> None:
        """Send a dispatch in the form this Hyprland takes, finding that form with the first dispatch.

        Raise WaylandError when Hyprland refuses both forms.
        """
        forms = [lua, classic] if self._lua is not False else [classic, lua]
        answer = ""
        for form in forms:
            answer = self.request(f"dispatch {form}").strip()
            if answer == "ok":
                self._lua = form == lua
                return
            if not any(part in answer.lower() for part in LUA_REFUSAL) and "invalid dispatcher" not in answer.lower():
                break
        raise WaylandError(f"Hyprland refused `{forms[0]}`: {answer[:200]}")

    def _refresh(self) -> None:
        clients = json.loads(self.request("j/clients"))
        windows = [
            AppWindow(
                address=client["address"],
                app=client["class"] or client["initialClass"],
                title=client["title"],
                pid=client["pid"],
                workspace=client["workspace"]["id"],
                focus_order=client["focusHistoryID"],
                at=tuple(client["at"]),
                size=tuple(client["size"]),
            )
            for client in clients
            if client["mapped"] and client["address"] != "0x0"
        ]
        windows.sort(key=lambda window: window.focus_order if window.focus_order >= 0 else 1 << 30)
        with self._lock:
            self._windows = windows
            self.changed_at = time.monotonic()

    def _follow_events(self) -> None:
        """Read events until the connection closes, refreshing the window list on those that change it."""
        pending = b""
        try:
            while not self._closing and (piece := self._events.recv(65536)):
                pending += piece
                *lines, pending = pending.split(b"\n")
                refresh = False
                for line in lines:
                    name, _, data = line.decode(errors="replace").partition(">>")
                    refresh |= name in ("openwindow", "closewindow", "activewindowv2", "windowtitlev2", "movewindowv2")
                if refresh:
                    self._refresh()
                for line in lines:
                    name, _, data = line.decode(errors="replace").partition(">>")
                    self._on_event(name, data)
        except OSError:
            return
