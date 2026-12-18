"""Know which window has the keyboard focus, with its title and app, from the compositor's list of windows.

The list comes from wlr-foreign-toplevel-management, which Hyprland, Sway and other wlroots desktops offer. A title
often says what a picture cannot, such as the name a document was just saved under.
"""

import struct
import threading
from dataclasses import dataclass, field

from wingsuit.wire import Connection, read_string

__all__ = ["MANAGER", "Toplevels", "describe"]

MANAGER = "zwlr_foreign_toplevel_manager_v1"
NEW_TOPLEVEL, TITLE, APP_ID, STATE, DONE, CLOSED = 0, 0, 1, 4, 5, 6
"""The manager's event that announces a window, then the window's own events used here."""
DESTROY = 7
"""The window's request that releases it once the compositor said it closed."""
ACTIVATED = 2
"""The value in a window's state array that marks the window with the keyboard focus."""


@dataclass
class _Toplevel:
    """One window as last completed by a `done` event, and the changes announced since."""

    title: str = ""
    app_id: str = ""
    active: bool = False
    pending: dict[str, str | bool] = field(default_factory=dict)


class Toplevels:
    """Follow the desktop's windows on the connection's reader thread; `focused` reads them from any thread."""

    def __init__(self, connection: Connection) -> None:
        """Ask the compositor for its windows; a desktop without the protocol leaves the list empty."""
        self._connection = connection
        self._windows: dict[int, _Toplevel] = {}
        self._lock = threading.Lock()
        if connection.version(MANAGER):
            connection.bind(MANAGER, 3, handler=self._handle_manager)

    def focused(self) -> tuple[str, str] | None:
        """Return the title and app id of the window with the keyboard focus, or None when none has it."""
        with self._lock:
            active = [window for window in self._windows.values() if window.active]
            return (active[-1].title, active[-1].app_id) if active else None

    def _handle_manager(self, opcode: int, body: bytes) -> None:
        if opcode == NEW_TOPLEVEL:
            (handle,) = struct.unpack_from("<I", body)
            with self._lock:
                self._windows[handle] = _Toplevel()
            self._connection.adopt(handle, lambda opcode, body: self._handle_toplevel(handle, opcode, body))

    def _handle_toplevel(self, handle: int, opcode: int, body: bytes) -> None:
        with self._lock:
            window = self._windows.get(handle)
            if window is None:
                return
            if opcode == TITLE:
                window.pending["title"] = read_string(body, 0)[0]
            elif opcode == APP_ID:
                window.pending["app_id"] = read_string(body, 0)[0]
            elif opcode == STATE:
                (length,) = struct.unpack_from("<I", body)
                states = struct.unpack_from(f"<{length // 4}I", body, 4)
                window.pending["active"] = ACTIVATED in states
            elif opcode == DONE:
                for name, value in window.pending.items():
                    setattr(window, name, value)
                window.pending.clear()
            elif opcode == CLOSED:
                del self._windows[handle]
        if opcode == CLOSED:
            self._connection.adopt(handle, None)
            self._connection.send(handle, DESTROY)


def describe(focused: tuple[str, str] | None) -> str:
    """Name the focused window in one line for the planner, or return an empty string when none is known."""
    if focused is None:
        return ""
    title, app_id = focused
    named = f"“{title}”" if title else "a window without a title"
    return f"Window in focus: {named}" + (f" ({app_id})" if app_id and app_id.lower() not in title.lower() else "")
