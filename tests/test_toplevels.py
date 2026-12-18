"""The focused window comes from the compositor's list of windows, as each `done` event completes a change."""

import struct

from wingsuit.toplevels import MANAGER, Toplevels, describe
from wingsuit.wire import pack_string, pack_uints

MAXIMIZED, ACTIVATED = 0, 2


class FakeConnection:
    """Offer the manager and record the handlers and requests that the toplevel list sets up."""

    def __init__(self, offered: bool = True) -> None:
        self.offered, self.handlers, self.sent, self.manager = offered, {}, [], None

    def version(self, interface: str) -> int:
        return 3 if self.offered and interface == MANAGER else 0

    def bind(self, interface: str, version: int, *, handler) -> int:
        self.manager = handler
        return 50

    def adopt(self, object_id: int, handler) -> None:
        if handler:
            self.handlers[object_id] = handler
        else:
            self.handlers.pop(object_id, None)

    def send(self, target: int, opcode: int, payload: bytes = b"") -> None:
        self.sent.append((target, opcode))

    def announce(self, handle: int, *, title: str, app_id: str, states: tuple[int, ...]) -> None:
        """Send what the compositor sends for a new window: its id, then its title, app id and state, then done."""
        self.manager(0, pack_uints(handle))
        self.change(handle, title=title, app_id=app_id, states=states)

    def change(self, handle: int, *, title: str | None = None, app_id: str | None = None, states=None) -> None:
        handler = self.handlers[handle]
        if title is not None:
            handler(0, pack_string(title))
        if app_id is not None:
            handler(1, pack_string(app_id))
        if states is not None:
            handler(4, struct.pack("<I", 4 * len(states)) + pack_uints(*states))
        handler(5, b"")


def test_the_activated_window_is_the_focused_one():
    connection = FakeConnection()
    toplevels = Toplevels(connection)
    connection.announce(
        0xFF000000, title="Untitled 1 - LibreOffice Writer", app_id="libreoffice-writer", states=(ACTIVATED,)
    )
    connection.announce(0xFF000001, title="RailGo", app_id="chromium", states=(MAXIMIZED,))
    assert toplevels.focused() == ("Untitled 1 - LibreOffice Writer", "libreoffice-writer")
    connection.change(0xFF000001, states=(MAXIMIZED, ACTIVATED))
    connection.change(0xFF000000, states=())
    assert toplevels.focused() == ("RailGo", "chromium")


def test_a_new_title_counts_only_once_the_change_is_done():
    connection = FakeConnection()
    toplevels = Toplevels(connection)
    connection.announce(
        0xFF000000, title="Untitled 1 - LibreOffice Writer", app_id="libreoffice-writer", states=(ACTIVATED,)
    )
    connection.handlers[0xFF000000](0, pack_string("annual-meeting.odt - LibreOffice Writer"))
    assert toplevels.focused()[0] == "Untitled 1 - LibreOffice Writer"
    connection.handlers[0xFF000000](5, b"")
    assert toplevels.focused()[0] == "annual-meeting.odt - LibreOffice Writer"


def test_a_closed_window_is_forgotten_and_released():
    connection = FakeConnection()
    toplevels = Toplevels(connection)
    connection.announce(0xFF000000, title="Save As", app_id="libreoffice-writer", states=(ACTIVATED,))
    connection.handlers[0xFF000000](6, b"")
    assert toplevels.focused() is None
    assert connection.sent == [(0xFF000000, 7)] and 0xFF000000 not in connection.handlers


def test_a_desktop_without_the_list_knows_no_window():
    assert Toplevels(FakeConnection(offered=False)).focused() is None


def test_the_window_is_named_with_its_app_unless_the_title_already_says_it():
    assert describe(("annual-meeting.odt - LibreOffice Writer", "libreoffice-writer")) == (
        "Window in focus: “annual-meeting.odt - LibreOffice Writer” (libreoffice-writer)"
    )
    assert describe(("Obsidian - Notes", "obsidian")) == "Window in focus: “Obsidian - Notes”"
    assert describe(("", "chromium")) == "Window in focus: a window without a title (chromium)"
    assert describe(None) == ""
