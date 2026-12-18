"""Which screen the work and the panel are on: the one named, else the one with the focus, with its place and scale."""

import json
import struct

import pytest

from wingsuit import hyprland
from wingsuit.hyprland import pick_screen
from wingsuit.outputs import Output
from wingsuit.wire import WaylandError, pack_string


class FakeConnection:
    """A compositor with the screens `layout` lists as (name, x, y, width, height, scale); roundtrips deliver their events."""

    def __init__(self, layout, *, names=True):
        self.layout, self.names = layout, names
        self.globals = [("wl_output", 10 + index, 4) for index in range(len(layout))] + [("zxdg_output_manager_v1", 30, 2)]
        self._handlers: dict[int, object] = {}
        self._next = 100

    def version(self, interface):
        return max((offered for name, _, offered in self.globals if name == interface), default=0)

    def bind(self, interface, version, *, index=0, handler=None):
        self._next += 1
        if interface == "wl_output":
            self._handlers[self._next] = (index, handler)
        return self._next

    def create(self, parent, opcode, after=b"", *, handler=None, **keywords):
        self._next += 1
        output = struct.unpack("<I", after)[0]
        self._handlers[self._next] = (self._handlers[output][0], handler)
        return self._next

    def roundtrip(self, timeout=5.0):
        for index, handler in list(self._handlers.values()):
            if handler is None:
                continue
            name, x, y, width, height, scale = self.layout[index]
            if handler.__name__ == "_handle_output":
                handler(0, struct.pack("<ii", x, y) + b"\0" * 8)
                handler(1, struct.pack("<Iii", 1, width * scale, height * scale) + b"\0" * 4)
                handler(3, struct.pack("<i", scale))
                if self.names:
                    handler(4, pack_string(name))
            else:
                handler(0, struct.pack("<ii", x, y))
                handler(1, struct.pack("<ii", width, height))
                if self.names:
                    handler(3, pack_string(name))


LAYOUT = [("eDP-1", 0, 0, 1920, 1200, 2), ("DP-1", -2560, 0, 2560, 1440, 1)]


def chosen(name):
    connection = FakeConnection(LAYOUT)
    output = Output.choose(connection, name)
    connection.roundtrip()
    return output


def test_the_screen_named_is_the_one_chosen_with_its_place_size_and_scale_whatever_the_order():
    dell = chosen("DP-1")
    assert (dell.name, dell.position, dell.logical_size, dell.scale) == ("DP-1", (-2560, 0), (2560, 1440), 1)
    laptop = chosen("eDP-1")
    assert (laptop.name, laptop.position, laptop.logical_size, laptop.scale) == ("eDP-1", (0, 0), (1920, 1200), 2)
    assert laptop.describe() == "eDP-1, 1920x1200 at scale 2"


def test_without_a_name_the_first_screen_is_used_and_one_that_does_not_exist_is_told_with_those_that_do():
    connection = FakeConnection(LAYOUT)
    first = Output.choose(connection, None)
    connection.roundtrip()
    assert first.name == "eDP-1"
    with pytest.raises(WaylandError, match="no screen is called HDMI-1; there are eDP-1, DP-1"):
        Output.choose(FakeConnection(LAYOUT), "HDMI-1")


def test_a_compositor_without_names_still_gives_the_first_screen_and_says_so():
    for wanted in (None, "DP-1"):
        connection = FakeConnection(LAYOUT, names=False)
        output = Output.choose(connection, wanted)
        connection.roundtrip()
        assert output.name == "" and output.describe().startswith("the first screen, 1920x1200")


def monitors(focused):
    return json.dumps([{"name": name, "focused": name == focused} for name, *_ in LAYOUT])


def test_the_focused_monitor_is_found_by_its_name_and_none_is_found_where_hyprland_is_not(monkeypatch):
    monkeypatch.undo()
    monkeypatch.setattr(hyprland, "find_socket_directory", lambda display=None: "/run/hypr/x")
    monkeypatch.setattr(hyprland, "_ask", lambda directory, text: monitors("DP-1"))
    assert hyprland.focused_monitor(None) == "DP-1"

    def nobody(display=None):
        raise WaylandError("not Hyprland")

    monkeypatch.setattr(hyprland, "find_socket_directory", nobody)
    assert hyprland.focused_monitor(None) is None


def test_the_screen_is_the_one_named_else_the_one_with_the_focus_else_the_first(monkeypatch):
    monkeypatch.setattr(hyprland, "focused_monitor", lambda display=None: "DP-1")
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    assert pick_screen("eDP-1", None) == ("eDP-1", "chosen with --output")
    assert pick_screen(None, None) == ("DP-1", "the one with the focus")
    assert pick_screen(None, "wayland-1")[0] == "DP-1"
    assert pick_screen(None, "agentdesk") == (None, "the first"), "another desktop's screens are not this one's"
    monkeypatch.setattr(hyprland, "focused_monitor", lambda display=None: None)
    assert pick_screen(None, None) == (None, "the first")
