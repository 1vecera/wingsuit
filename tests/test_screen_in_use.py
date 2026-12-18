"""What the live session says about the pointer, the windows and the workspace is about the screen it works on."""

import json
import threading
from types import SimpleNamespace

from wingsuit.desktop import HyprDesktop
from wingsuit.hyprland import AppWindow, Hyprland

MONITORS = [
    {"name": "eDP-1", "x": 2560, "y": 0, "width": 3840, "height": 2400, "scale": 2.0, "focused": True, "activeWorkspace": {"id": 4}},
    {"name": "DP-1", "x": 0, "y": 0, "width": 2560, "height": 1440, "scale": 1.0, "focused": False, "activeWorkspace": {"id": 1}},
]


def window(address: str, workspace: int, order: int) -> AppWindow:
    return AppWindow(address=address, app="x", title="", pid=1, workspace=workspace, focus_order=order, at=(0, 0), size=(800, 600))


def hyprland(windows=()) -> Hyprland:
    """A Hyprland that answers from fixed lists, with the laptop screen focused and the work on DP-1."""
    found = Hyprland.__new__(Hyprland)
    found._windows, found._lock = sorted(windows, key=lambda w: w.focus_order), threading.Lock()
    found.request = lambda text: json.dumps(MONITORS) if text == "j/monitors" else json.dumps({"x": 700, "y": 500})
    return found


def test_a_named_monitor_is_measured_in_logical_pixels_and_the_focused_one_is_the_default():
    found = hyprland()
    assert found.monitor("DP-1") == ((0, 0), (2560, 1440))
    assert found.monitor() == ((2560, 0), (1920, 1200)), "the laptop screen has the focus"
    assert found.monitor("HDMI-9") == found.monitor(), "a name nobody has is the focused monitor"


def test_the_place_is_what_the_working_screen_shows_and_the_window_in_focus():
    found = hyprland([window("0xa", 4, 0), window("0xb", 1, 1)])
    place = found.place("DP-1")
    assert (place.workspace, place.focused, place.focused_workspace) == (1, "0xa", 4)
    assert found.place().workspace == 4, "without a name, the screen with the focus"


def test_the_pointer_is_read_against_the_working_screen_not_the_one_that_has_the_focus():
    """With the focus on the laptop and the work on DP-1, the pointer at 700 500 is on DP-1, in the picture's pixels."""
    hands = SimpleNamespace(size=(2560, 1440))
    assert HyprDesktop(hyprland(), apps=None, hands=hands, output="DP-1").pointer() == (700, 500)
    assert HyprDesktop(hyprland(), apps=None, hands=hands).pointer() is None, "off the focused laptop screen"


def test_only_the_windows_of_the_workspace_the_working_screen_shows_are_on_it():
    windows = [window("0xa", 1, 1), window("0xb", 4, 0), window("0xc", 2, 2)]
    desktop = HyprDesktop(hyprland(windows), apps=None, hands=None, output="DP-1")
    assert [w.address for w in desktop.on_screen(desktop.windows())] == ["0xa"]
    assert desktop.workspace() == 1 and desktop.place().focused == "0xb"


def test_the_window_under_the_pointer_is_found_in_the_layouts_pixels_for_a_screen_left_of_the_first():
    """DP-1 lies at x = -2560. The picture's pixel 317 of it is the layout's -2243; a laptop window at 0 is not there."""
    laptop = AppWindow(address="0xt", app="mail", title="Inbox", pid=1, workspace=4, focus_order=1, at=(0, 0), size=(1920, 1200))
    impress = AppWindow(address="0xi", app="soffice", title="Untitled 2", pid=1, workspace=1, focus_order=0, at=(-2560, 0), size=(2560, 1440))
    found = hyprland([impress, laptop])
    monitors = [{**MONITORS[1], "x": -2560, "focused": True}, {**MONITORS[0], "x": 0, "focused": False}]
    found.request = lambda text: json.dumps(monitors if text == "j/monitors" else {"x": -2243, "y": 653})
    desktop = HyprDesktop(found, apps=None, hands=SimpleNamespace(size=(2560, 1440)), output="DP-1")
    assert desktop.pointer() == (317, 653)
    assert desktop.under_pointer(desktop.windows()) is impress
    assert desktop.under_pointer([laptop]) is None
