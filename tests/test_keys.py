"""The planner never presses a shortcut that belongs to the desktop, unless the task asks for what it does."""

import pytest

from wingsuit.keys import leaves, refusal


@pytest.mark.parametrize(
    "combination",
    ["super+shift+b", "super+3", "super+Tab", "SUPER+f", "meta+Return", "alt+Tab", "alt+shift+Tab", "ctrl+alt+Left", "ctrl+alt+2"],
)
def test_a_shortcut_of_the_desktop_leaves_the_window(combination):
    assert leaves(combination, "make the flower bigger")


@pytest.mark.parametrize(
    "combination", ["ctrl+l", "ctrl+shift+v", "alt+Left", "alt+f", "Return", "Escape", "shift+Tab", "ctrl+Tab", "F11", "ctrl+alt+t"]
)
def test_the_keys_of_the_application_stay(combination):
    assert leaves(combination, "make the flower bigger") == ""


def test_a_workspace_is_switched_only_when_the_task_names_one():
    assert leaves("super+2", "go to workspace 2 and open a terminal") == ""
    assert leaves("super+2", "draw a house")
    assert leaves("super+shift+b", "go to workspace 2"), "a launcher is not a switch of workspace"


def test_full_screen_is_pressed_when_the_task_asks_for_it():
    assert leaves("super+f", "Uh, g- make Impress full screen.") == ""
    assert leaves("super+f", "draw a house")
    assert leaves("super+w", "make Impress full screen"), "closing a window is not full screen"


def test_alt_tab_is_pressed_when_the_task_is_to_switch_windows():
    assert leaves("alt+Tab", "switch to the other window") == ""
    assert leaves("alt+Tab", "paste it into Impress")


def test_the_refusal_names_the_combination_and_what_to_do_instead():
    note = refusal("ctrl+a super+shift+b", "Find a photograph of a lighthouse")
    assert note.startswith("super+shift+b is a desktop shortcut") and "say in done" in note
    assert refusal("ctrl+a ctrl+c", "copy it") == ""
