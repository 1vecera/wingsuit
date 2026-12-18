"""The work stays on the workspace and the window it began on: a jump during a step is put back, his own move is not."""

from types import SimpleNamespace

from wingsuit.anchor import Anchor
from wingsuit.controls import Hands
from wingsuit.engine import Result
from wingsuit.hyprland import AppWindow, Place


def window(address: str, workspace: int) -> AppWindow:
    return AppWindow(address=address, app="x", title="", pid=1, workspace=workspace, focus_order=0, at=(0, 0), size=(1, 1))


class Desk:
    """A desktop whose place a test moves, and which records every put-back."""

    def __init__(self) -> None:
        self.now = Place(workspace=1, focused="0xa", focused_workspace=1)
        self.shown = [window("0xa", 1), window("0xb", 2)]
        self.calls: list[tuple[str, object]] = []

    def place(self) -> Place:
        return self.now

    def windows(self) -> list[AppWindow]:
        return self.shown

    def focus(self, address: str) -> None:
        self.calls.append(("focus", address))

    def show_workspace(self, number: int) -> None:
        self.calls.append(("workspace", number))


def test_nothing_moved_nothing_is_done():
    desk = Desk()
    anchor = Anchor(desk)
    anchor.hold()
    assert anchor.check() == "" and desk.calls == []


def test_a_workspace_that_came_forward_on_the_working_screen_is_sent_back():
    """In a real session the planner pressed Alt+Tab and the screen it looked at was no longer Impress's."""
    desk = Desk()
    anchor = Anchor(desk)
    anchor.hold()
    desk.now = Place(workspace=2, focused="0xb", focused_workspace=2)
    note = anchor.check()
    assert desk.calls == [("workspace", 1), ("focus", "0xa")]
    assert "workspace 2 came forward" in note and "put back" in note


def test_a_focus_that_went_to_a_window_on_another_workspace_is_given_back_without_a_switch_of_the_screen():
    desk = Desk()
    anchor = Anchor(desk)
    anchor.hold()
    desk.now = Place(workspace=1, focused="0xb", focused_workspace=2)
    note = anchor.check()
    assert desk.calls == [("focus", "0xa")] and "another workspace" in note


def test_a_click_into_another_window_of_the_same_workspace_is_not_a_jump():
    desk = Desk()
    anchor = Anchor(desk)
    anchor.hold()
    desk.now = Place(workspace=1, focused="0xc", focused_workspace=1)
    assert anchor.check() == "" and desk.calls == []


def test_what_he_did_himself_is_never_undone_and_becomes_the_place_to_keep():
    desk, clock = Desk(), SimpleNamespace(now=10.0)
    touched = []
    anchor = Anchor(desk, user_since=lambda moment: bool(touched) and touched[-1] >= moment, clock=lambda: clock.now)
    anchor.hold()
    clock.now = 11.0
    touched.append(10.5)
    desk.now = Place(workspace=2, focused="0xb", focused_workspace=2)
    assert anchor.check() == "" and desk.calls == []
    assert anchor.check() == "", "the new place is the one kept"
    desk.now = Place(workspace=1, focused="0xa", focused_workspace=1)
    clock.now = 12.0
    assert "workspace 1 came forward" in anchor.check(), "a later jump away from where he put it is put back"


def test_a_window_that_closed_meanwhile_is_not_asked_for():
    desk = Desk()
    anchor = Anchor(desk)
    anchor.hold()
    desk.shown = [window("0xb", 2)]
    desk.now = Place(workspace=2, focused="0xb", focused_workspace=2)
    anchor.check()
    assert desk.calls == [("workspace", 1)]


class Engine:
    """Runs every step and says it went well."""

    def __init__(self) -> None:
        self.flowed: list[object] = []

    def flow(self, step, seen, cancel=None):
        self.flowed.append(step)
        return Result(ok=True, changed=False, region=None, ms=1.0, note="")


def step(verb: str, text: str = "") -> SimpleNamespace:
    return SimpleNamespace(verb=verb, text=text)


def test_hands_do_not_press_a_desktop_shortcut_and_tell_the_planner_why():
    engine = Engine()
    hands = Hands(engine, task="Find a photograph of a lighthouse")
    refused = hands.flow(step("key", "super+shift+b"), None)
    assert not refused.ok and "desktop shortcut" in refused.note and engine.flowed == []
    assert hands.flow(step("key", "ctrl+l"), None).ok and len(engine.flowed) == 1


def test_hands_press_the_shortcut_a_task_asks_for():
    hands = Hands(Engine(), task="go to workspace 2")
    assert hands.flow(step("key", "super+2"), None).ok


def test_hands_tell_the_planner_when_a_step_moved_the_desktop_and_it_was_put_back():
    desk, engine = Desk(), Engine()
    anchor = Anchor(desk)
    anchor.hold()
    hands = Hands(engine, task="draw", anchor=anchor)
    assert hands.flow(step("click"), None).note == ""
    desk.now = Place(workspace=2, focused="0xb", focused_workspace=2)
    outcome = hands.flow(step("click"), None)
    assert outcome.ok and "the desktop moved" in outcome.note and ("workspace", 1) in desk.calls


def test_a_key_or_typed_text_is_never_sent_to_a_window_the_focus_has_wandered_to():
    """The keys of the step must reach the window it works in, so the focus is given back before they are sent."""
    desk, order = Desk(), []
    desk.focus = lambda address: (order.append(f"focus {address}"), setattr(desk, "now", Place(workspace=1, focused=address, focused_workspace=1)))
    engine = Engine()
    engine.flow = lambda step, seen, cancel=None: order.append(f"send {step.verb}") or Result(ok=True, changed=False, region=None, ms=1.0, note="")
    anchor = Anchor(desk)
    anchor.hold()
    hands = Hands(engine, task="write the title", anchor=anchor)
    desk.now = Place(workspace=1, focused="0xb", focused_workspace=2)
    outcome = hands.flow(step("type", "Our Favorite Things"), None)
    assert order == ["focus 0xa", "send type"], "the focus came back before the text was typed"
    assert "the focus went to a window on another workspace" in outcome.note
