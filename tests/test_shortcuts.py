"""The shortcut table holds only keys that can be pressed and that stay in their window, and the decision model's pick
of one becomes keys or a command, but only when it is sure."""

import subprocess
from types import SimpleNamespace

import pytest
from fakes_live import FakeDecisions, make_window

from wingsuit.catalogue import Apps
from wingsuit.desktop import HyprDesktop
from wingsuit.intent import ELSEWHERE, NONE, Situation, Words, World, ask, decide
from wingsuit.keymap import MODIFIERS, Keymap
from wingsuit.keys import leaves
from wingsuit.shortcuts import load_shortcuts, show_keys
from wingsuit.steps import parse
from wingsuit.wire import WaylandError

TABLE = load_shortcuts(which=lambda program: f"/usr/bin/{program}")
IMPRESS = make_window("0xa", "libreoffice-impress", "Deck", 0)


def every_shortcut():
    for program in TABLE.programs():
        for shortcut in program.shortcuts:
            yield program.id, shortcut
    for shortcut in TABLE.common:
        yield "common", shortcut


def test_every_key_is_a_valid_step_that_stays_inside_its_window():
    for owner, shortcut in every_shortcut():
        if shortcut.keys:
            assert parse(f"key {shortcut.keys}").text == shortcut.keys, f"{owner}: {shortcut.say}"
            assert leaves(shortcut.keys) == "", f"{owner}: {shortcut.say} would leave the window"


def test_every_key_name_exists_on_the_keyboard_layout():
    try:
        layout = Keymap()
    except WaylandError:
        pytest.skip("libxkbcommon is not installed")
    for owner, shortcut in every_shortcut():
        for combination in shortcut.keys.split():
            *modifiers, key = combination.split("+")
            assert all(name in MODIFIERS for name in modifiers), f"{owner}: {shortcut.say}"
            assert layout.find_name(key) is not None, f"{owner}: {shortcut.say} names no key: {key}"


def test_a_program_that_is_named_in_the_table_is_found_by_its_window_class_in_any_case():
    assert TABLE.menu("libreoffice-impress").program == "LibreOffice Impress"
    assert TABLE.menu("Chromium").program == "Chromium"
    assert TABLE.menu("org.gnome.Nautilus").program == "Files"
    assert TABLE.menu("com.mitchellh.ghostty").program == "Ghostty"
    assert TABLE.menu("Alacritty").program == "Alacritty"
    assert TABLE.menu("herdr-app").program == "Herdr"


def test_a_program_has_its_own_shortcuts_then_the_common_ones_it_does_not_leave_out():
    impress = TABLE.menu("libreoffice-impress")
    assert impress.find("new slide").keys == "ctrl+m"
    assert impress.find("copy").keys == "ctrl+c" and impress.find("redo").keys == "ctrl+shift+z"
    assert impress.find("new tab") is None, "Impress has no tabs, and ctrl+t does nothing there"
    assert TABLE.menu("firefox").find("new tab").keys == "ctrl+t"
    assert TABLE.menu("firefox").find("full screen").keys == "F11"
    assert TABLE.menu("org.gnome.nautilus").find("save") is None, "ctrl+s selects files by a pattern in Files"


def test_a_terminal_takes_no_common_shortcut_because_ctrl_c_there_interrupts():
    ghostty = TABLE.menu("com.mitchellh.ghostty")
    assert ghostty.find("copy").keys == "ctrl+shift+c" and ghostty.find("paste").keys == "ctrl+shift+v"
    assert ghostty.find("undo") is None and ghostty.find("save") is None
    assert TABLE.menu("kitty") is None, "a terminal the table does not describe gets none, not the common ones"
    assert TABLE.menu("org.omarchy.btop") is None and TABLE.menu("org.omarchy.claude") is None, "a TUI in a terminal"


def test_a_program_the_table_does_not_know_gets_the_common_shortcuts_under_its_own_name():
    menu = TABLE.menu("some-app", name="Some App")
    assert menu.program == "Some App" and menu.find("copy").keys == "ctrl+c"


def test_a_shortcut_that_could_not_be_checked_is_never_offered(tmp_path):
    assert TABLE.menu("libreoffice-calc").find("autosum") is None
    path = tmp_path / "table.toml"
    path.write_text(
        '[common]\nshortcuts = [{ say = "copy", keys = "ctrl+c" }]\n'
        '[[program]]\nid = "a"\nname = "A"\nclasses = ["a"]\nshortcuts = [{ say = "guess", keys = "F9", checked = false }]\n'
    )
    assert [s.say for s in load_shortcuts(path).menu("a").shortcuts] == ["copy"]


def test_a_table_that_contradicts_itself_is_refused(tmp_path):
    head = '[common]\nshortcuts = [{ say = "copy", keys = "ctrl+c" }]\n[[program]]\nid = "a"\nname = "A"\nclasses = ["a"]\n'
    for broken, why in (
        ('shortcuts = [{ say = "x", keys = "F1" }, { say = "x", keys = "F2" }]\n', "twice"),
        ('shortcuts = [{ say = "x" }]\n', "neither keys nor a command"),
        ('without = ["paste"]\nshortcuts = []\n', "no common shortcuts"),
    ):
        path = tmp_path / "table.toml"
        path.write_text(head + broken)
        with pytest.raises(ValueError, match=why):
            load_shortcuts(path)


def test_herdr_runs_its_own_command_and_falls_back_to_keys_when_that_program_is_missing():
    herdr = TABLE.menu("herdr-app")
    assert herdr.find("new tab").command == ("herdr-app", "do", "tab.new")
    assert herdr.find("split right").command[-2:] == ("--direction", "right")
    assert all("--focus" not in " ".join(shortcut.command) for shortcut in herdr.shortcuts), "he asked to see each one"
    without = load_shortcuts(which=lambda program: None).menu("herdr-app")
    assert without.find("new tab").command == () and without.find("new tab").keys == "ctrl+shift+t"
    assert without.find("find") is None, "a shortcut that only the command does is dropped with it"


def test_keys_are_written_as_a_person_reads_them():
    assert show_keys("ctrl+shift+Page_Down") == "Ctrl+Shift+Page Down"
    assert show_keys("ctrl+m") == "Ctrl+M" and show_keys("F5") == "F5" and show_keys("ctrl+plus") == "Ctrl+Plus"


def test_the_planner_is_told_the_keys_of_the_program_in_focus():
    hint = TABLE.menu("libreoffice-impress").hint()
    assert hint.startswith("Keys of LibreOffice Impress") and "new slide = ctrl+m" in hint
    assert "autosum" not in TABLE.menu("libreoffice-calc").hint(), "a key nobody checked is not given to it"
    assert "find = " not in TABLE.menu("herdr-app").hint(), "a command alone is no key the planner can press"


def scene(window=IMPRESS, *, light=False, situation=None):
    world = World(apps=Apps([], {}), windows=lambda: [window], shortcuts=TABLE)
    return ask(Words(pieces=((0, "New slide."),), silence=0.5), situation or Situation(), world, light=light), world


def decided(question, said, world):
    return decide(question, FakeDecisions(lambda words, silence: said).decide(question.content, question.questions), world)


def test_the_models_choice_of_a_shortcut_is_a_question_about_the_program_in_focus_only():
    question, _ = scene()
    asked = question.questions["shortcut"]
    assert "LibreOffice Impress" in asked["instructions"]
    assert {"new slide", "copy", NONE} <= set(asked["criteria"]) and "new tab" not in asked["criteria"]
    assert asked["criteria"]["new slide"] == "Insert a new slide after the current one. (Ctrl+M)"
    assert "shortcut" in question.questions["kind"]["criteria"]
    assert "shortcut" not in scene(make_window("0xb", "kitty", "~", 0))[0].questions
    assert "shortcut" not in scene(light=True)[0].questions, "a light request leaves out the long options"
    assert "shortcut" not in scene(situation=Situation(focused="Impress: Deck" + ELSEWHERE))[0].questions


def test_a_sure_shortcut_becomes_keys_and_is_pressed_without_the_planner():
    question, world = scene()
    plan = decided(question, {"finished": 0.97, "kind": "shortcut", "shortcut": "new slide"}, world)
    assert plan.step == "act" and (plan.action.kind, plan.action.target) == ("keys", "ctrl+m")
    assert plan.action.label == "New slide (Ctrl+M)"


def test_a_shortcut_with_a_command_becomes_that_command():
    herdr = make_window("0xc", "herdr-app", "Herdr", 0)
    question, world = scene(herdr)
    plan = decided(question, {"finished": 0.97, "kind": "shortcut", "shortcut": "split right"}, world)
    assert (plan.action.kind, plan.action.target) == ("run", "herdr-app do pane.split --direction right")


def test_an_unsure_or_missing_shortcut_goes_to_the_planner_as_before():
    question, world = scene()
    unsure = decided(question, {"finished": 0.97, "kind": "shortcut", "shortcut": "new slide", "shortcut_confidence": 0.5}, world)
    assert unsure.step == "screen" and "unsure which shortcut" in unsure.why
    none = decided(question, {"finished": 0.97, "kind": "shortcut", "shortcut": NONE}, world)
    assert none.step == "screen" and none.why.endswith("no shortcut fits")
    assert decided(question, {"finished": 0.97, "kind": "screen"}, world).step == "screen"


def test_the_desktop_presses_keys_in_the_focused_window_and_runs_a_command_to_its_end(monkeypatch):
    steps = []
    hands = SimpleNamespace(frame=lambda: "frame", flow=lambda step, seen, cancel=None: steps.append((step.verb, step.text)))
    desktop = HyprDesktop(None, apps=None, hands=hands)
    desktop.key("ctrl+shift+t")
    assert steps == [("key", "ctrl+shift+t")]
    ran = []
    answer = SimpleNamespace(returncode=0, stdout="", stderr="")
    monkeypatch.setattr(subprocess, "run", lambda words, **keywords: ran.append(words) or answer)
    desktop.run("herdr-app do pane.split --direction right")
    assert ran == [["herdr-app", "do", "pane.split", "--direction", "right"]]
    failed = SimpleNamespace(returncode=1, stdout='{ "error": "no such pane" }', stderr="")
    monkeypatch.setattr(subprocess, "run", lambda words, **keywords: failed)
    with pytest.raises(RuntimeError, match="herdr-app failed .1.: .*no such pane"):
        desktop.run("herdr-app do pane.go --direction left")
