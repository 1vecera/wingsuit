"""The command's choices: its options, which planner plans, where the window goes and what it exits with."""

import io
import json
from types import SimpleNamespace

import pytest

from wingsuit import cli, voice
from wingsuit.cli import (
    EXIT_DONE,
    EXIT_FAILED,
    EXIT_STOPPED,
    _start_planner,
    _work,
    choose_planner,
    is_same_desktop,
    parse_arguments,
    summarize,
)
from wingsuit.controls import Controls, Hands
from wingsuit.driver import CHECKED, Look, Report
from wingsuit.permissions import COUNTDOWN, NOTICES, RULES, notice, rules
from wingsuit.wire import WaylandError


def test_the_task_may_come_in_several_words_and_opus_low_plans_by_default():
    arguments = parse_arguments(["book", "the", "14:00", "slot", "for", "Jana"])
    assert arguments.task == "book the 14:00 slot for Jana"
    assert (arguments.model, arguments.effort, arguments.fast, arguments.no_window) == ("opus", "low", False, False)
    assert arguments.confirm_timeout == 30.0


@pytest.mark.parametrize(
    ("asked", "fast", "key", "planner", "said"),
    [
        ("claude", False, "k", "claude", ""),
        ("claude", True, "k", "inkling", ""),
        ("claude", True, None, "claude", "--fast needs CEREBRAS_API_KEY"),
        ("inkling", False, None, "claude", "--planner inkling needs CEREBRAS_API_KEY"),
        ("chatgpt", False, None, "chatgpt", ""),
    ],
)
def test_fast_picks_inkling_only_with_a_key(asked, fast, key, planner, said):
    chosen, note = choose_planner(asked, fast=fast, key=key)
    assert chosen == planner and note.startswith(said)


def test_a_finished_run_exits_zero_with_its_time_and_result():
    report = Report(result="Booked", turns=2, steps=13, seconds=2.913)
    code, line = summarize(report, finished=True, stopped_by="", halt_ms=None)
    assert (code, line) == (EXIT_DONE, "Done in 2.91 s (13 steps, 2 looks): Booked")


def test_a_run_without_done_fails():
    report = Report(result="stopped after 40 turns", turns=40, seconds=61.0)
    assert summarize(report, finished=False, stopped_by="", halt_ms=None)[0] == EXIT_FAILED


def test_a_stopped_run_says_how_fast_input_halted_even_after_done():
    report = Report(result="Booked", steps=4)
    code, line = summarize(report, finished=True, stopped_by="Stop", halt_ms=7.6)
    assert (code, line) == (EXIT_STOPPED, "You stopped it with Stop after 4 steps; input halted 8 ms after the press.")


def test_the_window_shares_the_screen_only_when_the_work_is_on_this_session(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "agentdesk").mkdir()
    (tmp_path / "agentdesk/state.json").write_text(json.dumps({"socket": "wayland-3"}))
    assert is_same_desktop(None, "wayland-1")
    assert is_same_desktop(str(tmp_path / "wayland-1"), "wayland-1")
    assert not is_same_desktop("wayland-3", "wayland-1")
    assert not is_same_desktop("agentdesk", "wayland-1")
    assert is_same_desktop("agentdesk", "wayland-3")


def test_summarize_fails_a_finished_run_that_the_check_refused() -> None:
    report = Report(result="booked", seconds=3.0, verified=False, check="the name is wrong")
    code, line = summarize(report, finished=True, stopped_by="", halt_ms=None)
    assert code == EXIT_FAILED
    assert "the name is wrong" in line


def test_the_trace_holds_the_report_with_its_looks(tmp_path):
    report = Report(result="Booked", turns=1, steps=2, seconds=1.5, looks=[Look(planner=1.0, steps=2)])
    driver = SimpleNamespace(run=lambda task, judge, lister: report)
    controls = Controls(out=io.StringIO(), answers=None, timeout=1.0)
    controls.finished = "Booked"
    trace = tmp_path / "trace.json"
    code, _ = _work(driver, task="book", controls=controls, hands=Hands(SimpleNamespace()), judge=None, trace=trace)
    written = json.loads(trace.read_text())
    assert (code, written["task"], written["steps"], written["looks"][0]["planner"]) == (EXIT_DONE, "book", 2, 1.0)


def test_a_claude_planner_hears_of_the_check_only_when_one_follows(monkeypatch):
    prompts = []
    monkeypatch.setattr(cli, "Claude", lambda prompt, model, effort, command: prompts.append(prompt))
    for checked in (True, False):
        _start_planner("claude", size=(10, 10), model="opus", effort="low", checked=checked)
    assert CHECKED in prompts[0] and CHECKED not in prompts[1]


@pytest.mark.parametrize(("argv", "mode"), [(["book it"], "auto"), (["--mode", "bypass", "book it"], "bypass")])
def test_the_mode_is_auto_unless_bypass_is_asked_for(argv, mode):
    assert parse_arguments(argv).mode == mode
    assert voice.parse_arguments(["live", *argv[:-1]]).mode == mode


def test_in_bypass_mode_every_planner_hears_that_nobody_answers(monkeypatch):
    prompts = []
    monkeypatch.setattr(cli, "Claude", lambda prompt, model, effort, command: prompts.append(prompt))
    monkeypatch.setattr(cli, "Inkling", lambda size, rules: prompts.append(rules))
    monkeypatch.setattr(voice, "Claude", lambda prompt, model, effort, command: prompts.append(prompt))
    for planner in ("claude", "inkling"):
        _start_planner(planner, size=(10, 10), model="opus", effort="low", checked=True, rules=RULES["bypass"])
    voice._make_brain("claude", size=(10, 10), model="opus", effort="low", rules=RULES["bypass"])
    _start_planner("claude", size=(10, 10), model="opus", effort="low", checked=True, rules=RULES["auto"])
    assert all("never write confirm" in prompt for prompt in prompts[:3])
    assert "never write confirm" not in prompts[3] and prompts[3].endswith(CHECKED)


def test_bypass_has_a_countdown_unless_it_is_turned_off():
    assert parse_arguments(["--mode", "bypass", "book it"]).no_countdown is False
    assert parse_arguments(["--mode", "bypass", "--no-countdown", "book it"]).no_countdown is True
    assert voice.parse_arguments(["live", "--no-countdown"]).no_countdown is True
    assert voice.parse_arguments(["live"]).no_countdown is False


def test_the_planner_hears_to_confirm_and_wait_when_bypass_counts_down_and_to_never_ask_otherwise():
    counted, plain = rules("bypass", COUNTDOWN), rules("bypass", 0.0)
    assert "Write confirm" in counted and f"{COUNTDOWN:g} s" in counted and "never write confirm" not in counted
    assert plain == RULES["bypass"] and "never write confirm" in plain
    assert rules("auto", COUNTDOWN) == ""


def test_the_start_line_of_bypass_says_it_counts_down_unless_it_does_not():
    assert f"counts down {COUNTDOWN:g} s" in notice("bypass", COUNTDOWN)
    assert notice("bypass", 0.0) == NOTICES["bypass"] and "never asks" in notice("bypass")
    assert notice("auto", COUNTDOWN).startswith("Auto mode")


def test_the_user_watch_is_off_with_no_takeover_and_on_the_sandbox_never(monkeypatch):
    started = []
    monkeypatch.setattr(cli.takeover, "start", lambda *a, **k: started.append(a) or SimpleNamespace(notes=[]))
    heard = []
    assert cli._start_takeover(parse_arguments(["--no-takeover", "go"]), heard) is None
    assert cli._start_takeover(parse_arguments(["--display", "agentdesk", "go"]), heard) is None
    assert started == []
    assert cli._start_takeover(parse_arguments(["go"]), heard) is not None and len(started) == 1


def test_a_desktop_that_cannot_be_watched_is_said_in_one_line_and_the_task_goes_on(monkeypatch, capsys):
    def cannot(*arguments, **keywords):
        raise WaylandError("no ext-idle-notify-v1")

    monkeypatch.setattr(cli.takeover, "start", cannot)
    assert cli._start_takeover(parse_arguments(["go"]), []) is None
    assert capsys.readouterr().out == "Your mouse and keyboard are not watched: no ext-idle-notify-v1.\n"
