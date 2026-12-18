"""What the panel of `wingsuit live` shows from moment to moment, on a clock the tests move."""

import time

import pytest

from wingsuit import live_panel
from wingsuit.live_panel import LivePanel, result_hold
from wingsuit.panel import View


class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


class FakeWindow:
    def __init__(self):
        self.views = []

    def show_view(self, view):
        self.views.append(view)

    def close(self):
        pass


@pytest.fixture
def clock():
    return Clock()


def test_nothing_shows_while_it_waits(clock):
    panel = LivePanel(None, clock=clock)
    assert panel.view(clock.now) == View()


def test_his_words_show_at_once_then_a_request_runs_in_one_line_with_stop(clock):
    panel = LivePanel(None, clock=clock)
    panel.doing("", "listening")
    panel.heard("open Firefox and go to")
    assert panel.view(clock.now) == View(kind="hearing", text="open Firefox and go to")
    panel.doing("Working: open Firefox and go to the FT")
    assert panel.view(clock.now) == View(kind="working", text="Working: open Firefox and go to the FT", stop=True)


def test_a_result_shows_briefly_and_goes_away_on_its_own(clock):
    panel = LivePanel(None, clock=clock)
    panel.heard("open the terminal")
    panel.doing("Open Ghostty", "done")
    assert panel.view(clock.now) == View(kind="done", text="Open Ghostty")
    clock.now += result_hold("Open Ghostty", "done")
    assert panel.view(clock.now) == View()


def test_a_long_result_or_a_stop_stays_longer_but_never_long():
    assert result_hold("Open Ghostty", "done") < result_hold("Open Ghostty", "stopped")
    assert result_hold("Open Ghostty", "done") < result_hold("Booked the 14:00 slot for Jana Nováková", "done")
    assert result_hold(" ".join(["word"] * 100), "done") == live_panel.LONGEST_HOLD


def test_new_words_replace_a_result_at_once(clock):
    panel = LivePanel(None, clock=clock)
    panel.doing("Open Ghostty", "done")
    panel.doing("", "listening")
    panel.heard("and type")
    assert panel.view(clock.now) == View(kind="hearing", text="and type")


def test_words_not_for_the_computer_take_the_panel_down(clock):
    panel = LivePanel(None, clock=clock)
    panel.heard("so I told her that")
    panel.doing("", "listening")
    assert panel.view(clock.now) == View()


def test_words_that_lead_nowhere_go_after_a_while(clock):
    panel = LivePanel(None, clock=clock)
    panel.heard("open the")
    clock.now += live_panel.WORDS_HOLD
    assert panel.view(clock.now) == View()


def test_words_he_speaks_while_work_runs_keep_stop_and_the_steps_do_not_hide_them(clock):
    panel = LivePanel(None, clock=clock)
    panel.doing("Working: book the table")
    panel.heard("no, the other")
    panel.show("Click “Book”")
    assert panel.view(clock.now) == View(kind="hearing", text="no, the other", stop=True)
    panel.doing("", "listening")
    assert panel.view(clock.now) == View(kind="working", text="Click “Book”", stop=True)


def test_a_countdown_that_goes_on_by_itself_says_so_in_its_view(clock):
    panel = LivePanel(None, clock=clock)
    panel.ask("Send the email?", clock.now + 3, goes_on=True)
    assert panel.view(clock.now).goes_on is True
    panel.ask("Send the email?", clock.now + 30)
    assert panel.view(clock.now).goes_on is False


def test_a_question_stays_until_it_is_answered(clock):
    panel = LivePanel(None, clock=clock)
    panel.doing("Working: book the table")
    panel.ask("Book it?", clock.now + 30)
    clock.now += 600
    view = panel.view(clock.now)
    assert (view.kind, view.text, view.stop, view.timeout) == ("asking", "Book it?", True, 30)
    assert panel.asking and panel.question == "Book it?"
    panel.show("Going on")
    assert not panel.asking and panel.view(clock.now) == View(kind="working", text="Going on", stop=True)


def test_stop_ends_the_run_and_the_question(clock):
    panel = LivePanel(None, clock=clock)
    panel.doing("Working: book the table")
    panel.ask("Book it?", clock.now + 30)
    panel.doing("Stopped", "stopped")
    assert not panel.asking and panel.view(clock.now) == View(kind="stopped", text="Stopped")


def test_the_window_gets_each_change_once_and_the_hidden_panel_when_a_result_is_due(monkeypatch):
    monkeypatch.setattr(live_panel, "RESULT_HOLD", 0.05)
    window = FakeWindow()
    panel = LivePanel(window)
    panel.heard("open the terminal")
    panel.heard("open the terminal")
    panel.doing("Open Ghostty", "done")
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline and window.views[-1] != View():
        time.sleep(0.02)
    panel.close()
    assert window.views == [
        View(kind="hearing", text="open the terminal"),
        View(kind="done", text="Open Ghostty"),
        View(),
    ]
