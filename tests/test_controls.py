"""The person's side of a run: steps in a few words, yes or no from the window or the terminal, and Stop."""

import io
import os
import threading
import time
from types import SimpleNamespace

import pytest

from wingsuit.controls import STOPPED, Controls, Hands, describe


class FakeWindow:
    def __init__(self) -> None:
        self.shown, self.asked = [], []

    def show(self, text: str, tone: str = "working") -> None:
        self.shown.append((text, tone))

    def ask(self, question: str, deadline: float, *, goes_on: bool = False) -> None:
        self.asked.append(question)
        self.goes_on = goes_on


@pytest.fixture
def pipe():
    """Give a pipe whose read end stands in for stdin; the write end is the person typing."""
    reader, writer = os.pipe()
    yield reader, writer
    for end in (reader, writer):
        try:
            os.close(end)
        except OSError:
            pass


def make_controls(answers=None, timeout=5.0, window=None):
    controls = Controls(out=io.StringIO(), answers=answers, timeout=timeout)
    controls.window = window
    return controls


@pytest.mark.parametrize(
    ("line", "words"),
    [
        ("click 412 188", "Click at 412, 188"),
        ("double 5 6", "Double-click at 5, 6"),
        ('click "Continue"', "Click “Continue”"),
        ("right “New folder”", "Right-click “New folder”"),
        ("scan 632 400", "Scroll through the list"),
        ("back 3", "Scroll back to picture 3"),
        ("type Jana Nováková", "Type “Jana Nováková”"),
        ("type first\\nsecond", "Type “first ⏎ second”"),
        ("type " + "x" * 60, "Type “" + "x" * 39 + "…”"),
        ("key Tab", "Press Tab"),
        ("scroll 10 10 down 3", "Scroll down"),
        ("wait change 800", "Wait for the screen"),
        ("wait 300", "Wait 300 ms"),
        ("look", "Look at the screen"),
        ("I will click the button", "Not a step, so ignored: I will click the button"),
    ],
)
def test_describe_says_what_a_step_does_in_a_few_words(line, words):
    assert describe(line) == words


def test_steps_are_printed_with_their_time_and_done_is_kept():
    window = FakeWindow()
    controls = make_controls(window=window)
    for line in ("click 1 2", "say Almost there", "confirm Book?", "done Booked"):
        controls.show(line)
    printed = controls._out.getvalue().splitlines()
    assert len(printed) == 1 and printed[0].endswith(" s  Click at 1, 2")
    assert controls.finished == "Booked"
    assert window.shown[-1] == ("Done: Booked", "done")


def test_a_press_in_the_window_answers():
    window = FakeWindow()
    controls = make_controls(window=window)
    threading.Timer(0.05, controls.press, args=("yes",)).start()
    assert controls.ask("Book it?") == "yes"
    assert window.asked == ["Book it?"]


def test_a_line_typed_in_the_terminal_answers(pipe):
    reader, writer = pipe
    controls = make_controls(answers=reader)
    threading.Timer(0.05, os.write, args=(writer, b"y")).start()
    threading.Timer(0.1, os.write, args=(writer, b"es\n")).start()
    assert controls.ask("Book it?") == "yes"
    os.write(writer, b"whatever\n")
    assert controls.ask("And now?") == "no"


def test_no_answer_in_time_counts_as_no(pipe):
    controls = make_controls(answers=pipe[0], timeout=0.15)
    assert controls.ask("Book it?") == "no (no answer within 0.15 s)"


def test_with_nobody_to_answer_the_question_is_no_at_once(pipe):
    reader, writer = pipe
    os.close(writer)
    controls = make_controls(answers=reader, timeout=30)
    timer = threading.Timer(1.0, controls.stop, args=("test",))
    timer.start()
    assert controls.ask("Book it?") == "no (nobody can answer here)"
    timer.cancel()


def test_a_press_from_before_the_question_does_not_answer_it():
    controls = make_controls(window=FakeWindow(), timeout=0.15)
    controls.press("yes")
    assert controls.ask("Book it?").startswith("no (no answer")


def test_stop_while_asking_is_no_and_halts_once():
    window, halts = FakeWindow(), []
    controls = make_controls(window=window)
    controls.on_stop = lambda: halts.append(1)
    threading.Timer(0.05, controls.press, args=("stop",)).start()
    assert controls.ask("Book it?") == f"no ({STOPPED})"
    controls.stop("Ctrl-C")
    assert (halts, controls.stopped_by) == ([1], "Stop")
    assert ("Stopped", "stopped") in window.shown


class Clock:
    def __init__(self) -> None:
        self.now = 10.0

    def __call__(self) -> float:
        return self.now


def test_hands_refuse_every_step_after_stop():
    engine = SimpleNamespace(flow=lambda step, seen, cancel: SimpleNamespace(ok=True, note=""))
    hands = Hands(engine, clock=Clock())
    assert hands.flow("click 1 1", None).ok
    hands.halt()
    refused = hands.flow("click 1 1", None)
    assert (refused.ok, refused.note, hands.halt_ms) == (False, STOPPED, 0.0)


def test_hands_pass_other_engine_methods_through():
    hands = Hands(SimpleNamespace(replaced=lambda since: [since]))
    assert hands.replaced(1.5) == [1.5]


def test_hands_time_the_step_that_was_running_at_stop():
    clock = Clock()
    hands = Hands(SimpleNamespace(), clock=clock)

    def flow(step, seen, cancel):
        hands.halt()
        clock.now += 0.012
        return SimpleNamespace(ok=True, note="")

    hands._engine = SimpleNamespace(flow=flow)
    hands.flow("type hello", None)
    assert hands.halt_ms == pytest.approx(12.0)


def test_bypass_mode_answers_yes_at_once_without_asking_anyone():
    window, events = FakeWindow(), []
    controls = Controls(
        out=io.StringIO(), answers=None, timeout=30.0, mode="bypass", watch=lambda event, **fields: events.append(event)
    )
    controls.window = window
    started = time.monotonic()
    answer = controls.ask("Send the email to Jana?")
    assert answer.startswith("yes") and time.monotonic() - started < 0.1
    assert window.asked == [] and window.shown[-1][0] == "Not asked: Send the email to Jana?"
    assert events == ["confirm"]


@pytest.mark.parametrize("mode", ["auto", "bypass"])
def test_stop_halts_the_same_in_both_modes_and_a_later_question_is_no(mode):
    halted = []
    controls = Controls(out=io.StringIO(), answers=None, timeout=5.0, mode=mode)
    controls.on_stop = lambda: halted.append(True)
    controls.stop("Ctrl-C")
    controls.stop("Stop")
    assert halted == [True] and controls.stopped_by == "Ctrl-C"
    assert controls.ask("Delete the file?") == f"no ({STOPPED})"


def test_without_anywhere_to_print_the_controls_only_tell_the_watcher():
    events = []
    controls = Controls(out=None, answers=None, timeout=1.0, watch=lambda event, **fields: events.append((event, fields)))
    controls.show('click "Continue"')
    controls.show("done booked")
    assert events == [("step", {"line": 'click "Continue"', "text": "Click “Continue”"}), ("done", {"result": "booked"})]


def make_counting(countdown=0.3, window=None, answers=None, **keywords):
    events = []
    controls = Controls(
        out=io.StringIO(), answers=answers, timeout=30.0, mode="bypass", countdown=countdown,
        watch=lambda event, **fields: events.append((event, fields)), **keywords,
    )
    controls.window = window
    return controls, events


def test_bypass_counts_down_before_going_on_and_silence_is_yes():
    window = FakeWindow()
    controls, events = make_counting(window=window)
    started = time.monotonic()
    answer = controls.ask("Send the email to Jana?")
    assert answer.startswith("yes") and 0.25 < time.monotonic() - started < 1.0
    assert window.asked == ["Send the email to Jana?"] and window.goes_on is True
    assert events[0] == ("confirm", {"question": "Send the email to Jana?", "asked": True, "timeout": 0.3, "countdown": True})
    assert window.shown[-1] == ("Going on", "working")


def test_stop_during_the_countdown_ends_it_as_no():
    controls, _ = make_counting(countdown=5.0, window=FakeWindow())
    threading.Timer(0.1, lambda: controls.press("stop")).start()
    started = time.monotonic()
    assert controls.ask("Delete the folder?") == f"no ({STOPPED})"
    assert time.monotonic() - started < 1.0


def test_no_during_the_countdown_is_no_and_yes_goes_on_at_once():
    for button, wanted in (("no", "no"), ("yes", "yes")):
        controls, _ = make_counting(countdown=5.0, window=FakeWindow())
        threading.Timer(0.1, lambda controls=controls, button=button: controls.press(button)).start()
        started = time.monotonic()
        assert controls.ask("Pay the invoice?") == wanted
        assert time.monotonic() - started < 1.0


def test_n_typed_in_the_terminal_ends_the_countdown(pipe):
    reader, writer = pipe
    controls, _ = make_counting(countdown=5.0, answers=reader)
    threading.Timer(0.1, lambda: os.write(writer, b"n\n")).start()
    assert controls.ask("Publish the post?") == "no"


def test_a_countdown_of_none_answers_yes_at_once_as_before():
    controls, events = make_counting(countdown=0.0, window=FakeWindow())
    started = time.monotonic()
    assert controls.ask("Send?").startswith("yes") and time.monotonic() - started < 0.1
    assert events == [("confirm", {"question": "Send?", "asked": False, "answer": events[0][1]["answer"]})]


def test_auto_mode_still_asks_and_silence_is_still_no():
    controls = Controls(out=io.StringIO(), answers=None, timeout=0.2, mode="auto", countdown=3.0)
    controls.window = FakeWindow()
    assert controls.ask("Send?") == "no (no answer within 0.2 s)"


def test_the_pause_is_said_in_one_line_in_the_terminal_and_the_window_and_the_resume_too():
    window = FakeWindow()
    controls, events = make_counting(window=window)
    controls.paused()
    controls.resumed()
    said = controls._out.getvalue()
    assert said.count("Paused:") == 1 and "Esc twice" in said and "1.5 s" in said and said.rstrip().endswith("Going on")
    assert [event for event, _ in events] == ["paused", "resumed"]
    assert [text for text, _ in window.shown] == ["Paused: you are using the mouse or keyboard", "Going on"]


def test_nothing_is_said_about_a_pause_while_a_question_shows():
    controls, events = make_counting(countdown=5.0, window=FakeWindow())
    threading.Timer(0.1, lambda: (controls.paused(), controls.resumed(), controls.press("yes"))).start()
    controls.ask("Send?")
    assert [event for event, _ in events if event in ("paused", "resumed")] == []


class FakeEngine:
    size = (10, 10)

    def __init__(self) -> None:
        self.takeover = SimpleNamespace(waited=[], wait_calm=lambda halted: self.takeover.waited.append(halted()))

    def frame(self):
        return "picture"


def test_hands_wait_for_the_user_to_be_still_before_the_next_picture_and_not_after_stop():
    engine = FakeEngine()
    hands = Hands(engine)
    assert hands.frame() == "picture" and engine.takeover.waited == [False]
    hands.halt()
    hands.frame()
    assert engine.takeover.waited == [False, True]
