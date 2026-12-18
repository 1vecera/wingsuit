"""The driver acts on streamed lines, stops answers that no longer fit, and obeys new instructions."""

import threading
import time
from types import SimpleNamespace

from wingsuit.driver import CUT, Driver
from wingsuit.steps import NotACommand
from wingsuit.steps import parse as parse_step


def _raise(error: Exception):
    raise error


class ScriptedBrain:
    """Answer each turn from a script and remember what the driver sent."""

    def __init__(self, *turns: list[str]) -> None:
        self.turns, self.sent, self.interrupts = list(turns), [], 0

    def lines(self, text: str, jpeg: bytes):
        self.sent.append(text)
        yield from self.turns.pop(0)

    def interrupt(self) -> None:
        self.interrupts += 1


class FakeScreen:
    size = (100, 100)

    def __init__(self, on_act=None, windows=()) -> None:
        self.acted, self.on_act, self.caught_up, self.windows = [], on_act, 0, list(windows)

    def frame(self):
        return SimpleNamespace(jpeg=lambda: b"")

    def window(self) -> str:
        return self.windows.pop(0) if self.windows else ""

    def catch_up(self, cancel=None, *, expecting=False) -> None:
        self.caught_up += 1

    def flow(self, step, seen, cancel: threading.Event | None = None):
        self.acted.append(step)
        failed = bool(self.on_act and self.on_act(step))
        return SimpleNamespace(ok=not failed, changed=True, note="refused" if failed else "", ms=0.0, waited_ms=0.0, read_ms=0.0)


def parse(line: str) -> str:
    if line.split()[0] not in {"click", "key", "type"}:
        raise ValueError(f"unknown command {line.split()[0]}")
    return line


def test_runs_all_steps_of_one_answer_and_reports_the_result():
    screen, brain = FakeScreen(), ScriptedBrain(["click 1 2", "type hi", "done Wrote hi"])
    report = Driver(screen, parse, brain).run("write hi")
    assert screen.acted == ["click 1 2", "type hi"]
    assert (report.result, report.turns, report.steps) == ("Wrote hi", 1, 2)
    assert screen.caught_up == 1, "the screen settles once for the answer, not after every step"


def test_failed_step_voids_the_rest_and_tells_claude():
    screen = FakeScreen(on_act=lambda step: step == "click 1 2")
    brain = ScriptedBrain(["click 1 2", "type secret"], ["done ok"])
    Driver(screen, parse, brain).run("task")
    assert screen.acted == ["click 1 2"]
    assert brain.interrupts >= 1
    assert "click 1 2 -> failed: refused" in brain.sent[1]


def test_prose_is_never_executed():
    screen, brain = FakeScreen(), ScriptedBrain(["I will click", "click 1 2"], ["done ok"])
    Driver(screen, parse, brain).run("task")
    assert screen.acted == []
    assert "not a command" in brain.sent[1]


def test_new_instruction_stops_the_batch_and_comes_first_next_turn():
    screen, brain = FakeScreen(), ScriptedBrain(["click 1 2", "click 3 4"], ["done stopped"])
    driver = Driver(screen, parse, brain)
    screen.on_act = lambda step: driver.steer("stop")
    driver.run("task")
    assert screen.acted == ["click 1 2"]
    assert "takes priority: stop" in brain.sent[1]


def test_confirm_waits_for_the_user_and_passes_the_answer_on():
    screen, brain = FakeScreen(), ScriptedBrain(["confirm Send it?", "click 9 9"], ["done not sent"])
    driver = Driver(screen, parse, brain, tell=lambda text: driver.steer("no"))
    driver.run("send")
    assert screen.acted == []
    assert "the user answered: no" in brain.sent[1]


def test_on_step_hears_each_line_before_it_runs():
    heard = []
    screen = FakeScreen(on_act=lambda step: heard.append(f"ran {step}"))
    brain = ScriptedBrain(["click 1 2", "say hello", "type hi", "done ok"])
    Driver(screen, parse, brain, tell=lambda text: None, on_step=heard.append).run("task")
    assert heard == ["click 1 2", "ran click 1 2", "say hello", "type hi", "ran type hi", "done ok"]


def test_ask_answers_a_confirm_without_waiting_for_steer():
    questions = []
    screen, brain = FakeScreen(), ScriptedBrain(["confirm Book it?", "click 9 9"], ["click 5 5", "done booked"])
    Driver(screen, parse, brain, ask=lambda question: questions.append(question) or "yes").run("book")
    assert questions == ["Book it?"]
    assert "the user answered: yes" in brain.sent[1]
    assert screen.acted == ["click 5 5"], "the rest of the answer that asked is void"


def test_stop_halts_input_and_ends_the_run_without_another_turn():
    screen, brain = FakeScreen(), ScriptedBrain(["click 1 2", "click 3 4", "type late"], ["click 7 7"])
    driver = Driver(screen, parse, brain)
    screen.on_act = lambda step: driver.stop()
    report = driver.run("task")
    assert screen.acted == ["click 1 2"]
    assert (report.turns, len(brain.sent)) == (1, 1)
    assert brain.interrupts >= 1
    assert not report.result.startswith("ok")


def test_stop_while_asking_ends_the_run():
    screen, brain = FakeScreen(), ScriptedBrain(["confirm Send?", "click 1 1"], ["click 2 2"])
    driver = Driver(screen, parse, brain)
    driver.ask = lambda question: driver.stop() or "no"
    report = driver.run("send")
    assert (screen.acted, report.turns) == ([], 1)


def test_stop_releases_a_confirm_that_waits_for_steer():
    screen, brain = FakeScreen(), ScriptedBrain(["confirm Send?"], ["click 2 2"])
    driver = Driver(screen, parse, brain, tell=lambda text: threading.Timer(0.05, driver.stop).start())
    report = driver.run("send")
    assert (screen.acted, report.turns) == ([], 1)


def test_a_driver_stopped_before_it_starts_does_nothing():
    screen, brain = FakeScreen(), ScriptedBrain(["click 1 2"])
    driver = Driver(screen, parse, brain)
    driver.stop()
    report = driver.run("task")
    assert (screen.acted, report.turns, brain.sent) == ([], 0, [])


def test_each_look_says_where_its_time_went():
    """Planner waits, step time and the settle are counted apart; a step's wait for the screen is part of its time."""

    class SlowBrain(ScriptedBrain):
        def lines(self, text: str, jpeg: bytes):
            self.sent.append(text)
            for line in self.turns.pop(0):
                time.sleep(0.02)
                yield line

    class TimedScreen(FakeScreen):
        def catch_up(self, cancel=None, *, expecting=False) -> None:
            time.sleep(0.03)

        def flow(self, step, seen, cancel=None):
            self.acted.append(step)
            return SimpleNamespace(ok=True, changed=True, note="", ms=50.0, waited_ms=20.0, read_ms=0.0)

    brain = SlowBrain(["click 1 2", "type hi", "look", "click 9 9"], ["done ok"])
    report = Driver(TimedScreen(), parse, brain).run("task")
    first, second = report.looks
    assert (first.steps, second.steps, len(first.lines), len(second.lines)) == (2, 0, 3, 1)
    assert (first.acting, first.waited) == (0.1, 0.04)
    assert first.planner >= 0.08, "three lines before the look and the skipped line after it"
    assert 0.02 <= first.first_line < first.planner
    assert first.tail >= 0.02, "the line after look is drained, not run"
    assert first.settle >= 0.03 and second.settle >= 0.03
    assert first.lines[1][2] == "type hi -> sent" and first.lines[1][0] < first.lines[2][0]


def test_a_note_in_the_answer_is_skipped_and_the_steps_after_it_still_run():
    screen, brain = FakeScreen(), ScriptedBrain(["Need to see more listings.", "scroll 5 5 down 3", "look"], ["done ok"])
    Driver(screen, parse_step, brain).run("task")
    assert [step.line for step in screen.acted] == ["scroll 5 5 down 3"]
    assert "Need to see more listings. -> ignored, not a command" in brain.sent[1]


def test_an_answer_cut_short_after_a_failed_step_is_said_to_be_cut_by_wingsuit_not_the_user():
    """Claude Code shows the planner an interrupted answer as the user's interruption unless it is told otherwise."""
    screen = FakeScreen(on_act=lambda step: step == "click 1 2")
    brain = ScriptedBrain(["click 1 2", "type x"], ["click 3 4", "look"], ["done ok"])
    Driver(screen, parse, brain).run("task")
    assert CUT in brain.sent[1]
    assert CUT not in brain.sent[2], "an answer that ends with look ends as the planner meant"


def test_the_screen_is_expected_to_react_before_the_next_picture():
    calls = []

    class Watched(FakeScreen):
        def catch_up(self, cancel=None, *, expecting=False) -> None:
            calls.append(expecting)

    Driver(Watched(), parse, ScriptedBrain(["click 1 2", "look"], ["done ok"])).run("task")
    assert calls == [True, True]


def test_each_message_names_the_window_in_focus_when_the_picture_was_taken():
    windows = ["Window in focus: “Untitled 1 - LibreOffice Writer”", "Window in focus: “annual-meeting.odt - LibreOffice Writer”"]
    brain = ScriptedBrain(["key ctrl+s", "look"], ["done saved"])
    Driver(FakeScreen(windows=windows), parse, brain).run("write and save")
    assert brain.sent[0] == f"Task: write and save\n{windows[0]}"
    assert brain.sent[1].endswith(f"Continue.\n{windows[1]}")


def test_a_message_without_a_known_window_says_nothing_about_it():
    brain = ScriptedBrain(["done ok"])
    Driver(FakeScreen(), parse, brain).run("task")
    assert brain.sent == ["Task: task"]


def test_a_line_that_is_not_a_step_is_never_shown_as_one_and_a_step_is_shown_when_the_ones_before_it_have_ended():
    """A real session showed the planner's notes ("I'll pick light pink…") in the panel as if they were steps."""
    events = []

    def notes_are_not_commands(line: str) -> str:
        return line if line.split()[0] in {"click", "type"} else _raise(NotACommand(line))

    screen = FakeScreen(on_act=lambda step: events.append(f"ran {step}"))
    brain = ScriptedBrain(["I'll pick light pink, then select the petal.", "click 1 2", "Add leaves.", "type hi", "done ok"])
    Driver(screen, notes_are_not_commands, brain, on_step=lambda line: events.append(f"shown {line}")).run("task")
    assert events == ["shown click 1 2", "ran click 1 2", "shown type hi", "ran type hi", "shown done ok"]


def test_a_step_is_shown_only_as_it_is_sent_not_when_the_planner_has_written_it():
    """Both lines are written at once; the second is shown after the first has run, not before."""
    events = []
    screen = FakeScreen(on_act=lambda step: events.append(f"ran {step}"))
    brain = ScriptedBrain(["click 1 2", "click 3 4", "done ok"])
    Driver(screen, parse, brain, on_step=lambda line: events.append(f"shown {line}")).run("task")
    assert events.index("shown click 3 4") > events.index("ran click 1 2")


def test_the_last_look_is_told_to_end_with_done_and_a_plain_line():
    screen = FakeScreen()
    brain = ScriptedBrain(["look"], ["look"], ["done Changed the petals to pink."])
    report = Driver(screen, parse, brain, max_turns=3).run("make it pretty")
    assert "last look" in brain.sent[2] and "last look" not in brain.sent[1]
    assert (report.result, report.out_of_looks) == ("Changed the petals to pink.", False)


def test_a_task_that_spends_every_look_without_done_says_so():
    screen = FakeScreen()
    brain = ScriptedBrain(["click 1 2"], ["click 3 4"], ["click 5 6"])
    report = Driver(screen, parse, brain, max_turns=3).run("make it pretty")
    assert report.out_of_looks and report.turns == 3 and report.steps == 3
    stopped = Driver(FakeScreen(), parse, ScriptedBrain(["click 1 2"]), max_turns=3)
    stopped.halted.set()
    assert not stopped.run("task").out_of_looks, "a stop is not running out of looks"
