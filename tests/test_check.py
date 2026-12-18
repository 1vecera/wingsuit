"""After done, a second model compares the screen with the task, a failed check gets one repair, then the truth."""

import time
from types import SimpleNamespace

import pytest

from wingsuit.check import EARLIER_PAGES, _read_verdict
from wingsuit.driver import Driver


class ScriptedBrain:
    """Answer each turn from a script and remember what the driver sent."""

    def __init__(self, *turns: list[str]) -> None:
        self.turns, self.sent = list(turns), []

    def lines(self, text: str, jpeg: bytes):
        self.sent.append(text)
        yield from self.turns.pop(0)

    def interrupt(self) -> None:
        pass


class ScriptedJudge:
    """Answer each check from a script, after `delay` seconds, and remember the text and pictures it got."""

    def __init__(self, *answers: str, delay: float = 0.0) -> None:
        self.answers, self.delay, self.asked = list(answers), delay, []

    def lines(self, text: str, *jpegs: bytes):
        self.asked.append((text, jpegs))
        time.sleep(self.delay)
        yield self.answers.pop(0)


class FakeScreen:
    """A screen whose final picture is `final` and that left the pages `left` during the task."""

    size = (100, 100)

    def __init__(self, left: list[bytes] = ()) -> None:
        self.acted, self.left, self.since = [], list(left), None

    def frame(self):
        return SimpleNamespace(jpeg=lambda: b"final")

    def window(self) -> str:
        return "Window in focus: “annual-meeting.odt - LibreOffice Writer”"

    def replaced(self, since: float):
        self.since = since
        return [SimpleNamespace(jpeg=lambda page=page: page) for page in self.left]

    def catch_up(self, cancel=None, *, expecting=False) -> None:
        pass

    def flow(self, step, seen, cancel=None):
        self.acted.append(step)
        return SimpleNamespace(ok=True, changed=True, note="", ms=0.0, waited_ms=0.0, read_ms=0.0)


def parse(line: str) -> str:
    if line.split()[0] not in {"click", "key", "type"}:
        raise ValueError(f"unknown command {line.split()[0]}")
    return line


def test_check_runs_after_the_steps_and_is_timed_apart_from_them():
    screen, judge = FakeScreen(), ScriptedJudge("yes", delay=0.05)
    report = Driver(screen, parse, ScriptedBrain(["type Jana", "done Booked for Jana"])).run("book Jana", judge=judge)
    assert (report.verified, report.check, report.repairs, report.result) == (True, "verified", 0, "Booked for Jana")
    assert report.seconds < 0.05 <= report.check_seconds, "the check's own time is not part of the steps' time"
    text, pictures = judge.asked[0]
    assert "Task: book Jana" in text and "The agent says: Booked for Jana" in text
    assert text.endswith("Window in focus: “annual-meeting.odt - LibreOffice Writer”"), "the title can show a save"
    assert pictures == (b"final",)


def test_failed_check_goes_back_to_the_planner_once_and_is_checked_again():
    screen, judge = FakeScreen(), ScriptedJudge('no: the name field says "Jana4"', "yes")
    brain = ScriptedBrain(["type Jana4", "done Booked"], ["key BackSpace", "done Fixed the name"])
    report = Driver(screen, parse, brain).run("book Jana", judge=judge)
    assert screen.acted == ["type Jana4", "key BackSpace"]
    assert 'the name field says "Jana4"' in brain.sent[1]
    assert (report.verified, report.check, report.repairs, report.result) == (True, "verified", 1, "Fixed the name")
    assert len(judge.asked) == 2


def test_second_failed_check_is_reported_as_a_failure():
    judge = ScriptedJudge("no: the box is off", "no: the box is still off")
    brain = ScriptedBrain(["done Ticked it"], ["done Ticked it"])
    report = Driver(FakeScreen(), parse, brain).run("tick the box", judge=judge)
    assert (report.verified, report.check, report.repairs) == (False, "the box is still off", 1)
    assert len(brain.sent) == 2, "one repair only"


def test_repair_that_never_ends_leaves_the_first_finding():
    brain = ScriptedBrain(["done Ticked it"], ["key space"], ["key space"])
    report = Driver(FakeScreen(), parse, brain, max_turns=3).run("tick the box", judge=ScriptedJudge("no: the box is off"))
    assert (report.verified, report.check, report.result) == (False, "the box is off", "stopped after 3 turns")


def test_judge_sees_the_last_pages_left_since_the_start_and_then_the_screen_now():
    pages = [f"page {i}".encode() for i in range(EARLIER_PAGES + 2)]
    screen, judge = FakeScreen(left=pages), ScriptedJudge("yes")
    before = time.monotonic()
    Driver(screen, parse, ScriptedBrain(["done ok"])).run("task", judge=judge)
    text, pictures = judge.asked[0]
    assert pictures == (*pages[-EARLIER_PAGES:], b"final")
    assert f"{EARLIER_PAGES} page(s) the agent left, then the screen now" in text
    assert before <= screen.since <= time.monotonic()


def test_no_check_without_a_judge_or_without_done():
    assert Driver(FakeScreen(), parse, ScriptedBrain(["done ok"])).run("task").verified is None
    judge = ScriptedJudge("yes")
    report = Driver(FakeScreen(), parse, ScriptedBrain(["key a"]), max_turns=1).run("task", judge=judge)
    assert (report.verified, judge.asked) == (None, [])


def test_judge_that_fails_is_reported_not_raised():
    class BrokenJudge:
        def lines(self, text, *jpegs):
            raise RuntimeError("the Claude process ended")

    report = Driver(FakeScreen(), parse, ScriptedBrain(["done ok"])).run("task", judge=BrokenJudge())
    assert (report.verified, report.check, report.result) == (None, "could not check: the Claude process ended", "ok")


@pytest.mark.parametrize(
    ("line", "verdict"),
    [
        ("yes", (True, "verified")),
        ("Yes.", (True, "verified")),
        ('no: the name field says "Jana4"', (False, 'the name field says "Jana4"')),
        ("**No** - the box is off", (False, "the box is off")),
        ("no", (False, "the check found the task not done")),
        ("nothing is wrong", (False, "the check gave no verdict: nothing is wrong")),
        ("", (False, "the check gave no verdict: no answer")),
    ],
)
def test_verdict_line(line, verdict):
    assert _read_verdict(line) == verdict
