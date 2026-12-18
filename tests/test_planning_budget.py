"""A task gets as many looks as it was given, a jump of the desktop during it is put back, and running out says so plainly."""

import threading
from types import SimpleNamespace

from wingsuit.planning import OUT_OF_LOOKS, PlannerWork


class Brain:
    def __init__(self, lines):
        self.lines_ = list(lines)
        self.sent = []

    def lines(self, text, *jpegs):
        self.sent.append(text)
        yield from self.lines_

    def interrupt(self):
        pass

    def close(self):
        pass


class Engine:
    size = (100, 100)

    def frame(self):
        return SimpleNamespace(jpeg=lambda: b"")

    def window(self):
        return ""

    def replaced(self, since):
        return []

    def catch_up(self, cancel=None, *, expecting=False):
        return None

    def flow(self, step, seen, cancel=None):
        return SimpleNamespace(ok=True, changed=True, note="", ms=0.0, waited_ms=0.0, read_ms=0.0)


def work(answer):
    controls = SimpleNamespace(window=None, say=lambda text: None, ask=lambda question: "yes", press=lambda b: None)
    return PlannerWork(screen=Engine(), make_brain=lambda: Brain(answer), controls=controls, on_step=lambda line: None)


def run(planner, task, **keywords):
    done, finished = [], threading.Event()
    planner.start(task, lambda result: (done.append(result), finished.set()), **keywords)
    assert finished.wait(5)
    return done[0]


def test_a_task_that_never_says_done_ends_with_a_plain_line_not_a_count():
    result = run(work(["click 1 2"]), "make it pretty", looks=4)
    assert result == OUT_OF_LOOKS.format(looks=4, steps=4)
    assert "stopped after" not in result.lower()


def test_a_task_that_says_done_keeps_its_own_words():
    assert run(work(["click 1 2", "done Drew a flower on slide 2."]), "draw a flower") == "Drew a flower on slide 2."
