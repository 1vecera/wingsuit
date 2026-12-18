"""A planner started before the words settled hands its answer to the driver only for the same words."""

import threading

from wingsuit.planning import Held


class SlowBrain:
    """Answers line by line, each line once `release` lets it go."""

    def __init__(self, *lines: str) -> None:
        self.answers, self.sent, self.release, self.closed = list(lines), [], threading.Semaphore(0), False

    def lines(self, text: str, *jpegs: bytes):
        self.sent.append(text)
        for line in self.answers:
            self.release.acquire()
            yield line

    def interrupt(self) -> None:
        pass

    def close(self) -> None:
        self.closed = True


def test_the_held_answer_goes_to_the_driver_for_the_same_message_as_it_arrives():
    brain = SlowBrain("click 1 2", "done ok")
    held = Held(brain, message="Task: click it\nIn focus: a page", jpeg=b"")
    brain.release.release()
    lines = held.lines("Task: click it\nIn focus: the page, loaded", b"")
    assert next(lines) == "click 1 2"
    brain.release.release()
    assert list(lines) == ["done ok"]
    assert brain.sent == ["Task: click it\nIn focus: a page"], "the planner was asked once, before the words settled"


def test_another_message_asks_the_planner_anew():
    brain = SlowBrain("look")
    held = Held(brain, message="Task: click it", jpeg=b"")
    brain.release.release()
    brain.release.release()
    assert list(held.lines("What ran: ...", b"")) == ["look"]
    held.close()
    assert brain.sent == ["Task: click it", "What ran: ..."] and brain.closed
