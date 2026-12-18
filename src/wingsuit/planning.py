"""Run screen work for the live conductor: the planner on words the rules cannot read, started before they settle.

A planner is kept warm in the background, so a task never waits for one to start. `prepare` sends it the screen and
the words while the user may still be speaking, and keeps the lines it answers. `start` with the same words runs them
at once; other words drop that answer, and the planner that gave it, and start a warm one. Each task gets its own
driver and its own stop, so stopping one task never blocks the next.
"""

import threading
from collections.abc import Callable, Iterator

from wingsuit.anchor import Anchor
from wingsuit.controls import Controls, Hands
from wingsuit.driver import Brain, Driver, Screen
from wingsuit.keys import asks_to_move
from wingsuit.steps import parse

__all__ = ["Held", "PlannerWork"]

OUT_OF_LOOKS = "I used all {looks} looks on this without being sure it was finished; {steps} steps ran. Tell me what to change."
"""What a task that spent every look it was given says, in place of a bare count."""


class Held:
    """A planner whose first answer began before its task was certain; the driver gets the lines it already has.

    The driver's first message is matched on its first line, the task: the window title that follows it may have
    changed since, as a page finishes loading.
    """

    def __init__(self, brain: Brain, *, message: str, jpeg: bytes) -> None:
        self.brain, self.message = brain, message
        self.task = message.split("\n", 1)[0]
        """The first line of the message, which names the task."""
        self._lines: list[str] = []
        self._finished = False
        self._error: Exception | None = None
        self._used = False
        self._changed = threading.Condition()
        threading.Thread(target=self._pull, args=(message, jpeg), name="planner-early", daemon=True).start()

    def lines(self, text: str, *jpegs: bytes) -> Iterator[str]:
        """Yield the held answer when `text` is the task it was started on, and ask the planner anew otherwise."""
        if self._used or text.split("\n", 1)[0] != self.task:
            yield from self.brain.lines(text, *jpegs)
            return
        self._used = True
        index = 0
        while True:
            with self._changed:
                self._changed.wait_for(lambda seen=index: seen < len(self._lines) or self._finished)
                if index >= len(self._lines):
                    break
                line = self._lines[index]
            index += 1
            yield line
        if self._error:
            raise self._error

    def interrupt(self) -> None:
        """Stop the answer; the held lines end where it stopped."""
        self.brain.interrupt()

    def close(self) -> None:
        """Wait for the planner's answer to end, then close it."""
        with self._changed:
            self._changed.wait_for(lambda: self._finished, timeout=10)
        self.brain.close()

    def _pull(self, message: str, jpeg: bytes) -> None:
        try:
            for line in self.brain.lines(message, jpeg):
                with self._changed:
                    self._lines.append(line)
                    self._changed.notify_all()
        except Exception as error:  # noqa: BLE001 - the driver raises it when it reads the held answer
            self._error = error
        finally:
            with self._changed:
                self._finished = True
                self._changed.notify_all()


class PlannerWork:
    """Screen tasks, one at a time, each on a fresh warm planner with its own stop."""

    def __init__(
        self,
        *,
        screen: Screen,
        make_brain: Callable[[], Brain],
        controls: Controls,
        on_step: Callable[[str], None],
        max_turns: int = 15,
        context: Callable[[], str] = lambda: "",
        watch: Callable[..., None] = lambda event, **fields: None,
        anchor: Callable[[], Anchor | None] = lambda: None,
    ) -> None:
        """Plan on `screen` with planners from `make_brain`; `controls` asks before anything that sends or buys.

        `context` returns a line the planner gets below each task, such as where the mouse pointer rests. `watch`
        gets each driver's events, such as each step's result and time, for the record and the terminal view. `anchor`
        makes the anchor that keeps a task on the workspace and the window it started on, or None for none.
        """
        self._screen, self._make_brain, self._controls, self._watch = screen, make_brain, controls, watch
        self._context, self._make_anchor = context, anchor
        self._on_step, self._max_turns = on_step, max_turns
        self._spare: Brain | None = None
        self._spare_ready = threading.Event()
        self._held: Held | None = None
        self._driver: Driver | None = None
        self._hands: Hands | None = None
        self._thread: threading.Thread | None = None
        self._warm()

    @property
    def busy(self) -> bool:
        """A task is running."""
        return self._thread is not None and self._thread.is_alive()

    @property
    def asking(self) -> bool:
        """A task waits for the user's yes or no."""
        return bool(self.busy and getattr(self._controls.window, "asking", False))

    @property
    def question(self) -> str:
        """The question the running task waits on, or ''."""
        return getattr(self._controls.window, "question", "") if self.asking else ""

    def prepare(self, task: str) -> None:
        """Start a warm planner on `task` and the screen now, and hold its answer."""
        self.drop()
        window = self._screen.window()
        lines = [f"Task: {task}", self._context(), window]
        message = "\n".join(line for line in lines if line)
        self._held = Held(self._take_brain(), message=message, jpeg=self._screen.frame().jpeg())

    def drop(self) -> None:
        """Throw away a held answer and its planner."""
        held, self._held = self._held, None
        if held:
            held.interrupt()
            threading.Thread(target=held.close, name="planner-drop", daemon=True).start()

    def start(self, task: str, on_done: Callable[[str], None], *, looks: int | None = None) -> None:
        """Run `task`, with the held answer when it was prepared for these words; `on_done` gets the result.

        The planner may look at the screen `looks` times, by default as many as this work allows.
        """
        if self._held and self._held.task == f"Task: {task}":
            brain, self._held = self._held, None
        else:
            self.drop()
            brain = self._take_brain()
        anchor = None if asks_to_move(task) else self._make_anchor()
        if anchor:
            anchor.hold()
        self._hands = Hands(self._screen, task=task, anchor=anchor)
        self._driver = Driver(
            self._hands,
            parse,
            brain,
            tell=self._controls.say,
            max_turns=looks or self._max_turns,
            on_step=self._on_step,
            ask=self._controls.ask,
            watch=self._watch,
        )
        driver = self._driver

        note = self._context()

        def work() -> None:
            try:
                report = driver.run(f"{task}\n{note}" if note else task)
                result = report.result or f"Stopped after {report.steps} steps"
                if report.out_of_looks:
                    result = OUT_OF_LOOKS.format(looks=report.turns, steps=report.steps)
            except Exception as error:  # noqa: BLE001 - a failed task is reported, never fatal
                result = f"Failed: {error}"
            finally:
                threading.Thread(target=brain.close, name="planner-close", daemon=True).start()
            on_done(result)

        self._thread = threading.Thread(target=work, name="planner-task", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Halt the running task at once: no further input, and its planner is interrupted."""
        if self._hands:
            self._hands.halt()
        if self._driver and self.busy:
            self._driver.stop()
        self.drop()

    def steer(self, text: str) -> None:
        """Give the running task a new instruction."""
        if self._driver and self.busy:
            self._driver.steer(text)

    def answer(self, yes: bool) -> None:
        """Answer the running task's question."""
        self._controls.press("yes" if yes else "no")

    def close(self) -> None:
        """Stop the task and close the spare planner."""
        self.stop()
        self._spare_ready.wait(timeout=10)
        if self._spare:
            self._spare.close()

    def _take_brain(self) -> Brain:
        """Return the warm spare and start warming the next one."""
        self._spare_ready.wait()
        brain, self._spare = self._spare, None
        self._warm()
        if brain is None:
            raise RuntimeError("the planner did not start")
        return brain

    def _warm(self) -> None:
        self._spare_ready.clear()

        def make() -> None:
            try:
                self._spare = self._make_brain()
            except Exception:  # noqa: BLE001 - _take_brain says the planner did not start
                self._spare = None
            finally:
                self._spare_ready.set()

        threading.Thread(target=make, name="planner-warm", daemon=True).start()
