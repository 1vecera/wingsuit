"""Let a person follow a running task, answer its questions and stop it, in wingsuit's window and in the terminal."""

import os
import queue
import select
import termios
import threading
import time
from collections.abc import Callable
from dataclasses import replace
from typing import Protocol, TextIO

from wingsuit.anchor import Anchor
from wingsuit.driver import Outcome, Picture, Screen
from wingsuit.engine import Result
from wingsuit.keys import refusal
from wingsuit.permissions import BYPASS_ANSWER, COUNTDOWN_ANSWER
from wingsuit.steps import QUOTES

__all__ = ["Controls", "Hands", "describe"]

POLL = 0.05
"""Seconds between two looks at the terminal while a question waits for its answer."""
YES_WORDS = {"y", "yes", "a", "ano"}
VERBS = {"click": "Click", "double": "Double-click", "triple": "Triple-click", "right": "Right-click", "move": "Move"}
TYPED_SHOWN = 40
"""Characters of typed text shown in a step's description."""
STOPPED = "the user pressed Stop"
PAUSED = "Paused: you are using the mouse or keyboard. It goes on once you have been still for {calm:g} s; Stop, Ctrl-C or Esc twice ends it."
RESUMED = "Going on"


class Panel(Protocol):
    """What the controls need from the window."""

    def show(self, text: str, tone: str = "working") -> None: ...
    def ask(self, question: str, deadline: float, *, goes_on: bool = False) -> None: ...


class Hands:
    """The engine as the driver sees it: no input once Stop is pressed, and a record of how fast the input halted.

    It also keeps the task inside the window it works in: a key combination that belongs to the desktop is refused
    unless `task` asks for it, and when a step moved the desktop, an `anchor` puts it back and the step's note says so.
    """

    def __init__(
        self,
        engine: Screen,
        clock: Callable[[], float] = time.monotonic,
        *,
        task: str = "",
        anchor: Anchor | None = None,
    ) -> None:
        self._engine, self._clock, self._task, self._anchor = engine, clock, task, anchor
        self._lock = threading.Lock()
        self._busy = False
        self.stopped_at: float | None = None
        self.halted_at: float | None = None
        """When the last step that was running at Stop had returned."""

    @property
    def size(self) -> tuple[int, int]:
        """Width and height of the screen in pixels."""
        return self._engine.size

    def frame(self) -> Picture:
        """Return the newest screen, once the user has been still for a while if he took the desktop over."""
        if takeover := getattr(self._engine, "takeover", None):
            takeover.wait_calm(lambda: self.stopped_at is not None)
        if self._anchor:
            self._anchor.check()
        return self._engine.frame()

    def catch_up(self, cancel: threading.Event | None = None, *, expecting: bool = False) -> object:
        """Wait until the screen has settled after the last step."""
        return self._engine.catch_up(cancel, expecting=expecting)

    def __getattr__(self, name: str) -> object:
        """Pass any other engine method, such as one a newer driver needs, straight through."""
        return getattr(self._engine, name)

    def flow(self, step: object, seen: Picture, cancel: threading.Event | None = None) -> Outcome:
        """Run one step through the engine, or refuse it once Stop has been pressed or a key leaves the window."""
        with self._lock:
            if self.stopped_at is not None:
                return Result(ok=False, changed=False, region=None, ms=0.0, note=STOPPED)
            self._busy = True
        try:
            verb = getattr(step, "verb", "")
            if verb == "key" and (note := refusal(step.text, self._task)):
                return Result(ok=False, changed=False, region=None, ms=0.0, note=note)
            # Keys and typed text go to the window in focus: when the focus has left the work, it is given back first.
            moved = self._anchor.check() if self._anchor and verb in ("key", "type") else ""
            outcome = self._engine.flow(step, seen, cancel)
            if self._anchor and outcome.ok and verb != "wait":
                moved = self._anchor.check() or moved
            if moved and outcome.ok:
                return replace(outcome, note=f"{outcome.note}; {moved}" if outcome.note else moved)
            return outcome
        finally:
            with self._lock:
                self._busy = False
                if self.stopped_at is not None and self.halted_at is None:
                    self.halted_at = self._clock()

    def halt(self) -> None:
        """Refuse every later step, from any thread, and note when the running one, if any, ends."""
        with self._lock:
            if self.stopped_at is None:
                self.stopped_at = self._clock()
                if not self._busy:
                    self.halted_at = self.stopped_at

    @property
    def halt_ms(self) -> float | None:
        """Milliseconds from Stop until no step was running any more, or None before that."""
        if self.stopped_at is None or self.halted_at is None:
            return None
        return (self.halted_at - self.stopped_at) * 1000


class Controls:
    """The status, questions and Stop of one run, in the terminal and, once `window` is set, in the window too.

    The driver calls `show`, `say` and `ask` on its own thread. The window's buttons call `press` and Ctrl-C calls
    `stop` from other threads; `on_stop` then halts the driver. In `bypass` mode nothing is asked: a question is
    answered yes at once, unless Stop came first.
    """

    def __init__(
        self,
        *,
        out: TextIO | None,
        answers: int | None,
        timeout: float,
        clock: Callable[[], float] = time.monotonic,
        mode: str = "auto",
        countdown: float = 0.0,
        calm: float = 1.5,
        watch: Callable[..., None] = lambda event, **fields: None,
    ) -> None:
        """Print to `out`, or nowhere, and read typed answers from the file descriptor `answers`, or from nowhere.

        `timeout` is how many seconds a question waits before it counts as No. `mode` is `auto` or `bypass`; in
        bypass, `countdown` seconds before anything the planner marks with a confirm, in which Stop or No ends it,
        and none when 0. `calm` is the seconds of stillness that end a pause, for what the pause says.
        `watch` gets each event with its fields, such as `step` with the line, for the terminal view; it must not block.
        """
        self.window: Panel | None = None
        self.on_stop: Callable[[], None] = lambda: None
        self.stopped_by = ""
        self.finished: str | None = None
        """What the planner said when it finished, or None while it has not."""
        self.mode, self.watch, self.countdown, self._calm = mode, watch, countdown, calm
        self._asking = False
        self._out, self._answers, self._timeout, self._clock = out, answers, timeout, clock
        self._pressed: queue.Queue[str] = queue.Queue()
        self._typed = b""
        self._stopping = threading.Lock()
        self._started = clock()

    def start(self) -> None:
        """Count the times printed from now."""
        self._started = self._clock()

    def show(self, line: str) -> None:
        """Show the line about to run in a few words; the driver's `on_step` hook."""
        word, _, rest = line.partition(" ")
        if word == "done":
            self.finished = rest or "done"
            self.watch("done", result=self.finished)
            self._show_in_window(f"Done: {rest}" if rest else "Done", tone="done")
        elif word not in ("say", "confirm"):
            text = describe(line)
            self.watch("step", line=line, text=text)
            self.print(text)
            self._show_in_window(text)

    def say(self, text: str) -> None:
        """Pass on a message from the planner; the driver's `tell` hook."""
        self.watch("say", text=text)
        self.print(f"Says: {text}")
        self._show_in_window(text)

    def ask(self, question: str) -> str:
        """Ask for a yes or no and return it; the driver's `ask` hook.

        The answer comes from the window's buttons or a line typed in the terminal. Without one before the timeout,
        with nobody able to answer, or after Stop, it is no. In bypass mode it is yes at once, unless Stop came first.
        """
        if self.mode == "bypass" and not self.countdown:
            answer = f"no ({STOPPED})" if self.stopped_by else BYPASS_ANSWER
            self.watch("confirm", question=question, asked=False, answer=answer)
            self.print(f"Not asked, bypass mode: {question}")
            self._show_in_window(f"Not asked: {question}")
            return answer
        counting = self.mode == "bypass"
        wait = self.countdown if counting else self._timeout
        deadline = self._clock() + wait
        self._forget_old_answers()
        self._asking = True
        try:
            if self.window:
                if counting:
                    self.window.ask(question, deadline, goes_on=True)
                else:
                    self.window.ask(question, deadline)
            where = "type y or n, or press Yes or No in the window" if self.window else "type y or n"
            self.watch("confirm", question=question, asked=True, timeout=wait, countdown=counting)
            if counting:
                self.print(f"Going on in {wait:g} s unless you press Stop or No, or type n: {question}")
            else:
                self.print(f"Confirm: {question} ({where}; no answer in {self._timeout:g} s counts as No)")
            answer = self._wait_for_answer(deadline, silence=COUNTDOWN_ANSWER if counting else "")
        finally:
            self._asking = False
        self.watch("answer", answer=answer)
        self.print(f"Answer: {answer}")
        self._show_in_window("Going on" if answer.startswith("yes") else "Not doing that", tone="working")
        return answer

    def paused(self) -> None:
        """Say in one line that the user's mouse or keyboard has paused the work; the takeover watch's hook.

        While a question or countdown shows, his hand on the mouse is how he answers it, so nothing is said then.
        """
        if self._asking:
            return
        text = PAUSED.format(calm=self._calm)
        self.watch("paused", text=text)
        self.print(text)
        self._show_in_window("Paused: you are using the mouse or keyboard")

    def resumed(self) -> None:
        """Say that the work goes on, as the user has been still; the takeover watch's hook."""
        if self._asking or self.stopped_by:
            return
        self.watch("resumed")
        self.print(RESUMED)
        self._show_in_window(RESUMED)

    def press(self, button: str) -> None:
        """Take a press of `stop`, `yes` or `no` in the window, on the window's thread."""
        if button == "stop":
            self.stop("Stop")
        else:
            self._pressed.put(button)

    def stop(self, source: str) -> None:
        """Halt the run from any thread; only the first call counts. `source` names what the user pressed."""
        with self._stopping:
            if self.stopped_by:
                return
            self.stopped_by = source
        self.on_stop()
        self.watch("stop", source=source)
        self.print(f"{source} pressed: no more input")
        self._show_in_window("Stopped", tone="stopped")

    def print(self, text: str) -> None:
        """Print `text` with the seconds since `start`, unless there is nowhere to print it."""
        if self._out is not None:
            print(f"{self._clock() - self._started:6.2f} s  {text}", file=self._out, flush=True)

    def _show_in_window(self, text: str, tone: str = "working") -> None:
        if self.window:
            self.window.show(text, tone)

    def _forget_old_answers(self) -> None:
        """Drop presses and terminal typing from before the question, so that none answers it by accident."""
        while not self._pressed.empty():
            self._pressed.get_nowait()
        self._typed = b""
        if self._answers is not None and os.isatty(self._answers):
            termios.tcflush(self._answers, termios.TCIFLUSH)

    def _wait_for_answer(self, deadline: float, silence: str = "") -> str:
        """Return the answer pressed or typed, or `silence` when none comes before `deadline`, else No."""
        while not self.stopped_by:
            remaining = deadline - self._clock()
            if remaining <= 0:
                return silence or f"no (no answer within {self._timeout:g} s)"
            if self.window is None and self._answers is None:
                return "no (nobody can answer here)"
            try:
                return self._pressed.get(timeout=min(remaining, POLL))
            except queue.Empty:
                pass
            if typed := self._read_typed():
                return typed
        return f"no ({STOPPED})"

    def _read_typed(self) -> str:
        """Return the answer in a complete line typed so far, or an empty string; the end of input stops the reading."""
        if self._answers is None or not select.select([self._answers], [], [], 0)[0]:
            return ""
        chunk = os.read(self._answers, 1024)
        if not chunk:
            self._answers = None
            return ""
        self._typed += chunk
        if b"\n" not in self._typed:
            return ""
        line, _, self._typed = self._typed.partition(b"\n")
        return "yes" if line.decode(errors="replace").strip().lower() in YES_WORDS else "no"


def describe(line: str) -> str:
    """Say in a few words what one step line does, for a person watching."""
    word, _, rest = line.partition(" ")
    numbers = rest.replace(",", " ").split()
    if word in VERBS and rest.strip()[:1] in QUOTES:
        return f"{VERBS[word]} “{rest.strip()[1:-1].strip()}”"
    if word in VERBS and len(numbers) == 2:
        return f"{VERBS[word]} at {numbers[0]}, {numbers[1]}"
    if word == "drag" and len(numbers) == 4:
        return f"Drag from {numbers[0]}, {numbers[1]} to {numbers[2]}, {numbers[3]}"
    if word == "scroll" and len(numbers) >= 3:
        return f"Scroll {numbers[2]}"
    if word == "scan":
        return "Scroll through the list"
    if word == "back" and len(numbers) == 1:
        return f"Scroll back to picture {numbers[0]}"
    if word == "type":
        text = rest.replace("\\n", " ⏎ ").strip()
        return f"Type “{text if len(text) <= TYPED_SHOWN else text[: TYPED_SHOWN - 1] + '…'}”"
    if word == "key":
        return f"Press {rest}"
    if word == "wait":
        return f"Wait {rest} ms" if rest.isdigit() else "Wait for the screen"
    if word == "look":
        return "Look at the screen"
    return f"Not a step, so ignored: {line}"
