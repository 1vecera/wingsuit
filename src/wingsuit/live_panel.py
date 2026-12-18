"""Decide what the panel of `wingsuit live` shows from moment to moment, so that it is there only while something
happens.

Nothing shows while it waits. His words bring the panel up at once and stay while he speaks; once they are acted on,
the panel shows what runs in one line with Stop, then a short result that goes away on its own. A question stays
until it is answered, and Stop stays while anything runs, also while he speaks again. The conductor's `doing` answers
his words, so the words give way to it; the planner's `show` only tells how the work goes, so words he speaks
meanwhile stay.
"""

import threading
import time
from collections.abc import Callable
from typing import Protocol

from wingsuit.panel import View

__all__ = ["LivePanel", "result_hold"]

WORDS_HOLD = 6.0
"""Seconds his words stay after they last changed when nothing comes of them, such as words Scribe took back."""
RESULT_HOLD, STOPPED_HOLD, WORD_HOLD, LONGEST_HOLD = 2.0, 2.0, 0.25, 6.0
"""Seconds a result stays, more after a stop or failure, more for each word past the first four, and the longest."""


class _Window(Protocol):
    def show_view(self, view: View) -> None: ...
    def close(self) -> None: ...


class LivePanel:
    """The panel of `wingsuit live`, or only the state the planner asks about when there is no panel."""

    def __init__(self, window: _Window | None, *, clock: Callable[[], float] = time.monotonic) -> None:
        """Show on `window`, or nowhere, and take the time from `clock`; a thread takes the panel down when it is due."""
        self.window = window
        self.asking = False
        """A question waits for a yes or no."""
        self.question = ""
        """The question that waits, or the last one asked."""
        self._goes_on = False
        """The question is a countdown that silence answers with yes."""
        self._clock = clock
        self._words, self._words_at = "", 0.0
        self._work, self._running = "", False
        self._result, self._result_kind, self._result_at = "", "done", 0.0
        self._deadline = self._timeout = 0.0
        self._shown = View()
        self._closed = False
        self._changed = threading.Condition()
        if window:
            threading.Thread(target=self._follow_time, name="panel-time", daemon=True).start()

    def heard(self, text: str) -> None:
        """Show what the user was heard saying so far, at once."""
        with self._changed:
            self._words, self._words_at = text, self._clock()
            self._render()

    def doing(self, text: str, tone: str = "working") -> None:
        """Answer his words with what runs now, `working`, or how it ended, `done` or `stopped`.

        An empty text with the `listening` tone clears the panel for new words.
        """
        with self._changed:
            self._words = ""
            if tone == "listening":
                self._result = ""
            else:
                self.asking = False
                self._take(text, tone)
            self._render()

    def show(self, text: str, tone: str = "working") -> None:
        """Show how the planner's work goes, which answers any question; the controls' hook."""
        with self._changed:
            self.asking = False
            self._take(text, tone)
            self._render()

    def ask(self, question: str, deadline: float, *, goes_on: bool = False) -> None:
        """Show a question with Yes and No until it is answered; the controls' hook. A spoken yes or no answers it too.

        `goes_on` says that the question is a countdown that silence answers with yes, as in bypass mode.
        """
        with self._changed:
            self.asking, self.question, self._goes_on = True, question, goes_on
            self._deadline, self._timeout = deadline, max(1.0, deadline - self._clock())
            self._render()

    def view(self, now: float) -> View:
        """Return what the panel shows at `now`: a question, his words, what runs, a recent result, or nothing."""
        if self.asking:
            return View(
                kind="asking", text=self.question, stop=True, deadline=self._deadline, timeout=self._timeout,
                goes_on=self._goes_on,
            )
        if self._words and now - self._words_at < WORDS_HOLD:
            return View(kind="hearing", text=self._words, stop=self._running)
        if self._running:
            return View(kind="working", text=self._work, stop=True)
        if self._result and now - self._result_at < result_hold(self._result, self._result_kind):
            return View(kind=self._result_kind, text=self._result)
        return View()

    def close(self) -> None:
        """Take the panel off the screen."""
        with self._changed:
            self._closed = True
            self._changed.notify_all()
        if self.window:
            self.window.close()

    def _take(self, text: str, tone: str) -> None:
        """Note what runs, or how it ended and when; any tone but done or stopped means work runs."""
        if tone in ("done", "stopped"):
            self._running, self._work = False, ""
            self._result, self._result_kind, self._result_at = text, tone, self._clock()
        else:
            self._running, self._work = True, text

    def _render(self) -> None:
        """Show the view of now when it changed, and wake the thread to the next moment it changes by itself."""
        view = self.view(self._clock())
        if view != self._shown:
            self._shown = view
            if self.window:
                self.window.show_view(view)
        self._changed.notify_all()

    def _follow_time(self) -> None:
        """Take his words down and let a result go when their time is up."""
        with self._changed:
            while not self._closed:
                self._changed.wait(timeout=self._until_due(self._clock()))
                if not self._closed:
                    self._render()

    def _until_due(self, now: float) -> float | None:
        """Return the seconds until the view changes by itself, or None when only news can change it."""
        dues = []
        if self._words:
            dues.append(self._words_at + WORDS_HOLD)
        if self._result:
            dues.append(self._result_at + result_hold(self._result, self._result_kind))
        later = [due - now for due in dues if due > now]
        return min(later) + 0.01 if later else None


def result_hold(text: str, kind: str) -> float:
    """Return the seconds a result in `kind` stays: long enough to read its words at a glance, a stop a little longer."""
    extra = STOPPED_HOLD if kind == "stopped" else 0.0
    return min(LONGEST_HOLD, RESULT_HOLD + extra + WORD_HOLD * max(0, len(text.split()) - 4))
