"""Keep the work where he is working: notice when a step moved the desktop away, and put it back.

An application that asks for attention, a link that opens in a window on another workspace or a program that starts
there can bring another workspace, screen or window forward in the middle of a task, and with Hyprland's
`focus_on_activate` it does so by itself. The planner then clicks into a screen that is no longer the one it saw. After
each step the anchor compares what the working screen shows and which window has the focus with what it held, and puts
back what moved, unless he did the moving: a pause of the takeover watch makes his place the new one.
"""

import time
from collections.abc import Callable
from typing import Protocol

from wingsuit.hyprland import AppWindow, Place

__all__ = ["Anchor"]


class Where(Protocol):
    """What the anchor needs from the desktop."""

    def place(self) -> Place: ...
    def windows(self) -> list[AppWindow]: ...
    def focus(self, address: str) -> None: ...
    def show_workspace(self, number: int) -> None: ...


class Anchor:
    """The workspace on the working screen and the window in focus, held while a task runs."""

    def __init__(
        self,
        desktop: Where,
        *,
        user_since: Callable[[float], bool] = lambda moment: False,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Hold his place on `desktop`; `user_since` says whether he used the mouse or keyboard since a `clock` moment."""
        self._desktop, self._user_since, self._clock = desktop, user_since, clock
        self._held: Place | None = None
        self._held_at = 0.0

    def hold(self) -> None:
        """Take what is shown now as his place."""
        self._held_at = self._clock()
        self._held = self._desktop.place()

    def check(self) -> str:
        """Put back what moved since the last hold, and say what it was in a sentence for the planner; '' when nothing.

        Whatever he did himself becomes the place to keep, so his own switch is never undone.
        """
        now = self._desktop.place()
        held = self._held
        if held is None or self._user_since(self._held_at):
            self.hold()
            return ""
        notes = []
        moved = now.workspace != held.workspace
        if moved:
            self._desktop.show_workspace(held.workspace)
            notes.append(f"workspace {now.workspace} came forward on this screen")
        away = now.focused_workspace != held.focused_workspace
        if held.focused and (moved or away) and any(window.address == held.focused for window in self._desktop.windows()):
            self._desktop.focus(held.focused)
            if away:
                notes.append("the focus went to a window on another workspace")
        if not notes:
            self.hold()
            return ""
        return f"the desktop moved ({' and '.join(notes)}); it was put back, so the screen is the one you saw"
