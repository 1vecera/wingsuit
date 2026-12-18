"""Notice when the user takes the desktop over, and stop on Esc twice.

Wingsuit sends its input through virtual devices, and the compositor treats them like any others. It tells when input
that Wingsuit did not send arrives in two ways, neither of which reads `/dev/input` or needs the `input` group:

- ext-idle-notify-v1, the protocol that idle daemons use. A notification with a very short timeout says `resumed` the
  moment the seat sees any input (pointer motion, buttons, wheel, keys) and `idled` a few milliseconds after the last.
  Wingsuit knows the milliseconds in which it sends, so a `resumed` outside them, or a seat that stays busy after the
  last of them, is the user. It cannot say which device or which key.
- A small Lua listener that Hyprland runs for key events and that only says `wingsuit-esc` on its event socket when
  Escape goes down. Esc twice within a second stops everything. Only Hyprland offers this; elsewhere Stop and Ctrl-C
  remain.

The watch only decides; the engine asks `blocked` before each step and between the pieces of a long text, and the
controls say that it paused.
"""

import contextlib
import math
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator

from wingsuit.hyprland import Hyprland, find_socket_directory
from wingsuit.wire import DISPLAY_ID, Connection, WaylandError, pack_uints

__all__ = ["CALM", "Marked", "Takeover", "Watch", "start"]

CALM = 1.5
"""Seconds without input from the user before work goes on."""
GRACE, EARLY = 0.003, 0.0005
"""Seconds after the compositor has handled Wingsuit's own input, and before it is sent, in which a report of activity
is still ours. A window of own input stays open until the compositor says it has handled the request, however long that
takes, so the grace only covers the watch's thread being late to read a report; it stays well below the 8 ms between
two notches of a scroll, so that the user's input between them still shows."""
OPEN_CAP = 0.25
"""Seconds after which a window of own input counts as closed even though the compositor never said so."""
IDLE_MS = 1
"""The seat counts as idle after this many milliseconds without input."""
SLACK = 0.015
"""Seconds beyond the idle timeout before a seat that stays busy is blamed on the user."""
TICK = 0.01
"""Seconds between two looks of the watch's thread at a seat that stays busy, and at the end of a pause."""
ACTING = 15.0
"""Seconds after its last input in which Wingsuit counts as at work, so that the user's input pauses it."""
ESCAPES, ESCAPE_WITHIN = 2, 1.0
"""Presses of Escape, within this many seconds, that stop everything."""
LISTENER = """
if wingsuit_esc then wingsuit_esc:remove() end
wingsuit_esc = hl.on("input.keyboard.key", function(code, _, state)
  if code == 9 and state == 1 then hl.dispatch(hl.dsp.event("wingsuit-esc")) end
end)
"""
"""Lua for Hyprland: say `wingsuit-esc` on its event socket when Escape (key code 9) goes down; nothing else leaves."""
REMOVE_LISTENER = "if wingsuit_esc then wingsuit_esc:remove() wingsuit_esc = nil end"
SENDS = ("move", "press", "scroll", "type")
"""The methods of the virtual devices that send input."""


class Takeover:
    """Tell the user's input from Wingsuit's own, and keep Wingsuit out of the way for as long as he is busy.

    `sending` marks the moments in which Wingsuit sends. The watch's threads call `activity`, `idled`, `escape` and
    `poll`; everything else asks `blocked` or `taken`, from any thread.
    """

    def __init__(
        self,
        *,
        on_pause: Callable[[], None] = lambda: None,
        on_resume: Callable[[], None] = lambda: None,
        on_escape: Callable[[], None] = lambda: None,
        clock: Callable[[], float] = time.monotonic,
        calm: float = CALM,
    ) -> None:
        """`on_pause` hears the first input of the user while Wingsuit works, `on_resume` the end of his pause and
        `on_escape` the second press of Escape; they run on the watch's threads and must not block."""
        self.on_pause, self.on_resume, self.on_escape = on_pause, on_resume, on_escape
        self.working: Callable[[], bool] = lambda: False
        """Whether a task is running, for the times between two of its inputs; recent input counts without it."""
        self._clock, self._calm = clock, calm
        self._lock = threading.RLock()
        self._windows: deque[list[float]] = deque(maxlen=64)
        """When Wingsuit sent input, as start and end; the end is infinite while it sends."""
        self._busy = False
        """The seat has reported input and not yet been idle."""
        self._user_at: float | None = None
        self._announced = False
        self._escapes: deque[float] = deque(maxlen=ESCAPES)

    def begin(self) -> list[float]:
        """Open a window in which input that Wingsuit sends is its own, and return it for `end`."""
        window = [self._clock(), math.inf]
        with self._lock:
            self._windows.append(window)
        return window

    def end(self, window: list[float]) -> None:
        """Close a window of own input."""
        with self._lock:
            window[1] = min(window[1], self._clock())

    @contextlib.contextmanager
    def sending(self) -> Iterator[None]:
        """Mark input that Wingsuit sends inside the block as its own."""
        window = self.begin()
        try:
            yield
        finally:
            self.end(window)

    def now(self) -> float:
        """Return the watch's clock, the one that `activity`, `idled` and `escape` take their moments from."""
        return self._clock()

    def mark(self, device: object, connection: Connection | None = None) -> "Marked":
        """Return `device`, a virtual pointer or keyboard, with each of its sends marked as Wingsuit's own.

        With the `connection` it sends on, each window stays open until the compositor has handled the request.
        """
        return Marked(device, self, connection)

    def activity(self, at: float) -> None:
        """Take the seat's report of input at `at`: Wingsuit's own when it was sending then, else the user's."""
        with self._lock:
            self._busy = True
            own = self._is_own(at)
        if not own:
            self._user(at)

    def idled(self, at: float) -> None:
        """Take the seat's report that it has been idle since a moment ago."""
        with self._lock:
            self._busy = False

    def escape(self, at: float) -> None:
        """Take a press of Escape at `at`; the second within a second, not Wingsuit's own, ends the run."""
        with self._lock:
            if self._is_own(at, grace=ESCAPE_WITHIN / 10):
                return
            self._escapes.append(at)
            twice = len(self._escapes) == ESCAPES and at - self._escapes[0] <= ESCAPE_WITHIN and self._acting(at)
            if twice:
                self._escapes.clear()
        if twice:
            self.on_escape()

    def poll(self, now: float | None = None) -> None:
        """Blame the user for a seat that stays busy longer than Wingsuit's own input explains, and end a pause."""
        now = self._clock() if now is None else now
        with self._lock:
            sending = any(end == math.inf for _, end in self._spans(now))
            explained = max((end for _, end in self._spans(now) if end != math.inf), default=-math.inf)
            explained += GRACE + IDLE_MS / 1000 + SLACK
            busy = self._busy and not sending and now > explained
            over = (
                not busy and self._announced and self._user_at is not None and now - self._user_at >= self._calm
            )
            if over:
                self._announced = False
        if busy:
            self._user(now)
        if over:
            self.on_resume()

    def taken(self, now: float | None = None) -> bool:
        """Say whether the user has used the mouse or keyboard within the calm period."""
        now = self._clock() if now is None else now
        with self._lock:
            return self._user_at is not None and now - self._user_at < self._calm

    def user_since(self, moment: float) -> bool:
        """Say whether the user has used the mouse or keyboard since `moment`, on this watch's clock."""
        with self._lock:
            return self._user_at is not None and self._user_at >= moment

    def blocked(self) -> bool:
        """Say whether Wingsuit must not send now, and announce the pause when this is the first to find out."""
        if not self.taken():
            return False
        self._announce()
        return True

    def wait_calm(self, halted: Callable[[], bool] = lambda: False) -> bool:
        """Wait until the user has been still for the calm period, or `halted`; return whether it had to wait."""
        waited = False
        while self.blocked() and not halted():
            waited = True
            time.sleep(TICK)
        return waited

    def _user(self, at: float) -> None:
        with self._lock:
            self._user_at = at
            acting = self._acting(at)
        if acting:
            self._announce()

    def _acting(self, at: float) -> bool:
        """Say whether Wingsuit is at work at `at`: a task runs, or it sent input a moment ago."""
        return self.working() or any(end == math.inf or at - end <= ACTING for _, end in self._spans(at))

    def _announce(self) -> None:
        with self._lock:
            first = not self._announced
            self._announced = True
        if first:
            self.on_pause()

    def _is_own(self, at: float, grace: float = GRACE) -> bool:
        return any(start - EARLY <= at <= end + grace for start, end in self._spans(at))

    def _spans(self, now: float) -> list[tuple[float, float]]:
        """Return the windows as start and end, a window that stayed open for `OPEN_CAP` s closed at that."""
        return [(start, end if now - start < OPEN_CAP else min(end, start + OPEN_CAP)) for start, end in self._windows]


class Marked:
    """A virtual pointer or keyboard that tells the takeover watch each time it sends, and otherwise is that device."""

    def __init__(self, device: object, takeover: Takeover, connection: Connection | None = None) -> None:
        self._device, self._takeover, self._connection = device, takeover, connection

    def __getattr__(self, name: str) -> object:
        attribute = getattr(self._device, name)
        if name not in SENDS:
            return attribute

        def marked(*arguments: object, **keywords: object) -> object:
            window = self._takeover.begin()
            try:
                return attribute(*arguments, **keywords)
            finally:
                self._close_when_handled(window)

        return marked

    def _close_when_handled(self, window: list[float]) -> None:
        """Close `window` when the compositor says it has handled what was sent, without waiting for it here."""
        if self._connection is None:
            self._takeover.end(window)
            return
        try:
            self._connection.create(DISPLAY_ID, 0, handler=lambda opcode, body: self._takeover.end(window))
        except WaylandError:
            self._takeover.end(window)


class Watch:
    """The threads and connections that feed a takeover: the seat's idle reports, Escape, and the poll."""

    def __init__(self, takeover: Takeover, *, display: str | None) -> None:
        """Start watching `display`, or else this session's; raise WaylandError when the seat cannot report idleness.

        What cannot be watched, such as Escape on a desktop that is not Hyprland, is left in `notes`.
        """
        self.takeover, self.notes, self.escape = takeover, [], False
        """What cannot be watched, and whether Escape twice can be."""
        self._closing = threading.Event()
        self._connection = Connection(display)
        try:
            self._listen()
        except BaseException:
            self._connection.close()
            raise
        self._hyprland: Hyprland | None = None
        self._watch_escape(display)
        threading.Thread(target=self._poll, name="wingsuit-takeover", daemon=True).start()

    def close(self) -> None:
        """Stop the threads, give back Hyprland's listener and close the connections."""
        self._closing.set()
        if self._hyprland:
            with contextlib.suppress(OSError, WaylandError):
                self._hyprland.request(f"eval {REMOVE_LISTENER}")
            self._hyprland.close_connection()
        self._connection.close()

    def _listen(self) -> None:
        connection = self._connection
        version = connection.version("ext_idle_notifier_v1")
        if not version:
            raise WaylandError("this desktop does not say when the seat has input (no ext-idle-notify-v1)")
        seat = connection.bind("wl_seat", 1)
        notifier = connection.bind("ext_idle_notifier_v1", 2)
        opcode = 2 if version >= 2 else 1  # version 2 asks for input only: an idle inhibitor, such as a video, hides none
        connection.create(notifier, opcode, pack_uints(), after=pack_uints(IDLE_MS, seat), handler=self._handle_idle)
        connection.roundtrip()

    def _handle_idle(self, opcode: int, body: bytes) -> None:
        now = self.takeover.now()
        if opcode == 0:
            self.takeover.idled(now)
        else:
            self.takeover.activity(now)

    def _watch_escape(self, display: str | None) -> None:
        try:
            hyprland = Hyprland(find_socket_directory(display=display), on_event=self._handle_event)
            answer = hyprland.request(f"eval {LISTENER}").strip()
        except (OSError, ValueError, WaylandError) as error:
            self.notes.append(f"Esc twice does not work here, only Stop and Ctrl-C ({error})")
            return
        if answer != "ok":
            hyprland.close_connection()
            self.notes.append(f"Esc twice does not work here, only Stop and Ctrl-C (Hyprland said: {answer[:80]})")
            return
        self._hyprland, self.escape = hyprland, True

    def _handle_event(self, name: str, data: str) -> None:
        if name == "custom" and data.strip() == "wingsuit-esc":
            self.takeover.escape(self.takeover.now())

    def _poll(self) -> None:
        while not self._closing.wait(TICK):
            self.takeover.poll()


def start(
    display: str | None,
    *,
    on_pause: Callable[[], None],
    on_resume: Callable[[], None],
    on_escape: Callable[[], None],
) -> Watch:
    """Start watching for the user's input on `display`, or else this session's, and return the running watch.

    Raise WaylandError, with what to say, on a desktop that cannot tell when the seat has input.
    """
    return Watch(Takeover(on_pause=on_pause, on_resume=on_resume, on_escape=on_escape), display=display)
