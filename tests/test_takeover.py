"""Telling the user's own mouse and keyboard from Wingsuit's, and Esc twice."""

from typing import ClassVar

import pytest

from wingsuit import takeover
from wingsuit.takeover import ACTING, CALM, GRACE, IDLE_MS, OPEN_CAP, SLACK, Marked, Takeover, Watch
from wingsuit.wire import WaylandError


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def heard() -> list[str]:
    return []


@pytest.fixture
def watch(clock, heard) -> Takeover:
    point = Takeover(
        on_pause=lambda: heard.append("pause"),
        on_resume=lambda: heard.append("resume"),
        on_escape=lambda: heard.append("escape"),
        clock=clock,
    )
    point.working = lambda: True
    return point


def send(point: Takeover, clock: Clock, *, lasting: float = 0.001) -> float:
    """Send input as Wingsuit for `lasting` seconds and return the moment it began."""
    began = clock.now
    with point.sending():
        clock.now += lasting
    return began


def test_a_report_of_activity_while_wingsuit_sends_is_its_own(watch, clock, heard):
    with watch.sending():
        clock.now += 0.0004
        watch.activity(clock.now)
    clock.now += 0.0003
    watch.activity(clock.now)
    assert not watch.taken() and heard == []


def test_a_report_outside_wingsuits_input_is_the_user_and_pauses_the_work_once(watch, clock, heard):
    send(watch, clock)
    clock.now += GRACE + 0.001
    watch.activity(clock.now)
    watch.activity(clock.now + 0.0001)
    assert watch.taken() and watch.blocked() and heard == ["pause"]


def test_input_between_two_notches_of_a_scroll_is_seen(watch, clock, heard):
    send(watch, clock)
    ended = clock.now
    watch.activity(ended + GRACE + 0.001)  # the user's event comes after our grace and before the next notch at +8 ms
    assert heard == ["pause"]


def test_the_user_is_not_announced_while_nothing_works_but_still_blocks_the_next_step(watch, clock, heard):
    watch.working = lambda: False
    clock.now += ACTING + 1
    watch.activity(clock.now)
    assert heard == [] and watch.taken()
    assert watch.blocked() and heard == ["pause"]


def test_the_work_goes_on_after_the_calm_period_and_that_is_said_once(watch, clock, heard):
    watch.activity(clock.now)
    watch.idled(clock.now + 0.002)
    clock.now += CALM - 0.1
    watch.poll(clock.now)
    assert watch.taken() and "resume" not in heard
    clock.now += 0.2
    watch.poll(clock.now)
    watch.poll(clock.now + 0.01)
    assert not watch.taken() and heard == ["pause", "resume"]


def test_a_seat_that_stays_busy_after_wingsuit_stopped_is_the_user_and_keeps_the_pause_going(watch, clock, heard):
    send(watch, clock)
    watch.activity(clock.now)
    watch.poll(clock.now + 0.001)
    assert not watch.taken()
    clock.now += GRACE + IDLE_MS / 1000 + SLACK + 0.001
    watch.poll(clock.now)
    assert watch.taken() and heard == ["pause"]
    clock.now += CALM - 0.1
    watch.poll(clock.now)  # still busy: the user goes on, so the pause does too
    clock.now += 0.2
    watch.poll(clock.now)
    assert watch.taken() and heard == ["pause"]


def test_a_seat_that_goes_idle_after_wingsuits_input_is_not_blamed(watch, clock, heard):
    send(watch, clock)
    watch.activity(clock.now)
    watch.idled(clock.now + 0.002)
    clock.now += 1.0
    watch.poll(clock.now)
    assert not watch.taken() and heard == []


def test_the_poll_leaves_a_seat_alone_while_wingsuit_is_still_sending(watch, clock, heard):
    with watch.sending():
        watch.activity(clock.now)
        clock.now += OPEN_CAP / 2
        watch.poll(clock.now)
    assert not watch.taken() and heard == []


def test_a_window_the_compositor_never_closed_stops_counting_as_wingsuits_after_a_while(watch, clock, heard):
    window = watch.begin()
    clock.now += OPEN_CAP + 0.05
    watch.activity(clock.now)
    assert watch.taken() and heard == ["pause"]
    watch.end(window)


def test_escape_twice_within_a_second_stops_and_once_does_not(watch, clock, heard):
    watch.escape(clock.now)
    assert heard == []
    clock.now += 0.4
    watch.escape(clock.now)
    assert heard == ["escape"]
    clock.now += 0.1
    watch.escape(clock.now)
    assert heard == ["escape"]  # the count starts again


def test_two_presses_more_than_a_second_apart_do_not_stop(watch, clock, heard):
    watch.escape(clock.now)
    clock.now += 1.2
    watch.escape(clock.now)
    assert heard == []


def test_escape_that_wingsuit_sends_itself_does_not_count(watch, clock, heard):
    with watch.sending():
        watch.escape(clock.now)
    clock.now += 0.01
    watch.escape(clock.now)
    assert heard == []


def test_escape_does_nothing_when_wingsuit_is_not_at_work(watch, clock, heard):
    watch.working = lambda: False
    watch.escape(clock.now)
    clock.now += 0.2
    watch.escape(clock.now)
    assert heard == []


def test_wait_calm_returns_at_once_when_nothing_happened_and_waits_otherwise(watch, clock):
    assert watch.wait_calm() is False
    watch.activity(clock.now)
    watch.idled(clock.now + 0.002)
    ticks = []

    def halted() -> bool:
        ticks.append(1)
        clock.now += 0.5
        return False

    assert watch.wait_calm(halted) is True and len(ticks) >= 3


def test_wait_calm_gives_up_when_the_run_was_stopped(watch, clock):
    watch.activity(clock.now)
    assert watch.wait_calm(lambda: True) is False
    assert watch.taken()


class FakeDevice:
    position = (3, 4)

    def __init__(self, point: Takeover) -> None:
        self.point, self.during = point, []

    def move(self, to, *, size) -> str:
        self.during.append(any(window[1] == float("inf") for window in self.point._windows))
        return "moved"

    def check_text(self, text) -> str:
        self.during.append(any(window[1] == float("inf") for window in self.point._windows))
        return "checked"


def test_a_marked_device_tells_the_watch_when_it_sends_and_otherwise_is_the_device(watch):
    device = FakeDevice(watch)
    marked = watch.mark(device)
    assert isinstance(marked, Marked)
    assert marked.move((1, 2), size=(10, 10)) == "moved" and marked.position == (3, 4)
    assert marked.check_text("x") == "checked"
    assert device.during == [True, False]


class SyncingConnection:
    """A connection that keeps each sync request and answers it when the test says the compositor has handled it."""

    def __init__(self) -> None:
        self.waiting = []

    def create(self, target, opcode, before=b"", *, handler=None, **keywords) -> int:
        self.waiting.append((target, opcode, handler))
        return 9

    def answer(self) -> None:
        _, _, handler = self.waiting.pop(0)
        handler(0, b"")


def test_a_window_stays_open_until_the_compositor_has_handled_what_was_sent(watch, clock, heard):
    connection = SyncingConnection()
    marked = watch.mark(FakeDevice(watch), connection)
    marked.move((1, 2), size=(10, 10))
    assert connection.waiting[0][:2] == (1, 0), "a wl_display.sync, whose done closes the window"
    clock.now += 0.04  # the compositor is slow, as when a menu opens
    watch.activity(clock.now)
    assert not watch.taken(), "the report belongs to the input still being handled"
    connection.answer()
    clock.now += GRACE + 0.001
    watch.activity(clock.now)
    assert watch.taken() and heard == ["pause"]


class FakeConnection:
    """A Wayland connection that offers some globals and records what is asked of it."""

    offers: ClassVar[dict[str, int]] = {"ext_idle_notifier_v1": 2, "wl_seat": 9}
    last: ClassVar["FakeConnection | None"] = None

    def __init__(self, display=None) -> None:
        self.created, self.closed, self.handler = [], False, None
        FakeConnection.last = self

    def version(self, interface: str) -> int:
        return self.offers.get(interface, 0)

    def bind(self, interface: str, version: int, **keywords) -> int:
        return {"wl_seat": 5, "ext_idle_notifier_v1": 6}[interface]

    def create(self, target, opcode, before=b"", *, after=b"", handler=None, **keywords) -> int:
        self.created.append((target, opcode, after))
        self.handler = handler
        return 7

    def roundtrip(self, timeout: float = 5.0) -> None:
        pass

    def close(self) -> None:
        self.closed = True


class FakeHyprland:
    answer = "ok"
    requests: ClassVar[list[str]] = []
    events = None

    def __init__(self, directory=None, *, on_event=None) -> None:
        FakeHyprland.events = on_event
        self.closed = False

    def request(self, text: str) -> str:
        FakeHyprland.requests.append(text)
        return self.answer

    def close_connection(self) -> None:
        self.closed = True


@pytest.fixture
def fakes(monkeypatch):
    FakeHyprland.requests, FakeHyprland.answer = [], "ok"
    FakeConnection.offers = {"ext_idle_notifier_v1": 2, "wl_seat": 9}
    monkeypatch.setattr(takeover, "Connection", FakeConnection)
    monkeypatch.setattr(takeover, "Hyprland", FakeHyprland)
    monkeypatch.setattr(takeover, "find_socket_directory", lambda display=None: "/nowhere")


def test_the_watch_asks_for_input_only_idleness_and_hears_escape_through_hyprland(fakes):
    watch = Watch(Takeover(), display=None)
    try:
        (target, opcode, _after) = FakeConnection.last.created[0]
        assert (target, opcode) == (6, 2)
        assert watch.escape and watch.notes == []
        assert "hl.on" in FakeHyprland.requests[0] and "wingsuit-esc" in FakeHyprland.requests[0]
    finally:
        watch.close()
    assert FakeConnection.last.closed and "wingsuit_esc:remove" in FakeHyprland.requests[-1]


def test_a_seat_that_offers_only_the_first_version_is_asked_the_older_way(fakes):
    FakeConnection.offers["ext_idle_notifier_v1"] = 1
    watch = Watch(Takeover(), display=None)
    watch.close()
    assert FakeConnection.last.created[0][1] == 1


def test_reports_from_the_compositor_reach_the_takeover(fakes):
    point = Takeover(on_escape=lambda: None)
    point.working = lambda: True
    watch = Watch(point, display=None)
    try:
        FakeConnection.last.handler(1, b"")  # resumed, with nobody sending: the user
        assert point.taken()
        FakeConnection.last.handler(0, b"")  # idled
        FakeHyprland.events("custom", "wingsuit-esc")
        FakeHyprland.events("custom", "something else")
        assert len(point._escapes) == 1
    finally:
        watch.close()


def test_a_desktop_that_cannot_say_when_the_seat_has_input_is_refused_with_a_reason(fakes):
    FakeConnection.offers = {"wl_seat": 9}
    with pytest.raises(WaylandError, match="ext-idle-notify"):
        Watch(Takeover(), display=None)
    assert FakeConnection.last.closed


def test_a_hyprland_that_refuses_the_listener_leaves_the_rest_watching_and_says_so(fakes):
    FakeHyprland.answer = "unknown request"
    watch = Watch(Takeover(), display=None)
    try:
        assert not watch.escape and "Esc twice does not work here" in watch.notes[0]
    finally:
        watch.close()


def test_a_desktop_that_is_not_hyprland_still_watches_input(fakes, monkeypatch):
    def refuse(display=None):
        raise WaylandError("not Hyprland")

    monkeypatch.setattr(takeover, "find_socket_directory", refuse)
    watch = Watch(Takeover(), display=None)
    try:
        assert not watch.escape and "not Hyprland" in watch.notes[0]
    finally:
        watch.close()
