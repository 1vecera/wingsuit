"""Act on the user's words once he has finished, by the decision model and the sound of his voice, and keep track.

Every transcript Scribe sends adds to the words of the request he is making; a pause that makes Scribe commit a
stretch never ends the request. Drafts that arrive in a silence, or that only repeat the last commit, are left out,
and nothing acts until every stretch of the request is committed. A decision model is asked about the words while he
speaks and while a silence lasts, one request at a time: again whenever the words change, and as the silence grows.
During the silence Smart Turn hears the request's audio every 0.1 s. Each answer says whether he has finished, how
his newest words relate to what came before (new, continue, correct, cancel or only a filler), whether he speaks to
the computer at all, whether he says stop and what he wants; `intent.decide` turns it, with Smart Turn's latest
answer, into what to do. Each question carries a small record of the state: what ran last and how it ended, its other
choices, what runs now, a question waiting for him, the window in focus, the pointer and the selection. Nothing is
asked while nobody speaks.

One thread owns all of this state. Speech, decision, writer and planner threads only put events on its queue.
"""

import difflib
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from wingsuit.decisions import Decided, DecisionError
from wingsuit.intent import (
    THRESHOLDS,
    Action,
    Plan,
    Question,
    Situation,
    Thresholds,
    Words,
    World,
    ask,
    complete,
    decide,
)
from wingsuit.memory import ASKED, CORRECTED, Entry, Memory
from wingsuit.speech import Heard

__all__ = ["DecisionModel", "Done", "EndOfTurn", "Live", "ScreenWork", "Trace", "ValueWriter"]

ASK_AT = (0.4, 0.8, 1.3, 2.0, 3.0, 4.5, 6.5)
"""Seconds of silence at which the same words are asked about again, once each, while the model is far from finding him
finished (its last answer below NEAR).

Between them nothing new is known: the words are the same, and each answer needs a longer silence than the one before.
A real session asked about the same words every 0.2 s of a silence, 59 of its 170 requests. After the last of these
the words are asked about every ASK_SLOWLY seconds until GIVE_UP.
"""
ASK_SLOWLY = 2.0
NEAR, ASK_NEAR = 0.8, 0.3
"""The probability of finished from which the model counts as near to acting, and the seconds of silence between two
requests about the same words then: the answer rises a little with each, and the one that crosses the level acts, so a
request that is near is asked about more often than the rest. On a real session's 12 requests that acted, with the
answers it recorded every 0.2 s, this level and step cut the repeats from 108 to 72 and moved the moment of acting from
2.00 to 2.10 s of silence; a step of 0.2 s cut 15 % and moved it by 0.01 s, a step of 0.4 s cut 44 % and moved it by 0.16 s."""
ASK_WHILE_SPEAKING = 1.0
"""Seconds between requests about changed words while his voice still sounds, when nothing may act yet.

Those requests can only stop the planner or start it early. Asking at every change of the words, 2.5 times a second,
made half of all requests for that alone; the first request once he is quiet comes at once either way.
"""
SPEAKING_BACKOFF, MOST_SPEAKING = 0.5, 3.0
"""Seconds added to ASK_WHILE_SPEAKING for each request in a row that found him plainly in the middle of a sentence, up
to MOST_SPEAKING: a minute of dictation is asked about every 3 s, not every second (30 of request 9's 42 in a real
session)."""
MIN_QUIET_GAP = 0.3
"""Seconds between two requests about changed words once he is quiet, so that an answer never starts the next at once
because a draft changed while it was on its way (52 times in a real session)."""
MEMORY_FOR_GEMINI = 700
"""Characters of the session's memory that go with each question to the decision model."""
MIN_REMEMBERED_WORDS = 4
"""Words from which something he said that nothing acted on is kept in the memory; "Mm-hmm." is not."""
OPEN_ENDED_LOOKS = 6
"""Looks at the screen an open-ended request ("make it pretty") gets, where other tasks get as many as the planner has."""
OPEN_ENDED_NOTE = (
    "(This has no clear end: make two or three clear changes within {looks} looks, then finish with done, saying what "
    "you changed.)"
)
GIVE_UP = 10.0
WORD_LAG = 0.6
"""Seconds Scribe may take to send words after they are spoken; unchanged words longer than this mean a silence."""
"""Seconds of silence after which words the model never found finished are left alone."""
RETRY_AFTER = 1.0
"""Seconds after a failed request before the model is asked again about the same words."""
PAUSE_MIN = 0.2
"""Seconds without voice that count as a pause between his words."""
CHUNK = 0.05
EARLY_STARTS = 2
"""Early starts of the planner for one request, each on other words; more cost calls for little."""
CORRECTION_WINDOW = 30.0
"""Seconds after an action ended during which "no, the other one" still refers to it.

It counts from the end of the action, and never while the planner still works on it: a "wait, but I wanted…" came 7 s
after a task that had run for 24 s, so 31 s after it began, and the model was no longer told what ran.
"""
CLOSE_WAIT = 3.0
"""Seconds an undone program's window is still awaited, to close it when it shows."""
IDLE = 0.05
"""Seconds between two looks at the timers while nothing is heard."""
TURN_EVERY = 0.1
"""Seconds between two runs of Smart Turn while a silence lasts, as its authors run it every 100 to 250 ms."""
TURN_SILENCE = 0.1
"""Seconds of silence from which Smart Turn runs."""
TURN_PAST_LATE = 1.0
"""Seconds past the thresholds' `late` after which Smart Turn no longer runs: from `late` on it changes nothing."""
DRAFT_SILENCE = 0.8
"""Seconds of silence after which a draft is left out as heard in the silence.

On the bench's 45 recordings no draft that Scribe then committed came later than 0.59 s into a silence; in a real
session the drafts "Um." and "Ten." came 1.3 and 1.9 s into one, and were never committed.
"""
KEYED = ("keys", "run")
"""Kinds of action that reach whichever program has the focus when they run, or the one a command names."""
QUIET_KINDS = ("partial", "ask", "turn")
"""Events kept in the record but not logged line by line."""


class Panel(Protocol):
    """What the conductor shows: what it heard and what it does."""

    def heard(self, text: str) -> None: ...
    def doing(self, text: str, tone: str = "working") -> None: ...


class ScreenWork(Protocol):
    """The planner for screen work: one task at a time, which can start early and be held."""

    def prepare(self, task: str) -> None: ...
    def start(self, task: str, on_done: Callable[[str], None]) -> None: ...
    def drop(self) -> None: ...
    def stop(self) -> None: ...
    def steer(self, text: str) -> None: ...

    @property
    def busy(self) -> bool: ...

    @property
    def asking(self) -> bool: ...

    def answer(self, yes: bool) -> None: ...


class EndOfTurn(Protocol):
    """A model that hears from the sound of his voice whether he has finished, as `turn.SmartTurn` on `TurnAudio`."""

    def probability(self, since: float) -> float | None:
        """Return the probability that the turn that began after `since` is over, or None without a voice since."""
        ...


class DecisionModel(Protocol):
    """A model that answers closed questions about shared text and audio, as `decisions.GeminiDecisions` does."""

    name: str

    def decide(self, content: list[dict], questions: dict[str, dict]) -> Decided: ...


class ValueWriter(Protocol):
    """A model that writes a value the decision model cannot: a search phrase, an address, text to type, a file name."""

    def write(self, words: str, kind: str, before: str = "") -> str: ...


class Recorder(Protocol):
    """Where every event of the session is kept for tuning."""

    def write(self, event: str, **fields: object) -> None: ...


@dataclass(frozen=True, kw_only=True)
class Trace:
    """One thing that happened, for the bench."""

    at: float
    segment: int
    kind: str
    """`partial`, `final`, `ask`, `decided`, `act`, `undo`, `stop`, `prepare`, `planner`, `planner-done`, `write`,
    `ignore` or `note`."""
    detail: str


@dataclass(kw_only=True)
class Done:
    """An action that ran, with what is needed to undo it."""

    action: Action
    at: float
    focused: str
    """The address of the window that had the focus before."""
    workspace: int
    known: frozenset[str]
    """The addresses of the windows open before, to find the window it opened."""
    segment: int
    undone: bool = False
    result: str = ""
    """How it ended: the planner's last report, or that it failed."""
    ended_at: float | None = None
    """When it ended, or None while the planner still works on it; the correction window counts from there."""
    entry: Entry | None = None
    """What the session memory keeps of it."""


@dataclass(kw_only=True)
class Request:
    """The words of one request so far, which may span several of Scribe's stretches, and how it was asked about."""

    number: int
    segments: dict[int, str] = field(default_factory=dict)
    """Each stretch's words that belong to this request, by Scribe's segment number."""
    pauses: dict[int, float] = field(default_factory=dict)
    """The seconds of the pause before each stretch after the first."""
    first_heard: dict[int, float] = field(default_factory=dict)
    version: int = 0
    changed_at: float = 0.0
    asked_version: int = -1
    asked_silence: float = -1.0
    asked_at: float = -1.0
    asked_light: bool = False
    asked_segments: dict[int, str] = field(default_factory=dict)
    """Each stretch's words as the question in flight holds them."""
    failed_at: float = -1.0
    prepared: str = ""
    early_starts: int = 0
    drafts: set[int] = field(default_factory=set)
    """The stretches whose words are a draft that Scribe has not committed yet."""
    held: tuple | None = None
    """An answer that would act, kept until every stretch is committed: number, version, question and answer."""
    last_answer: tuple | None = None
    """The latest answer about the current words, to decide again when Smart Turn's answer comes after it."""
    turn_from: float = 0.0
    """The moment after which this request's audio begins, for Smart Turn."""
    turn: float | None = None
    turn_voice: float | None = None
    """When the voice last sounded before Smart Turn's answer in `turn`; another moment makes that answer stale."""
    turn_asked_at: float = -1.0
    turn_heard: float | None = None
    """When the voice last sounded before the silence Smart Turn has answered about, even without a probability."""
    seen: Situation = field(default_factory=Situation)
    """The window in focus, the pointer and the selection when he began this request."""
    urgent: bool = False
    """The words changed because an answer cut some of them out, not because he spoke: ask about what is left at once."""
    reach: float = 0.0
    """How near to finished the model found him in its last full answer about the current words."""

    def words(self, silence: float) -> Words:
        """Return the words so far with the pause before each stretch."""
        ordered = sorted(self.segments)
        return Words(pieces=tuple((self.pauses.get(s, 0.0), self.segments[s]) for s in ordered), silence=silence)


class Live:
    """The conductor between the user's words and the desktop."""

    def __init__(
        self,
        *,
        world: World,
        desktop: object,
        screen: ScreenWork,
        panel: Panel,
        decisions: DecisionModel,
        writer: ValueWriter | None = None,
        recorder: Recorder | None = None,
        thresholds: Thresholds = THRESHOLDS,
        voice_at: Callable[[], float | None] = lambda: None,
        audio: Callable[[], bytes] | None = None,
        turn: EndOfTurn | None = None,
        clock: Callable[[], float] = time.monotonic,
        log: Callable[[str], None] = print,
        spawn: Callable[[Callable[[], None]], None] = lambda work: threading.Thread(target=work, daemon=True).start(),
        memory: Memory | None = None,
    ) -> None:
        """Act on `desktop`, asking `decisions` what the words mean and `writer` for values it cannot write.

        `voice_at` tells when the voice last sounded, to measure pauses and silence; `audio`, when given, returns the
        last seconds of his voice, which go to the model with his words. `turn`, when given, hears during a silence
        whether he has finished. `spawn` runs model calls off this thread. `memory` keeps what he asked and what came of
        it, for the model and the planner; one is made when none is given.
        """
        self._world, self._desktop, self._screen, self._panel = world, desktop, screen, panel
        self._decisions, self._writer, self._recorder = decisions, writer, recorder
        self._thresholds, self._voice_at_source, self._audio = thresholds, voice_at, audio
        self._clock, self._log, self._spawn = clock, log, spawn
        self.memory = memory or Memory(clock=clock)
        self._light_waits = 0
        """Requests in a row, while his voice sounded, that found him plainly in the middle of a sentence."""
        self._turn = turn
        self._turning = False
        self._turn_from = clock()
        """The moment the last request ended, after which the next one's audio begins."""
        self._last_commit = ""
        self._queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self._request: Request | None = None
        self._requests = 0
        self._consumed: dict[int, list[str]] = {}
        """Words of each stretch that belonged to requests already acted on."""
        self._asking = False
        self._failing = False
        self._voice_at: float | None = None
        self._pauses: list[tuple[float, float]] = []
        """Each pause between his words: when his voice came back, and how long it was away."""
        self._history: list[Done] = []
        self._closing: list[tuple[Done, float]] = []
        self._screen_task = ""
        self._writing: int | None = None
        """The number of the request whose value a writer is writing, or None."""
        self.trace: list[Trace] = []
        self.asked = self.tokens = 0
        """Requests to the decision model, and their input tokens, for the record."""
        self._thread: threading.Thread | None = None
        self._running = False

    # --- from other threads ---

    def hear(self, heard: Heard) -> None:
        """Take a transcript from the speech thread."""
        self._queue.put(("heard", heard))

    def stop(self) -> None:
        """Stop what runs, from the panel's button: no network, no model, at once on the conductor thread."""
        self._queue.put(("stop", None))

    def start(self) -> None:
        """Run the conductor on its own thread."""
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="wingsuit-live", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Stop the conductor thread."""
        self._running = False
        self._queue.put(("quit", None))
        if self._thread:
            self._thread.join(timeout=2)

    def _loop(self) -> None:
        while self._running:
            try:
                kind, payload = self._queue.get(timeout=IDLE)
            except queue.Empty:
                kind, payload = "", None
            try:
                if kind:
                    self._dispatch(kind, payload)
                self.tick()
            except Exception as error:  # noqa: BLE001 - one failed step must never stop listening
                self._record(-1, "note", f"failed: {type(error).__name__}: {error}", error=type(error).__name__)

    def drain(self) -> None:
        """Handle every waiting event on the calling thread, for tests that run without the conductor thread."""
        while not self._queue.empty():
            self._dispatch(*self._queue.get())

    def _dispatch(self, kind: str, payload: object) -> None:
        if kind == "heard" and isinstance(payload, Heard):
            self.handle(payload)
        elif kind == "decided" and isinstance(payload, tuple):
            self._take_decision(*payload)
        elif kind == "written" and isinstance(payload, tuple):
            self._take_value(*payload)
        elif kind == "turn" and isinstance(payload, tuple):
            self._take_turn(*payload)
        elif kind == "stop":
            self._stop_all()
            if self._request is not None:
                self._close_request(self._request, why="stop")
        elif kind == "screen-done":
            self._record(-1, "planner-done", str(payload), result=str(payload))
            self._panel.doing(str(payload), "done")
            screens = [done for done in self._history if done.action.kind == "screen"]
            if screens:
                self._end(screens[-1], str(payload))

    # --- on the conductor thread ---

    def handle(self, heard: Heard) -> None:
        """Add a new transcript to the words of the request he is making, and ask about them.

        A draft that arrives after DRAFT_SILENCE s of silence, or that starts a stretch by repeating the last commit,
        is left out; its stretch's commit still counts.
        """
        kind = "final" if heard.final else "partial"
        if heard.segment < 0:
            self._record(-1, "note", heard.text)
            return
        now = self._clock()
        self._follow_voice(now)
        tokens = heard.text.split()
        rest = _after(self._consumed.get(heard.segment, []), tokens)
        self._record(heard.segment, kind, heard.text, new=" ".join(rest))
        request = self._request
        if heard.final and heard.text:
            self._last_commit = heard.text
        if not heard.final and rest and (why := self._doubtful_draft(heard, now)):
            self._record(heard.segment, "ignore", heard.text, why=why)
            return
        if not rest and request is not None and request.segments.pop(heard.segment, None) is not None:
            request.version += 1
            request.drafts.discard(heard.segment)
            why = "Scribe took back these words" if tokens else "Scribe took back the partial words of this stretch"
            self._record(heard.segment, "ignore", heard.text, why=why)
            if not request.segments:
                self._close_request(request, why="")
            return
        if not rest:
            if heard.segment in self._consumed:
                self._record(heard.segment, "ignore", heard.text, why="words of a request already acted on")
            return
        request = self._request
        if request is None:
            self._requests += 1
            request = self._request = Request(number=self._requests, changed_at=now, turn_from=self._turn_from)
            request.seen = self._look()
            self._listening()
        if heard.segment not in request.segments:
            request.first_heard[heard.segment] = now
            earlier = [request.first_heard[s] for s in request.segments]
            if earlier:
                since = max(earlier)
                request.pauses[heard.segment] = max((length for back, length in self._pauses if back > since), default=0.0)
        (request.drafts.discard if heard.final else request.drafts.add)(heard.segment)
        text = " ".join(rest)
        if request.segments.get(heard.segment) != text:
            request.segments[heard.segment] = text
            request.version += 1
            request.reach = 0.0
            request.changed_at = now
        self._panel.heard(request.words(0).text)
        self._maybe_turn(now)
        if heard.final and request.held is not None and not request.drafts:
            held, request.held = request.held, None
            if held[1] == request.version:
                self._record(-1, "note", "the words are committed as asked about; acting on the answer kept")
                self._apply(*held)
                return
        self._maybe_ask(now)

    def _doubtful_draft(self, heard: Heard, now: float) -> str:
        """Say why a draft is left out: heard after a silence of DRAFT_SILENCE s, or repeating the last commit."""
        voice_at = self._voice_at_source()
        if voice_at is not None and now - voice_at >= DRAFT_SILENCE:
            return f"a draft heard {now - voice_at:.1f} s into a silence"
        request = self._request
        new_stretch = request is None or heard.segment not in request.segments
        if new_stretch and heard.segment not in self._consumed and _plain(heard.text) == _plain(self._last_commit):
            return "a draft that repeats the last commit"
        return ""

    def tick(self) -> None:
        """Follow his voice, ask about words in a growing silence, and close windows of undone launches."""
        now = self._clock()
        self._follow_voice(now)
        self._maybe_ask(now)
        self._maybe_turn(now)
        for done, deadline in list(self._closing):
            if self._close_opened(done) or now > deadline:
                self._closing.remove((done, deadline))

    def _follow_voice(self, now: float) -> None:
        """Note when his voice came back after a pause, and for how long it was away."""
        voice_at = self._voice_at_source()
        if voice_at is None or voice_at == self._voice_at:
            return
        if self._voice_at is not None and voice_at - CHUNK - self._voice_at >= PAUSE_MIN:
            self._pauses.append((now, voice_at - CHUNK - self._voice_at))
            del self._pauses[:-20]
        self._voice_at = voice_at

    def _silence(self, now: float, request: Request) -> float:
        """Return the seconds since his voice last sounded, or since the words last changed when that is longer.

        Noise just above the room's level can keep the voice gate open with no words coming, as a fan did in a real
        session: nothing then counted as silence and every request was dropped after GIVE_UP. Words that have
        not changed for WORD_LAG s longer than Scribe needs to send them count as silence too.
        """
        words_quiet = max(0.0, now - request.changed_at - WORD_LAG)
        voice_at = self._voice_at_source()
        if voice_at is None:
            return max(0.0, now - request.changed_at)
        quiet = now - voice_at
        return max(quiet if quiet > 2 * CHUNK else 0.0, words_quiet)

    def _maybe_ask(self, now: float) -> None:
        """Ask about the words when they changed, or when the silence has reached the next moment a decision is due.

        Changed words are asked about at once once he is quiet (MIN_QUIET_GAP s after the last request), and while his
        voice sounds every ASK_WHILE_SPEAKING s, a little more often for each sure sign that he goes on. The same words
        are asked about again only at the silences of ASK_AT, since nothing between them could change the answer.
        """
        request = self._request
        if request is None or self._asking:
            return
        if request.failed_at >= 0 and now - request.failed_at < RETRY_AFTER:
            return
        silence = self._silence(now, request)
        speaking = silence < self._thresholds.quiet
        if request.version == request.asked_version and not (request.asked_light and not speaking):
            if now - request.changed_at >= GIVE_UP:
                self._close_request(request, why=f"no new words for {GIVE_UP:.0f} s and never finished")
                return
            if silence < _next_silence(request.asked_silence, near=request.reach >= NEAR):
                return
        elif speaking and request.version != request.asked_version:
            if now - request.asked_at < min(MOST_SPEAKING, ASK_WHILE_SPEAKING + SPEAKING_BACKOFF * self._light_waits):
                return
        elif request.version != request.asked_version and not request.urgent and now - request.asked_at < MIN_QUIET_GAP:
            return
        request.urgent = False
        words = request.words(silence)
        situation = self._situation(now)
        question = ask(words, situation, self._world, audio=self._audio() if self._audio else b"", light=speaking)
        request.asked_version, request.asked_silence, request.asked_at = request.version, silence, now
        request.asked_light = speaking
        request.asked_segments = dict(request.segments)
        self._asking = True
        self.asked += 1
        self._record(-1, "ask", words.shown(), request=request.number, silence=round(silence, 2), situation=situation.__dict__)
        number, version, model = request.number, request.version, self._decisions

        def work() -> None:
            try:
                result: Decided | DecisionError = model.decide(question.content, question.questions)
            except DecisionError as error:
                result = error
            except Exception as error:  # noqa: BLE001 - told in one line; its text may hold the request's secrets
                result = DecisionError(f"the decision model failed ({type(error).__name__})")
            self._queue.put(("decided", (number, version, question, result)))

        self._spawn(work)

    def _maybe_turn(self, now: float) -> None:
        """Run Smart Turn on the request's audio every TURN_EVERY s of a silence, one run at a time, off this thread."""
        request, voice_at = self._request, self._voice_at_source()
        if self._turn is None or request is None or self._turning or voice_at is None:
            return
        silence = now - voice_at
        if silence < TURN_SILENCE or silence > self._thresholds.late + TURN_PAST_LATE:
            return
        if request.turn_voice == voice_at and now - request.turn_asked_at < TURN_EVERY:
            return
        request.turn_asked_at, request.turn_voice = now, voice_at
        self._turning = True
        number, since, model = request.number, request.turn_from, self._turn

        def work() -> None:
            started = time.perf_counter()
            try:
                p = model.probability(since)
            except Exception:  # noqa: BLE001 - without an answer the decision model decides alone
                p = None
            self._queue.put(("turn", (number, voice_at, p, (time.perf_counter() - started) * 1000)))

        self._spawn(work)

    def _take_turn(self, number: int, voice_at: float, p: float | None, ms: float) -> None:
        """Keep Smart Turn's answer for the current silence, and decide again on the latest answer of the model."""
        self._turning = False
        request = self._request
        if request is None or request.number != number or self._voice_at_source() != voice_at:
            return
        request.turn, request.turn_heard = p, voice_at
        if p is not None:
            silence = round(self._clock() - voice_at, 2)
            self._record(-1, "turn", f"{p:.2f}", request=number, p=round(p, 4), silence=silence, ms=round(ms))
        if request.last_answer is not None and request.last_answer[1] == request.version:
            self._apply(*request.last_answer)

    def _current_turn(self, request: Request) -> float | None:
        """Return Smart Turn's answer heard in the current silence, or None."""
        return request.turn if request.turn_heard == self._voice_at_source() else None

    def _look(self) -> Situation:
        """Note the window in focus, the pointer and the selection, when a request begins."""
        try:
            windows = self._desktop.windows()
        except (OSError, ValueError) as error:
            self._record(-1, "note", f"could not read the windows: {error}")
            windows = []
        focused = next((window for window in windows if window.focus_order == 0), None)
        shown = windows
        if (on_screen := getattr(self._desktop, "on_screen", None)) is not None:
            try:
                shown = on_screen(windows)
            except (OSError, ValueError, KeyError) as error:
                self._record(-1, "note", f"could not tell which windows are on the screen: {error}")
        pointer = selection = ""
        if (where := getattr(self._desktop, "pointer", None)) is not None:
            find = getattr(self._desktop, "under_pointer", None)
            try:
                point = where()
                over = find(sorted(shown, key=lambda w: w.focus_order)) if find and point else None
            except (OSError, ValueError, KeyError):
                point, over = None, None
            if point and find is None:
                # A desktop that cannot say where the pointer is in the layout: the picture's pixels stand for it.
                over = next((w for w in sorted(shown, key=lambda w: w.focus_order) if _inside(point, w.at, w.size)), None)
            if point:
                pointer = f"{_window_name(over, self._world)} at {point[0]} {point[1]}" if over else f"{point[0]} {point[1]}"
        if (selected := getattr(self._desktop, "selection", None)) is not None:
            selection = selected()
        name = _window_name(focused, self._world)
        if focused is not None and focused not in shown:
            name += " (on another workspace or screen)"
        return Situation(focused=name, pointer=pointer, selection=selection)

    def _situation(self, now: float) -> Situation:
        """Write the state record his words may refer to: what ran last and how, what runs now, and the desktop."""
        recent = self._recent(now)
        last = recent[-1] if recent else None
        question = getattr(self._screen, "question", "") if self._screen.asking else ""
        seen = self._request.seen if self._request is not None else Situation()
        return Situation(
            last=_did(last.action) if last else "",
            last_words=last.action.words if last else "",
            last_ago=now - (last.at if last.ended_at is None else last.ended_at) if last else 0.0,
            result=last.result if last else "",
            options=tuple(label for _, _, label in last.action.alternatives) if last else (),
            working=self._screen_task if self._screen.busy else "",
            question=question or ("Shall I go on?" if self._screen.asking else ""),
            focused=seen.focused,
            pointer=seen.pointer,
            selection=seen.selection,
            memory=self.memory.render(MEMORY_FOR_GEMINI),
        )

    def _recent(self, now: float) -> list[Done]:
        """Return the actions he may still correct, oldest first: those not undone that ended within CORRECTION_WINDOW,
        and screen work that has not ended."""
        return [done for done in self._history if not done.undone and self._fresh(done, now)]

    def _fresh(self, done: Done, now: float) -> bool:
        if done.ended_at is None:
            return done.action.kind == "screen" and self._screen.busy or now - done.at <= CORRECTION_WINDOW
        return now - done.ended_at <= CORRECTION_WINDOW

    def _take_decision(self, number: int, version: int, question: Question, result: Decided | DecisionError) -> None:
        """Act on the model's answer when it is about the words as they are now; a stop counts in any case."""
        self._asking = False
        request = self._request
        if isinstance(result, DecisionError):
            if request is not None and request.number == number:
                request.failed_at = self._clock()
            self._record(-1, "note", f"decision failed: {result}", error=str(result))
            if not self._failing:
                self._log(f"wingsuit: {result}; nothing runs until it answers")
                self._panel.doing("The decision model does not answer", "stopped")
            self._failing = True
            return
        self._failing = False
        self.tokens += result.tokens
        if question.light:
            midway = result.answers["finished"].yes < 0.3
            self._light_waits = self._light_waits + 1 if midway else 0
        current = request is not None and request.number == number
        if current and not question.light and version == request.version:
            request.reach = result.answers["finished"].yes
        if current and version != request.version:
            plan = decide(question, result, self._world, self._thresholds)
            if plan.step == "stop":
                self._apply(number, version, question, result)
                return
            self._record_decision(number, version, result, plan, None)
            self._record(-1, "note", "answer about older words; asking again", request=number)
            self._maybe_ask(self._clock())
            return
        if current:
            request.last_answer = (number, version, question, result)
        self._apply(number, version, question, result, fresh=True)

    def _record_decision(self, number: int, version: int, result: Decided, plan: Plan, turn: float | None) -> None:
        answers = {
            key: {"value": answer.value, "confidence": round(answer.confidence, 4), "p": _rounded(answer.probabilities)}
            for key, answer in result.answers.items()
        }
        self._record(
            -1, "decided", f"{plan.step}: {plan.why} ({result.ms:.0f} ms)", request=number, version=version, ms=round(result.ms),
            tokens=result.tokens, audio_tokens=result.audio_tokens, answers=answers, plan=plan.step, why=plan.why,
            turn=None if turn is None else round(turn, 4),
        )

    def _apply(self, number: int, version: int, question: Question, result: Decided, *, fresh: bool = False) -> None:
        """Do what an answer about the current words says, with Smart Turn's latest answer; `fresh` for a new answer.

        Nothing acts until every stretch of the request is committed: the answer is kept, and used when the commit
        leaves the words as they were. A stop counts at once.
        """
        request = self._request
        current = request is not None and request.number == number and request.version == version
        turn = self._current_turn(request) if current else None
        plan = decide(question, result, self._world, self._thresholds, turn=turn)
        if fresh or plan.step not in ("wait", "prepare"):
            self._record_decision(number, version, result, plan, turn)
        if plan.step == "stop":
            self._stop_all()
            if request is not None and request.number == number:
                self._close_request(request, why="stop", only=request.asked_segments)
                self._maybe_ask(self._clock())
            return
        if not current:
            return
        if plan.step == "wait":
            if fresh:
                self._maybe_ask(self._clock())
            return
        if plan.step == "prepare":
            self._prepare(request, plan)
            if fresh:
                self._maybe_ask(self._clock())
            return
        if request.drafts:
            request.held = (number, version, question, result)
            self._record(-1, "note", "waiting for Scribe to commit the words", request=number)
            return
        voice_at = self._voice_at_source()
        if self._turn is not None and voice_at is not None and request.turn_heard != voice_at:
            self._record(-1, "note", "waiting for Smart Turn in this silence", request=number)
            return
        request.last_answer = None
        if plan.step == "drop":
            self._drop_newest(request, why=plan.why, keep=plan.remember)
            return
        if plan.step == "restart":
            self._restart(request, why=plan.why)
            return
        if plan.step == "cancel":
            earlier = question.earlier
            self._close_request(request, why=plan.why)
            if not earlier:
                self._undo_last(replacement=None)
            return
        if plan.step == "ignore":
            if plan.remember:
                self.memory.note(request.words(0).text)
            self._close_request(request, why=plan.why)
            return
        self._close_request(request, why="", keep_prepared=plan.step == "screen" and plan.task == request.prepared)
        self._carry_out(plan, question, request.number)

    def _drop_newest(self, request: Request, *, why: str, keep: bool = False) -> None:
        """Leave out the newest stretch of a request, a filler: it starts nothing and joins no later words.

        With `keep`, the words that were left out stay in the session's memory, as he may mean them for what ran last.
        """
        newest = max(request.segments)
        text = request.segments.pop(newest)
        if keep and len(text.split()) >= MIN_REMEMBERED_WORDS:
            self.memory.note(text)
        self._consumed.setdefault(newest, []).extend(text.split())
        self._record(newest, "ignore", text, why=why, request=request.number)
        if not request.segments:
            self._close_request(request, why="")
            return
        request.version += 1
        request.urgent = True
        self._maybe_ask(self._clock())

    def _restart(self, request: Request, *, why: str) -> None:
        """Leave out every stretch but the newest, which says the whole request again."""
        newest = max(request.segments)
        for segment in [s for s in request.segments if s != newest]:
            text = request.segments.pop(segment)
            self._consumed.setdefault(segment, []).extend(text.split())
            self._record(segment, "ignore", text, why=why, request=request.number)
        request.pauses.pop(newest, None)
        request.version += 1
        request.urgent = True
        self._maybe_ask(self._clock())

    def _carry_out(self, plan: Plan, question: Question, number: int) -> None:
        """Run what the plan says: an action, screen work, a value to write, the other candidate, an undo or an answer.

        Newer words win: a value still being written for earlier words is dropped.
        """
        if self._writing is not None:
            self._record(-1, "ignore", f"the value for request {self._writing}", why="newer words were acted on first")
            self._writing = None
        if plan.step == "answer":
            self._screen.answer(plan.yes)
            self._record(-1, "act", f"answer {'yes' if plan.yes else 'no'}")
            return
        if plan.step == "other":
            self._take_other(question.words.text)
            return
        if plan.step == "undo":
            self._undo_last(replacement=None)
            return
        if plan.correction:
            self._undo_last(replacement=plan.action)
        if plan.step == "write":
            self._write(plan, question, number)
            return
        if plan.step == "screen":
            self._run_screen(
                self._with_last(plan.task) if plan.follow else plan.task,
                why=plan.why, open_ended=plan.open_ended, correction=plan.correction,
            )
            return
        if plan.action is not None:
            if plan.action.kind in KEYED and self._focus_moved(question):
                self._record(-1, "note", f"the focus moved since the question; {plan.action.label} would reach another window")
                self._run_screen(question.words.text, why="the window in focus changed before its shortcut")
                return
            self._history.append(self._execute(plan.action))

    def _focus_moved(self, question: Question) -> bool:
        """Say whether the window in focus is not the one whose shortcuts the question offered."""
        windows = self._desktop.windows()
        return next((window.address for window in windows if window.focus_order == 0), "") != question.focused

    def _with_last(self, task: str) -> str:
        """Add to a task that goes on from what ran last what that was and how it ended, for the planner."""
        state = self._situation(self._clock())
        if not state.last:
            return task
        ended = f"; it ended: {state.result.rstrip('.')}" if state.result else ""
        return f"{task} (He said this right after “{state.last_words}”, for which the assistant {state.last}{ended}.)"

    def _write(self, plan: Plan, question: Question, number: int) -> None:
        """Ask the writer for the value off this thread; without a writer the planner gets the words."""
        if self._writer is None:
            self._run_screen(question.words.text, why=f"{plan.why}; no writer")
            return
        self._writing = number
        self._panel.doing("Writing it out…")
        self._record(-1, "write", f"{plan.kind}: {question.words.text}", why=plan.why)
        writer, words = self._writer, question.words.text
        before = self._situation(self._clock()).last_words

        def work() -> None:
            try:
                value: str | Exception = writer.write(words, plan.kind, before)
            except Exception as error:  # noqa: BLE001 - a failed writer leaves the words to the planner
                value = error
            self._queue.put(("written", (number, plan, question, value)))

        self._spawn(work)

    def _take_value(self, number: int, plan: Plan, question: Question, value: str | Exception) -> None:
        """Finish a plan with the value the writer wrote, unless a stop came meanwhile."""
        if self._writing != number:
            self._record(-1, "ignore", f"written value for request {number}: {value}", why="a stop or newer words came first")
            return
        self._writing = None
        if isinstance(value, Exception) or not value.strip():
            self._run_screen(question.words.text, why=f"the writer failed: {value}")
            return
        self._record(-1, "note", f"written {plan.kind}: {value}", value=value)
        done = complete(plan, value.strip(), question, self._world)
        if done.step == "screen":
            self._run_screen(self._with_last(done.task) if done.follow else done.task, why=done.why)
        elif done.action is not None:
            self._history.append(self._execute(done.action))
        self._maybe_ask(self._clock())

    def _prepare(self, request: Request, plan: Plan) -> None:
        """Start the planner on words that sound complete, and hold its first lines until they are final."""
        task = plan.task
        if request.prepared == task or request.early_starts >= EARLY_STARTS:
            return
        request.early_starts += 1
        if request.prepared:
            self._screen.drop()
        request.prepared = task
        self._screen.prepare(self._for_planner(task, plan.open_ended))
        self._record(-1, "prepare", task)

    def _for_planner(self, task: str, open_ended: bool) -> str:
        """Add to the words what they refer to, from the session's memory, and the budget of an open-ended request."""
        notes = [self.memory.refer(task)]
        if open_ended:
            notes.append(OPEN_ENDED_NOTE.format(looks=OPEN_ENDED_LOOKS))
        return " ".join([task, *(note for note in notes if note)])

    def _run_screen(self, task: str, *, why: str, open_ended: bool = False, correction: bool = False) -> None:
        """Give the words to the planner, which sees the screen; an open-ended request gets a short budget of looks."""
        if self._screen.busy:
            self._screen.stop()
            self._record(-1, "stop", "the planner, for newer words")
            self._end_screen("stopped for newer words")
        self._screen_task = task
        self._panel.doing(f"Working: {task}")
        text = self._for_planner(task, open_ended)
        self._record(-1, "planner", text, why=why)
        done = self._remember(Action(kind="screen", target=task, label=task, words=task))
        done.entry = self.memory.begin(task, CORRECTED if correction else ASKED)
        callback = lambda result: self._queue.put(("screen-done", result))
        if open_ended:
            self._screen.start(text, callback, looks=OPEN_ENDED_LOOKS)
        else:
            self._screen.start(text, callback)
        self._history.append(done)

    def _end(self, done: Done, result: str) -> None:
        """Note how `done` ended: when, and what it came to, in the session's memory too."""
        done.result, done.ended_at = result, self._clock()
        if done.entry is not None:
            self.memory.finish(done.entry, result)

    def _end_screen(self, result: str) -> None:
        """End the screen work that still runs, as stopped, so that it is neither fresh for ever nor left unsaid."""
        for done in reversed(self._history):
            if done.action.kind == "screen" and done.ended_at is None:
                self._end(done, result)
                return

    def _close_request(
        self, request: Request, *, why: str, keep_prepared: bool = False, only: dict[int, str] | None = None
    ) -> None:
        """End the request: its words are spent, and later words of the same stretches start a new one.

        With `only`, just those words are spent, and words heard after them stay for a new request.
        """
        spent = request.segments if only is None else only
        for segment, text in spent.items():
            self._consumed.setdefault(segment, []).extend(text.split())
        if request.prepared and not keep_prepared:
            self._screen.drop()
            self._record(-1, "note", f"dropped the early plan for “{request.prepared}”")
        if why:
            self._record(-1, "ignore", request.words(0).text, why=why, request=request.number)
            if why != "stop":
                self._listening()
        self._request = None
        self._turn_from = self._clock()
        later = {s: " ".join(_after(self._consumed.get(s, []), text.split())) for s, text in request.segments.items()}
        later = {s: text for s, text in later.items() if text}
        if only is not None and later:
            self._requests += 1
            self._request = Request(number=self._requests, segments=later, changed_at=self._clock(), version=1)
            self._record(-1, "note", f"words after the stop start a new request: {' '.join(later.values())}")

    def _listening(self) -> None:
        """Clear the panel for new words, unless a question there waits for his yes or no."""
        if not self._screen.asking:
            self._panel.doing("", "listening")

    def _execute(self, action: Action) -> Done:
        """Run one direct action and remember how to undo it."""
        done = self._remember(action)
        done.entry = self.memory.begin(action.words or action.label)
        if self._screen.busy:
            self._screen.stop()
            self._record(-1, "stop", "the planner, for newer words")
            self._end_screen("stopped for newer words")
        kind, target = action.kind, action.target
        try:
            if kind == "launch":
                self._desktop.launch(target)
            elif kind == "focus":
                self._desktop.focus(target)
            elif kind in ("url", "search", "file"):
                self._desktop.open(target)
            elif kind == "workspace":
                self._desktop.show_workspace(int(target))
            elif kind == "scroll":
                self._desktop.scroll(target, action.amount)
            elif kind == "type":
                self._desktop.type(target)
            elif kind == "keys":
                self._desktop.key(target)
            elif kind == "run":
                self._desktop.run(target)
        except Exception as error:  # noqa: BLE001 - a failed action is shown, never fatal
            self._record(-1, "note", f"{action.label} failed: {error}")
            self._panel.doing(f"{action.label} failed", "stopped")
            self._end(done, f"{action.label} failed: {error}")
            return done
        self._end(done, f"{action.label}.")
        done.result = "done"
        self._record(-1, "act", f"{kind} {action.label}", target=target)
        self._panel.doing(action.label, "done")
        return done

    def _remember(self, action: Action) -> Done:
        windows = self._desktop.windows()
        focused = next((window.address for window in windows if window.focus_order == 0), "")
        return Done(
            action=action,
            at=self._clock(),
            focused=focused,
            workspace=self._desktop.workspace(),
            known=frozenset(window.address for window in windows),
            segment=-1,
        )

    def _undo_last(self, *, replacement: Action | None) -> None:
        """Undo the newest action that ran for earlier words, if it is recent."""
        recent = self._recent(self._clock())
        if recent:
            self._undo(recent[-1], replacement=replacement)
        else:
            self._record(-1, "note", "nothing recent to take back")

    def _take_other(self, words: str) -> None:
        """Replace the newest recent action with its next candidate, or steer the planner when it was screen work."""
        recent = [d for d in self._history if self._fresh(d, self._clock())]
        if not recent:
            self._panel.doing("Nothing to change", "stopped")
            self._record(-1, "note", "nothing recent to change")
            return
        last = recent[-1]
        if last.action.kind == "screen" and self._screen.busy:
            self._screen.steer(words)
            self._record(-1, "act", f"steer the planner: {words}")
            return
        if last.action.kind == "screen":
            self._run_screen(f"{last.action.target} {words}", why="the other one, after the task had finished")
            return
        other = last.action.other()
        if other is None:
            # "No, the browser" after a switch to the only terminal: take it back and let the planner find what he means.
            self._undo(last, replacement=None)
            self._run_screen(
                f"{words} (He said this right after “{last.action.words}”, which ran as “{last.action.label}” and "
                f"{'could not be taken back' if last.action.kind in KEYED else 'was taken back'}.)",
                why=f"no other candidate for {last.action.label}",
            )
            return
        self._undo(last, replacement=other)
        self._history.append(self._execute(other))

    def _undo(self, done: Done, *, replacement: Action | None) -> None:
        """Take back one action as far as it can be: refocus, close what it opened, scroll back, or stop the planner.

        A focus that another focus replaces needs no undo of its own.
        """
        if done.undone:
            return
        done.undone = True
        kind = done.action.kind
        if kind == "focus" and replacement is not None and replacement.kind == "focus":
            pass
        elif kind in ("focus", "workspace") and done.focused:
            self._desktop.focus(done.focused)
        elif kind == "workspace":
            self._desktop.show_workspace(done.workspace)
        elif kind in ("launch", "url", "search", "file") and not self._close_opened(done):
            self._closing.append((done, done.at + CLOSE_WAIT))
        elif kind == "scroll":
            opposite = {"up": "down", "down": "up", "top": "bottom", "bottom": "top"}[done.action.target]
            self._desktop.scroll(opposite, done.action.amount)
        elif kind == "screen":
            self._screen.stop()
        self._record(-1, "undo", done.action.label)

    def _close_opened(self, done: Done) -> bool:
        """Close the windows that opened after `done`, of its program for a launch; say whether any was found."""
        kind = done.action.kind
        apps = self._world.apps
        app = apps.all.get(done.action.target) if kind == "launch" else None
        app = self._desktop.web_app() if kind in ("url", "search") else app
        opened = [
            window
            for window in self._desktop.windows()
            if window.address not in done.known and (app is None or apps.of_window(window) is app)
        ]
        for window in opened:
            self._desktop.close(window.address)
        return bool(opened)

    def _stop_all(self) -> None:
        self._screen.stop()
        self._writing = None
        self._record(-1, "stop", "everything")
        self._panel.doing("Stopped", "stopped")

    def _record(self, segment: int, kind: str, detail: str, **fields: object) -> None:
        """Keep one entry of the trace, write it to the session's record and log it."""
        entry = Trace(at=self._clock(), segment=segment, kind=kind, detail=detail)
        self.trace.append(entry)
        if self._recorder is not None:
            self._recorder.write(kind, segment=segment, detail=detail, **fields)
        if kind not in QUIET_KINDS:
            self._log(f"{kind:12} {detail}")


def _next_silence(asked: float, *, near: bool) -> float:
    """Return the silence at which the same words are next asked about, after one asked at `asked` seconds of it.

    The next of ASK_AT, or ASK_NEAR s later when the model found him `near` to finished.
    """
    if near:
        return asked + ASK_NEAR
    return next((moment for moment in ASK_AT if moment > asked + 0.05), asked + ASK_SLOWLY)


def _after(consumed: list[str], tokens: list[str]) -> list[str]:
    """Return the words of a transcript that come after the words an earlier request already took from its stretch.

    Scribe may revise a stretch it already sent, so the words are lined up by their letters rather than counted.
    """
    if not consumed:
        return tokens
    plain = lambda words: [word.strip(".,!?;:“”\"'").lower() for word in words]
    matcher = difflib.SequenceMatcher(a=plain(consumed), b=plain(tokens), autojunk=False)
    opcodes = matcher.get_opcodes()
    if not any(tag == "equal" for tag, *_ in opcodes):
        # Scribe rewrote the whole stretch, as when the drafts "Um. Ten." became "Multiply everything by two.".
        return tokens
    taken = 0
    for tag, start, _, _, end in opcodes:
        if tag != "insert" or start < len(consumed):
            taken = end
    return tokens[taken:]


def _plain(text: str) -> str:
    """Return words without case and punctuation, to compare two transcripts."""
    return " ".join(word.strip(".,!?;:“”\"'-").lower() for word in text.split())


def _inside(point: tuple[int, int], at: tuple[int, int], size: tuple[int, int]) -> bool:
    return at[0] <= point[0] < at[0] + size[0] and at[1] <= point[1] < at[1] + size[1]


def _window_name(window: object, world: World) -> str:
    """Name a window by its program and title, as the decision model reads it."""
    if window is None:
        return ""
    app = world.apps.of_window(window)
    title = window.title if len(window.title) <= 70 else window.title[:69] + "…"
    program = app.name if app else window.app
    return f"{program}: {title}" if title else program


def _did(action: Action) -> str:
    """Say in a few words what an action did, for the model's picture of what ran last."""
    return {
        "launch": f"started a program: {action.label}",
        "focus": f"brought a window to the front: {action.label}",
        "url": f"opened {action.label.removeprefix('Open ')}",
        "search": f"searched: {action.label}",
        "file": f"opened a file: {action.label}",
        "scroll": action.label.lower(),
        "workspace": f"went to {action.label.lower()}",
        "type": f"typed {action.label.removeprefix('Type ')}",
        "keys": f"pressed a shortcut: {action.label}",
        "run": f"ran a command: {action.label}",
        "screen": f"started working on: {action.label}",
    }.get(action.kind, action.label)


def _rounded(probabilities: dict[str, float]) -> dict[str, float]:
    """Keep the probabilities worth reading: every one of a short list, the ones above 1 % of a long one."""
    shown = probabilities if len(probabilities) <= 12 else {k: p for k, p in probabilities.items() if p >= 0.01}
    return {key: round(p, 4) for key, p in shown.items()}
