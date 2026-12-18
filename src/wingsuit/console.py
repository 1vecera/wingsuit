"""Show what wingsuit hears, decides and does as it happens, in a calm view in the terminal that an audience can follow.

Each request gets lines that stay: its words, what Gemini Decision 2 answered with the probabilities that decided it,
where it went and why (straight to Hyprland, to a model that writes the value, or to the planner on the screen), each
step with its time, the result and its check. Below them a live block of three or four lines redraws: the words as
they arrive, the latest answer while he speaks, the step that runs now, and a footer with what the decisions cost.

Events come from any thread through `Console.write`, which only appends to a bounded queue and never waits, so the
view adds nothing to the work. One drawing thread folds them into the `Story` at most ten times a second; a burst
that overflows the queue loses its oldest events, and the footer counts them.
"""

import collections
import io
import shutil
import statistics
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TextIO

from wingsuit.controls import describe
from wingsuit.decisions import PRICE_PER_TOKEN
from wingsuit.latency import Tracker
from wingsuit.permissions import NOTICES

__all__ = ["Console", "Story", "Tee", "join_line", "planner_name"]

Segment = tuple[str, str]
"""Some text and its ANSI style, such as `1;34` for bold blue, or an empty style."""
Line = list[Segment]
RATE = 10.0
"""Most frames a second; each frame takes the events that came since the last."""
CAPACITY = 4096
"""Events the queue holds before it drops the oldest."""
WIDTH = 112
"""The most columns the view uses, so that the times at the right stay near the words they belong to."""
SPARKS = "▁▂▃▄▅▆▇█"
DIM, BOLD, RED, GREEN, YELLOW, BLUE, MAGENTA, CYAN = "2", "1", "31", "32", "33", "34", "35", "36"
TARGETS = {
    "open program": "program",
    "switch window": "window",
    "open site": "site",
    "search": "search_site",
    "workspace": "workspace",
    "scroll": "scroll",
}
"""The answer that names the target of each kind of request."""
OWN_WORDS = ("open address", "type", "open file", "search")
"""Kinds whose value may be his own words, as the `verbatim` answer says."""
QUIET_NOTES = ("answer about older words",)
"""Notes too frequent to show; they count in the footer."""


@dataclass(kw_only=True)
class _Request:
    """One request as the view knows it."""

    number: int
    words: str = ""
    asked_at: float = 0.0
    voice_ended: float | None = None
    finished: list[float] = field(default_factory=list)
    """The probability that he had finished, in each answer about this request."""
    answers: dict = field(default_factory=dict)
    ms: int = 0
    prepared_at: float | None = None
    shown: bool = False


class Story:
    """What the view shows, built from the session's events: the lines that stay and the state of the live block."""

    def __init__(self, *, command: str = "live", planner: str = "the planner", mode: str = "auto") -> None:
        """Tell a session of `command`, `live`, `task` or `replay`, planned by `planner`, in `mode`."""
        self.command, self.planner, self.mode = command, planner, mode
        self.lines: list[Line] = []
        """Lines that stay, waiting to be printed above the live block."""
        self.requests: dict[int, _Request] = {}
        self.current: int | None = None
        """The request whose words he is saying, until it is acted on or dropped."""
        self.resolved: int | None = None
        """The request whose route and steps are being told."""
        self.hearing, self.silence = "", 0.0
        self.asks = self.tokens = self.stale = 0
        self.state, self.question = "listening", ""
        self.step, self.step_at, self.work_at, self.look_at = "", 0.0, 0.0, 0.0
        self.steps = self.looks = 0
        self.asked_at, self.timeout, self.counting = 0.0, 0.0, False
        self._look: tuple[int, float] | None = None
        self._spaced = False
        """A look whose line waits for its first answer line, to say how long the planner took."""
        self.now = 0.0
        self.tracker = Tracker()
        self.waits: list[float] = []
        """For each request so far, the seconds from the end of his speech to its first visible action."""

    def apply(self, event: str, t: float, fields: dict) -> None:
        """Fold one event at `t` seconds into the story."""
        self.now = max(self.now, t)
        if sample := self.tracker.feed(event, t, fields):
            self.waits.append(sample.seconds)
        handler = getattr(self, "_on_" + event.replace("-", "_"), None)
        if handler is not None:
            handler(t, fields)

    def take_lines(self) -> list[Line]:
        """Return the lines that stay since the last call, and forget them."""
        lines, self.lines = self.lines, []
        return lines

    def live(self, *, now: float, fps: float, dropped: int, width: int = 100) -> list[Line]:
        """Return the live block at `now`, under a rule `width` wide: what runs or what he says, the latest answer
        while he speaks, and the footer with what the decisions cost and what the view dropped."""
        block: list[Line] = [[("─" * width, DIM)]]
        block.append(self._live_state(now, width=width))
        request = self.requests.get(self.current) if self.current is not None else None
        if request and request.answers and self.state == "listening":
            block.append([("    ", ""), *self._decision(request), ("  silence ", DIM), (f"{self.silence:.1f} s", "")])
        footer: Line = [("  ", "")]
        if self.mode == "bypass":
            footer += [(" BYPASS ", "1;7;31"), ("  ", "")]
        if self.command == "task":
            footer += [(f"{self.steps} steps · {self.looks} looks", DIM)]
        else:
            footer += [(f"Gemini {self.asks} asks · {self.tokens:,} tokens · ${self.tokens * PRICE_PER_TOKEN:.4f}", DIM)]
        if self.waits:
            footer += [(f"   median {statistics.median(self.waits):.2f} s to first action ({len(self.waits)})", DIM)]
        footer += [(f"   view {fps:.0f} fps · {dropped} dropped", DIM)]
        block.append(footer)
        return block

    # --- one handler per event ---

    def _on_session(self, t: float, fields: dict) -> None:
        self.command = fields.get("command", self.command)
        self.planner, self.mode = fields.get("planner", self.planner), fields.get("mode", self.mode)
        title = {"live": "wingsuit live", "task": "wingsuit", "replay": "wingsuit replay"}[self.command]
        notice = fields.get("notice") or NOTICES.get(self.mode, "")
        badge: Line = [(" BYPASS ", "1;7;31"), ("  ", "")] if self.mode == "bypass" else []
        self.lines.append([(" " + title, BOLD), ("   ", ""), *badge, (notice, RED if self.mode == "bypass" else DIM)])
        if task := fields.get("task"):
            self.lines.append([("  task ", DIM), (f"“{task}”", BOLD)])
        about = [f"planner {self.planner}"]
        if self.command != "task":
            about.append("decisions Gemini Decision 2")
        if record := fields.get("record"):
            about.append(f"record {record}")
        if audio := fields.get("audio"):
            about.append(f"audio {audio}")
        self.lines.append([("  " + " · ".join(about), DIM)])
        self._space()

    def _on_partial(self, t: float, fields: dict) -> None:
        self.hearing = fields.get("detail", "")

    _on_final = _on_partial

    def _on_ask(self, t: float, fields: dict) -> None:
        number = fields["request"]
        request = self.requests.setdefault(number, _Request(number=number, asked_at=t))
        request.words = fields.get("detail", request.words)
        self.silence = float(fields.get("silence", 0.0))
        request.voice_ended = t - self.silence if self.silence > 0 else None
        self.current, self.hearing = number, request.words
        self.asks += 1

    def _on_decided(self, t: float, fields: dict) -> None:
        self.tokens += int(fields.get("tokens", 0))
        request = self.requests.get(fields.get("request"))
        if request is None:
            return
        answers = fields.get("answers", {})
        request.answers, request.ms = answers, int(fields.get("ms", 0))
        if "finished" in answers:
            request.finished.append(float(answers["finished"]["value"]))
        plan, why = fields.get("plan", ""), fields.get("why", "")
        if plan in ("wait", "prepare"):
            return
        self._show_request(request, t)
        if plan == "ignore":
            self._route(t, mark="·", label="ignored", style=DIM, text=why)
        elif plan == "stop":
            self._route(t, mark="■", label="stop", style=RED, text=why)
        elif plan == "answer":
            self._route(t, mark="⏵", label="answer", style=YELLOW, text=why)
        elif plan in ("other", "undo"):
            self._route(t, mark="↶", label="the other one" if plan == "other" else "undo", style=CYAN, text=why)
        if self.current == request.number:
            self.current = None
            self.hearing = ""

    def _on_prepare(self, t: float, fields: dict) -> None:
        if (request := self.requests.get(self.current)) is not None and request.prepared_at is None:
            request.prepared_at = t

    def _on_act(self, t: float, fields: dict) -> None:
        request = self.requests.get(self.resolved)
        detail = fields.get("detail", "")
        if detail.startswith("answer "):
            return
        if detail.startswith("steer "):
            self._line([("        ⏵ ", YELLOW), (detail, "")])
            return
        kind, _, label = detail.partition(" ")
        after = self._after_voice(request, t)
        self._line([("        ⏵ ", CYAN), ("Hyprland  ", CYAN), (f"{kind} ", DIM), (label, BOLD)], right=after)

    def _on_write(self, t: float, fields: dict) -> None:
        self._route(t, mark="✎", label="Claude Opus writes it", style=BLUE, text=fields.get("why", ""))

    def _on_note(self, t: float, fields: dict) -> None:
        detail = fields.get("detail", "")
        if detail.startswith(QUIET_NOTES):
            self.stale += 1
        elif detail.startswith("written "):
            self._line([("          ", ""), ("→ ", BLUE), (str(fields.get("value", detail)), BOLD)])
        elif "failed" in detail or "error" in fields:
            self._line([("        ! ", RED), (detail, RED)])
        else:
            self._line([("        · ", DIM), (detail, DIM)])

    def _on_ignore(self, t: float, fields: dict) -> None:
        if "request" not in fields and fields.get("segment", -1) == -1:
            self._line([("        · ", DIM), (f"{fields.get('detail', '')}: {fields.get('why', '')}", DIM)])

    def _on_planner(self, t: float, fields: dict) -> None:
        request = self.requests.get(self.resolved)
        early = ""
        if request is not None and request.prepared_at is not None:
            early = f"started early, {t - request.prepared_at:.1f} s before"
        self._route(t, mark="⏵", label=f"{self.planner} on the screen", style=BLUE, text=fields.get("why", ""), right=early)
        self.state, self.work_at, self.step = "working", t, ""

    def _on_planner_done(self, t: float, fields: dict) -> None:
        result = fields.get("result", fields.get("detail", ""))
        failed = result.startswith(("Failed", "Stopped"))
        self._line(
            [("        ", ""), ("✗ " if failed else "→ ", RED if failed else BLUE), (result, "")],
            right=f"{t - self.work_at:.2f} s",
        )
        self.state, self.step = "listening", ""

    def _on_look(self, t: float, fields: dict) -> None:
        self._tell_look(None)
        self.looks += 1
        if self.command == "task" and self.looks == 1:
            self.work_at = t
        self.state, self.look_at, self.step = "working", t, ""
        self._look = (int(fields.get("turn", self.looks)), t)

    def _on_step(self, t: float, fields: dict) -> None:
        self.step, self.step_at = fields.get("text", ""), t

    def _on_ran(self, t: float, fields: dict) -> None:
        line, note, seconds = fields.get("line", ""), fields.get("note", ""), float(fields.get("seconds", 0.0))
        word = line.split(" ", 1)[0]
        self._tell_look(t - seconds)
        if word in ("look", "done", "confirm", "say"):
            return
        self.steps += 1
        failed = note.startswith(("failed", "not a command", "interrupted"))
        self._line(
            [(f"      {t - seconds - self.work_at:6.2f}  ", DIM), (describe(line), RED if failed else ""), (f"   {note}", DIM)],
            right=f"{seconds * 1000:.0f} ms",
        )
        self.step = ""

    def _on_say(self, t: float, fields: dict) -> None:
        self._tell_look(t)
        self._line([("        says ", DIM), (fields.get("text", ""), "")])

    def _on_confirm(self, t: float, fields: dict) -> None:
        self._tell_look(t)
        question = fields.get("question", "")
        if fields.get("asked", True):
            self.state, self.question = "asking", question
            self.asked_at, self.timeout, self.counting = t, float(fields.get("timeout", 0.0)), bool(fields.get("countdown"))
            self._line([("        ? ", YELLOW), (question, BOLD)])
        else:
            self._line([("        ↷ ", RED), ("not asked, bypass mode: ", RED), (question, "")])

    def _on_paused(self, t: float, fields: dict) -> None:
        self._tell_look(t)
        self._line([("        ⏸ ", YELLOW), (fields.get("text", "Paused"), YELLOW)])

    def _on_resumed(self, t: float, fields: dict) -> None:
        self._line([("        ⏵ ", BLUE), ("going on", "")])

    def _on_answer(self, t: float, fields: dict) -> None:
        self.state = "working"
        self._line([("          answered ", DIM), (fields.get("answer", ""), BOLD)])

    def _on_stop(self, t: float, fields: dict) -> None:
        source = fields.get("source") or fields.get("detail", "")
        self._line([("        ■ ", RED), (f"stopped: {source}", RED)])
        self.state, self.step = "listening", ""

    def _on_undo(self, t: float, fields: dict) -> None:
        self._line([("        ↶ ", CYAN), (f"took back {fields.get('detail', '')}", "")])

    def _on_done(self, t: float, fields: dict) -> None:
        if self.command == "task":
            self._tell_look(t)
            self._line([("    done ", DIM), (fields.get("result", ""), BOLD)], right=f"{t - self.work_at:.2f} s")
            self.state = "finished"

    def _on_checking(self, t: float, fields: dict) -> None:
        self.state, self.step_at = "checking", t
        pages = int(fields.get("pictures", 1))
        self._line([("    check ", DIM), (f"{self.planner} compares the screen", DIM), (f" and {pages - 1} earlier pages" if pages > 1 else "", DIM), (" with the task", DIM)])

    def _on_check(self, t: float, fields: dict) -> None:
        verified = fields.get("verified")
        mark, style = ("✓ ", GREEN) if verified else ("? ", YELLOW) if verified is None else ("✗ ", RED)
        self._line([("          ", ""), (mark, style), (fields.get("note", ""), "")], right=f"{float(fields.get('seconds', 0)):.2f} s")
        self.state = "finished"

    def _on_line(self, t: float, fields: dict) -> None:
        self._line([("  " + fields.get("text", ""), DIM)])

    # --- helpers ---

    def _show_request(self, request: _Request, t: float) -> None:
        """Print the request's words and the answer that decided it, once."""
        self.resolved = request.number
        if request.shown:
            return
        request.shown = True
        self._space()
        self._line([(f"{request.asked_at:7.2f}  ", DIM), (f"“{request.words}”", BOLD)])
        self._line([("         ", ""), *self._decision(request)])

    def _decision(self, request: _Request) -> Line:
        """Say what Gemini answered last about `request`: how sure that he finished, that he spoke to the computer,
        what kind of request and which target, with the finished chance of each earlier answer as a spark."""
        answers = request.answers
        parts: Line = [("Gemini ", MAGENTA), (f"{request.ms} ms  ", DIM)]
        if request.finished:
            sparks = "".join(SPARKS[min(7, int(p * 8))] for p in request.finished[-12:])
            parts += [("finished ", DIM), (sparks + " ", MAGENTA), (f"{request.finished[-1]:.2f}", BOLD)]
        if "addressed" in answers:
            parts += [(" · for the computer ", DIM), (f"{answers['addressed']['value']:.2f}", BOLD)]
        if "stop" in answers and answers["stop"]["value"] >= 0.05:
            parts += [(" · stop ", DIM), (f"{answers['stop']['value']:.2f}", BOLD if answers["stop"]["value"] < 0.5 else "1;31")]
        if kind := answers.get("kind"):
            parts += [(f" · {kind['value']} ", DIM), (f"{kind['confidence']:.2f}", BOLD)]
            target = answers.get(TARGETS.get(kind["value"], ""))
            if target and target["value"] != "none of these":
                parts += [(f" · {target['value']} ", DIM), (f"{target['confidence']:.2f}", BOLD)]
            if kind["value"] in OWN_WORDS and "verbatim" in answers:
                parts += [(" · his own words ", DIM), (f"{answers['verbatim']['value']:.2f}", BOLD)]
        return parts

    def _route(self, t: float, *, mark: str, label: str, style: str, text: str, right: str = "") -> None:
        self._line([(f"        {mark} ", style), (label, style), ("  " + text if text else "", DIM)], right=right)

    def _after_voice(self, request: _Request | None, t: float) -> str:
        if request is None or request.voice_ended is None:
            return ""
        return f"{t - request.voice_ended:.2f} s after the words ended"

    def _tell_look(self, first: float | None) -> None:
        """Print the waiting look's line, with how long the planner took to its first line when `first` says."""
        if self._look is None:
            return
        turn, at = self._look
        self._look = None
        took = f"first line in {first - at:.2f} s" if first is not None else ""
        self._line([("    look ", DIM), (str(turn), BOLD), (f"  {self.planner} sees the screen", DIM)], right=took)

    def _space(self) -> None:
        """Leave one empty line, unless the last line is empty already."""
        if not self._spaced:
            self.lines.append([])
            self._spaced = True

    def _line(self, line: Line, *, right: str = "") -> None:
        if right:
            line = [*line, ("\t" + right, DIM)]
        self.lines.append(line)
        self._spaced = False

    def _live_state(self, now: float, *, width: int) -> Line:
        if self.state == "asking":
            word = "Going on" if self.counting else "No"
            left = f"  {word} in {max(0.0, self.timeout - (now - self.asked_at)):.0f} s" if self.timeout else ""
            return [("  ? ", "1;33"), (self.question, BOLD), (left, YELLOW)]
        if self.state == "finished":
            return [("  ● finished", DIM)]
        if self.state == "checking":
            return [("  ⏵ ", BLUE), (f"{self.planner} checks the result", ""), (f"  {now - self.step_at:.1f} s", DIM)]
        if self.state == "working":
            if self.step:
                return [("  ⏵ ", BLUE), (self.step, BOLD), (f"  {now - self.step_at:.1f} s", DIM)]
            return [("  ⏵ ", BLUE), (f"{self.planner} thinks", ""), (f"  {now - max(self.look_at, self.work_at):.1f} s", DIM)]
        if self.hearing:
            room = width - 10
            words = self.hearing if len(self.hearing) <= room else "…" + self.hearing[-room + 1 :]
            return [("  ● ", RED), (f"“{words}”", BOLD), ("▍", RED)]
        return [("  ● listening", DIM)]


def join_line(line: Line, *, width: int, colour: bool) -> str:
    """Join `line` into text of at most `width` columns, cutting it short; a tab pushes what follows to the right edge."""
    left, right = line, []
    for index, (text, _) in enumerate(line):
        if text.startswith("\t"):
            left, right = line[:index], [(text[1:], style) for text, style in line[index:]]
            break
    room = width - (sum(len(text) for text, _ in right) + 2 if right else 0)
    parts, used = [], 0
    for text, style in left:
        if used >= room:
            break
        if used + len(text) > room:
            text = text[: max(0, room - used - 1)] + "…"
        used += len(text)
        parts.append(_paint(text, style, colour=colour))
    if right:
        parts.append(" " * (room - used + 2))
        parts += [_paint(text, style, colour=colour) for text, style in right]
    return "".join(parts)


def planner_name(planner: str, *, model: str = "opus") -> str:
    """Return how the view names `planner`, such as Claude Opus for `claude` with `opus`."""
    return {"inkling": "Inkling", "chatgpt": "GPT-6 Luna", "openai": "the OpenAI endpoint"}.get(
        planner, f"Claude {model.title()}"
    )


class Console:
    """The live view on a terminal: a queue that never waits, and one thread that draws it."""

    def __init__(
        self,
        story: Story,
        *,
        out: TextIO | None = None,
        rate: float = RATE,
        capacity: int = CAPACITY,
        clock: Callable[[], float] = time.monotonic,
        colour: bool = True,
    ) -> None:
        """Draw `story` on `out`, the terminal by default, at most `rate` times a second."""
        self.story, self._out, self._rate, self._clock, self._colour = story, out or sys.stdout, rate, clock, colour
        self._queue: collections.deque[tuple[str, float, dict]] = collections.deque(maxlen=capacity)
        self.dropped = 0
        self._started = clock()
        self._height = 0
        self._frames: collections.deque[float] = collections.deque(maxlen=30)
        self._running = False
        self._thread: threading.Thread | None = None
        self._stdout: TextIO | None = None

    def write(self, event: str, t: float | None = None, **fields: object) -> None:
        """Take one event from any thread without waiting; `t` defaults to the seconds since the view began."""
        if len(self._queue) == self._queue.maxlen:
            self.dropped += 1
        self._queue.append((event, self._clock() - self._started if t is None else t, fields))

    def start(self, *, capture: bool = True) -> None:
        """Start drawing; with `capture`, what is printed meanwhile shows above the live block."""
        self._running = True
        if capture:
            self._stdout, sys.stdout = sys.stdout, _Printed(self)
        self._out.write("\x1b[?25l")
        self._thread = threading.Thread(target=self._draw_forever, name="wingsuit-console", daemon=True)
        self._thread.start()

    def close(self) -> None:
        """Draw the last events, leave the live block on the screen and give the terminal back; again does nothing."""
        if self._thread is None:
            return
        self._running = False
        self._thread.join(timeout=2)
        self._thread = None
        self.draw()
        self._out.write("\x1b[?25h\n")
        self._out.flush()
        if self._stdout is not None:
            sys.stdout, self._stdout = self._stdout, None

    def draw(self) -> None:
        """Fold the waiting events into the story and redraw: new lasting lines above, then the live block."""
        while self._queue:
            event, t, fields = self._queue.popleft()
            try:
                self.story.apply(event, t, fields)
            except (KeyError, TypeError, ValueError):
                self.dropped += 1
        width = max(40, min(WIDTH, shutil.get_terminal_size((100, 24)).columns - 1))
        now = self._clock() - self._started
        self._frames.append(now)
        fps = (len(self._frames) - 1) / max(1e-6, self._frames[-1] - self._frames[0]) if len(self._frames) > 1 else 0.0
        lasting = [join_line(line, width=width, colour=self._colour) for line in self.story.take_lines()]
        now = max(now, self.story.now) if self.story.command == "replay" else now
        block = [join_line(line, width=width, colour=self._colour) for line in self.story.live(now=now, fps=fps, dropped=self.dropped, width=width)]
        up = f"\x1b[{self._height}F\x1b[J" if self._height else ""
        self._out.write(up + "".join(line + "\n" for line in [*lasting, *block]))
        self._out.flush()
        self._height = len(block)

    def _draw_forever(self) -> None:
        while self._running:
            began = self._clock()
            self.draw()
            time.sleep(max(0.0, began + 1 / self._rate - self._clock()))


class Tee:
    """Write each event to several places, such as the session's record and the view."""

    def __init__(self, *sinks: object) -> None:
        self._sinks = [sink for sink in sinks if sink is not None]

    def write(self, event: str, **fields: object) -> None:
        """Pass one event on to every sink."""
        for sink in self._sinks:
            sink.write(event, **fields)


class _Printed(io.TextIOBase):
    """Stand in for stdout while the view draws: each printed line shows above the live block."""

    def __init__(self, console: Console) -> None:
        self._console, self._pending = console, ""

    def write(self, text: str) -> int:
        self._pending += text
        *lines, self._pending = self._pending.split("\n")
        for line in lines:
            if line.strip():
                self._console.write("line", text=line)
        return len(text)


def _paint(text: str, style: str, *, colour: bool) -> str:
    return f"\x1b[{style}m{text}\x1b[0m" if colour and style and text else text

