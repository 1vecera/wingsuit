"""Replay the words of a recorded `wingsuit live` session through today's conductor and Gemini Decision 2.

`uv run python bench/session_replay.py RECORD.jsonl FROM TO [LABEL]` plays the transcripts the session's record kept
between FROM and TO seconds, at the moments Scribe sent them, into the real conductor with the real decision model, on
a fake desktop shaped like the one of a real two-screen session: Impress on DP-1 (at x = -2560, scale 1) with the
pointer over it, and a mail client, Firefox and a terminal on the laptop's workspaces. The record keeps audio only beside it, so when his
voice last sounded comes from the silence each request of the session reported, and where it asked nothing for a
second, from its drafts: until the next report it counts as sounding, after it as silent. Without audio Smart Turn does
not run; Gemini decides alone when he has finished.

The planner is scripted from the session: its Nth task takes as long as, and reports what, the task of the record that
is most like it did (a task like none takes 3 s and says what it did). That keeps the planner out of what is measured,
which is what the conductor does with his words: how often it asks, what it leaves alone, what it passes on and with
what, and what it remembers.

It prints each line of the conductor's log, the planner's tasks with the looks they got, the words that were left out,
the pointer and focus the model was told, the requests made, and what the memory holds at the end. Needs GEMINI_API_KEY
and writes
a record to tmp/runs/turn/. PYTHONPATH=other/src runs the same replay on another checkout of the code.
"""

import difflib
import json
import os
import sys
import threading
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from fakes_live import FakeDesktop, FakePanel, make_app, make_window

from wingsuit.catalogue import Apps
from wingsuit.decisions import GeminiDecisions
from wingsuit.intent import World
from wingsuit.live import Live
from wingsuit.record import Record
from wingsuit.speech import Heard

ROOT = Path(__file__).resolve().parent.parent
APPS = Apps(
    [
        make_app("libreoffice-impress", "LibreOffice Impress", categories=("Presentation",), generic="Presentation"),
        make_app("firefox", "Firefox", categories=("WebBrowser",), generic="Web Browser"),
        make_app("foot", "Foot", categories=("TerminalEmulator",), generic="Terminal"),
    ],
    {"x-scheme-handler/https": "firefox", "x-terminal": "foot"},
)
SIMILAR = 0.45
"""How much alike two tasks must be for the planner to answer the new one as it answered the old."""


class DualScreens(FakeDesktop):
    """The desktop of the session: DP-1 shows workspace 1 and sits left of the laptop, whose workspace 4 is shown."""

    def __init__(self) -> None:
        impress = replace(make_window("0xa", "libreoffice-impress", "Untitled 2 — LibreOffice Impress", 0), at=(-2560, 0), size=(2560, 1440))
        mail = replace(make_window("0xb", "mail", "Inbox", 1), workspace=4, at=(0, 0), size=(1920, 1200))
        terminal = replace(make_window("0xc", "foot", "Terminal", 2), workspace=4, at=(0, 0), size=(1920, 1200))
        super().__init__([impress, mail, terminal])

    def launch(self, app_id: str) -> None:
        """A program the session started opens on DP-1, where he worked."""
        super().launch(app_id)
        self.shown[0] = replace(self.shown[0], at=(-2560, 0), size=(2560, 1440))

    def on_screen(self, windows):
        return [window for window in windows if window.workspace == 1]

    def pointer(self):
        return (317, 653)

    def under_pointer(self, windows):
        return next((w for w in windows if w.at[0] <= -2243 < w.at[0] + w.size[0] and w.at[1] <= 653 < w.at[1] + w.size[1]), None)


def planner_runs(events: list[dict]) -> list[dict]:
    """Return the session's planner tasks, each with how long it took, what it reported and any question it asked.

    A task that newer words stopped ended late with "stopped after N turns"; it is paired with that end, not with the
    end of the task that replaced it.
    """
    starts = [e for e in events if e["event"] == "planner"]
    ends = [e for e in events if e["event"] == "planner-done"]
    stopped = {max((s for s in starts if s["t"] <= e["t"]), key=lambda s: s["t"])["t"] for e in events if e["event"] == "stop" and "newer words" in e["detail"]}
    runs, paired = [], {}
    for want_stopped in (True, False):
        for begin in (s for s in starts if (s["t"] in stopped) == want_stopped):
            end = next(
                (e for e in ends if e["t"] > begin["t"] and (not want_stopped or e["result"].startswith("stopped after"))),
                None,
            )
            if end is not None:
                ends.remove(end)
                paired[begin["t"]] = end
    for begin in starts:
        if begin["t"] not in paired:
            continue
        end = paired[begin["t"]]
        asked = [(c["t"] - begin["t"], c["question"]) for c in events if c["event"] == "confirm" and begin["t"] < c["t"] < end["t"]]
        runs.append({"task": begin["detail"], "seconds": max(1.0, end["t"] - begin["t"]), "result": end["result"], "asks": asked})
    return runs


class ScriptedPlanner:
    """The planner as it behaved in the session: each task takes as long as, and reports what, the most like it did."""

    def __init__(self, clock: object, runs: list[dict]) -> None:
        self.clock, self.runs, self.used = clock, runs, set()
        self.tasks: list[tuple[float, str, int | None]] = []
        self.busy = self.asking = False
        self.question = ""
        self._done = self._ends_at = self._began = None
        self._asks: list[tuple[float, str]] = []
        self._result = ""

    def prepare(self, task: str) -> None:
        pass

    def drop(self) -> None:
        pass

    def start(self, task: str, on_done, *, looks: int | None = None) -> None:
        self.tasks.append((round(self.clock(), 2), task, looks))
        words = task.split(" (")[0].lower()  # what the conductor added in brackets is not what he said
        scored = [
            (difflib.SequenceMatcher(a=words, b=run["task"].split(" (")[0].lower()).ratio(), index)
            for index, run in enumerate(self.runs)
            if index not in self.used
        ]
        best = max(scored, default=(0.0, -1))
        self.busy, self._done = True, on_done
        if best[0] >= SIMILAR:
            self.used.add(best[1])
            run = self.runs[best[1]]
            self._ends_at, self._result, self._asks = self.clock() + run["seconds"], run["result"], list(run["asks"])
        else:
            self._ends_at, self._result, self._asks = self.clock() + 3.0, f"Did: {task.split(' (')[0][:60]}", []
        self._began = self.clock()

    def stop(self) -> None:
        self.busy = self.asking = False
        self._ends_at, self._asks = None, []

    def steer(self, text: str) -> None:
        self.tasks.append((round(self.clock(), 2), f"(steer) {text}", None))

    def answer(self, yes: bool) -> None:
        self.asking, self.question = False, ""

    def tick(self) -> None:
        if self._asks and self.clock() >= self._began + self._asks[0][0]:
            self.asking, self.question = True, self._asks.pop(0)[1]
        if self._ends_at is not None and self.clock() >= self._ends_at:
            self._ends_at, self.busy = None, False
            self._done(self._result)


def main() -> None:
    record_path, start, end = Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
    label = sys.argv[4] if len(sys.argv) > 4 else "replay"
    events = [json.loads(line) for line in record_path.read_text().splitlines() if line.strip()]
    heard = [e for e in events if e["event"] in ("partial", "final") and start <= e["t"] <= end and e["segment"] >= 0]
    asks = [e["t"] for e in events if e["event"] == "ask"]
    voices = [e["t"] - e["silence"] for e in events if e["event"] == "ask" and start - 5 <= e["t"] <= end + 5]
    # Where the session asked nothing for a while, as when it took his words for spent ones, a draft 0.3 s after
    # his voice stands for it.
    voices += [e["t"] - 0.3 for e in heard if e["event"] == "partial" and not any(abs(a - e["t"]) < 1.0 for a in asks)]
    voices.sort()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("set GEMINI_API_KEY")
    began = time.monotonic()
    clock = lambda: time.monotonic() - began + start

    def voice_at() -> float | None:
        now = clock()
        later = [v for v in voices if v >= now]
        earlier = [v for v in voices if v < now]
        if later and later[0] - now < 1.5:
            return (min(now, later[0]) - start) + began
        return (earlier[-1] - start) + began if earlier else None

    desktop = DualScreens()
    planner = ScriptedPlanner(clock, planner_runs(events))
    out = ROOT / "tmp/runs/turn"
    out.mkdir(parents=True, exist_ok=True)
    record = Record(out / f"records-{label}")
    lines: list[str] = []
    live = Live(
        world=World(apps=APPS, windows=desktop.windows), desktop=desktop, screen=planner, panel=FakePanel(),
        decisions=GeminiDecisions(key), recorder=record, voice_at=voice_at,
        log=lambda text: lines.append(f"{clock():7.2f} {text}"),
    )
    live.start()
    stop = threading.Event()

    def run_planner() -> None:
        while not stop.wait(0.05):
            planner.tick()

    threading.Thread(target=run_planner, daemon=True).start()
    for event in heard:
        time.sleep(max(0.0, event["t"] - clock()))
        live.hear(Heard(text=event["detail"], final=event["event"] == "final", at=time.monotonic(), segment=event["segment"]))
    time.sleep(max(0.0, end + 4 - clock()))
    stop.set()
    live.close()
    record.close()
    kept = [json.loads(line) for line in record.path.read_text().splitlines() if line.strip()]
    print("\n".join(lines))
    print("\nplanner tasks (time, looks, task):")
    for at, task, looks in planner.tasks:
        print(f"  {at:7.2f}  looks={looks}  {task[:230]}")
    print("\nwords left out (time, why, words):")
    for event in kept:
        if event["event"] == "ignore" and event.get("why", "").startswith(("only a filler", "not for the computer")):
            print(f"  {event['t'] + start:7.2f}  {event['why'][:60]}  {event['detail'][:80]}")
    told = Counter((e["situation"]["focused"][:50], e["situation"]["pointer"][:50]) for e in kept if e["event"] == "ask")
    print("\nfocus and pointer the model was told (count, focus, pointer):")
    for (focus, pointer), count in told.most_common(4):
        print(f"  {count:3d}  {focus!r}  {pointer!r}")
    memory = live.memory.render(2000) if hasattr(live, "memory") else "(this code keeps none)"
    print(f"\nmemory at the end:\n{memory}")
    print(f"\nrequests to Gemini: {live.asked}, {live.tokens:,} tokens, ${live.tokens * 0.1 / 1e6:.4f}; record {record.path}")
    (out / f"session-{label}.json").write_text(
        json.dumps({"log": lines, "tasks": planner.tasks, "desktop": desktop.calls, "asked": live.asked, "tokens": live.tokens,
                    "record": str(record.path), "memory": memory}, indent=1)
    )


if __name__ == "__main__":
    main()
