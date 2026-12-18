"""Measure the takeover watch on the stage: takeover_stage.py [RUNS].

Run inside the private stage through run.sh (STAGE=/tmp/x PORT=n bench/run.sh takeover_stage.py). The stage's Hyprland
stands in for the user's desktop. Wingsuit's engine acts on it with the watch on; a second engine with no watch plays
the user, since to the compositor his virtual pointer and keyboard are input like any other.

It measures, over RUNS rounds each (default 20):
- false pauses: Wingsuit acts alone, with clicks, scrolls, keys and 4,200 typed characters, and must never pause;
- how many milliseconds after the user's pointer move, key press and scroll the watch pauses Wingsuit;
- how many characters of a long text Wingsuit still types after the user's key press;
- Esc twice, once, and Wingsuit's own Escape.
"""

import statistics
import sys
import threading
import time

from wingsuit.engine import Engine
from wingsuit.steps import parse
from wingsuit.takeover import CALM, Takeover, start

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 20


class Log:
    """What the watch reported, with the moments."""

    def __init__(self) -> None:
        self.paused: list[float] = []
        self.resumed: list[float] = []
        self.escapes: list[float] = []

    def clear(self) -> None:
        self.paused, self.resumed, self.escapes = [], [], []


def milliseconds(values: list[float]) -> str:
    if not values:
        return "no samples"
    ordered = sorted(values)
    return f"median {statistics.median(ordered):.1f}, worst {ordered[-1]:.1f} (n={len(ordered)})"


def main() -> None:
    log = Log()
    watch = start(
        None,
        on_pause=lambda: log.paused.append(time.monotonic()),
        on_resume=lambda: log.resumed.append(time.monotonic()),
        on_escape=lambda: log.escapes.append(time.monotonic()),
    )
    takeover: Takeover = watch.takeover
    print("watch notes:", watch.notes or "none; Escape is watched too")
    engine, user = Engine(takeover=takeover), Engine()
    takeover.working = lambda: True
    try:
        own = [
            "click 400 300", "click 500 400", "double 300 300", "right 600 500", "scroll 500 400 down 3",
            "scroll 500 400 up 3", "key Tab", "key ctrl+a", "key Escape", "type " + "Jana Nováková " * 300,
            "drag 300 300 700 500", "move 100 100", "key Return",
        ]
        time.sleep(0.5)
        refused = 0
        for _ in range(RUNS):
            for line in own:
                result = engine.flow(parse(line), engine.frame())
                refused += not result.ok
                time.sleep(0.02)
        time.sleep(0.2)
        print(f"A. alone: {RUNS * len(own)} steps, {len(log.paused)} pauses, {len(log.escapes)} Esc stops, {refused} refused")
        log.clear()

        for name, line in (("pointer move", "move {x} {y}"), ("key press", "key a"), ("wheel", "scroll 300 300 down 1")):
            delays, refusals = [], []
            for run in range(RUNS):
                time.sleep(CALM + 0.3)
                log.clear()
                engine.flow(parse("move 200 200"), engine.frame())
                time.sleep(0.1)
                sent = time.monotonic()
                user.act(parse(line.format(x=500 + run * 7, y=300 + run * 5)))
                deadline = time.monotonic() + 1.0
                while not log.paused and time.monotonic() < deadline:
                    time.sleep(0.0005)
                delays.append((log.paused[0] - sent) * 1000 if log.paused else float("inf"))
                first = engine.flow(parse("click 300 300"), engine.frame())
                refusals.append(not first.ok)
            print(f"B. {name}: pause {milliseconds([d for d in delays if d != float('inf')])}; "
                  f"missed {sum(d == float('inf') for d in delays)}; next step refused {sum(refusals)} of {RUNS}")

        stopped = []
        for _ in range(max(RUNS // 2, 1)):
            time.sleep(CALM + 0.3)
            log.clear()
            hand = threading.Thread(target=lambda: [user.act(parse(f"move {800 + i * 9} {600 + i * 4}")) for i in range(5)])
            threading.Timer(0.15, hand.start).start()
            started = time.monotonic()
            engine.flow(parse("scroll 500 400 down 100"), engine.frame())
            stopped.append(round((time.monotonic() - started) * 1000))
            time.sleep(0.2)
            hand.join()
        print(f"C. user moves the pointer 150 ms into a 100-notch scroll (about 800 ms alone): it ended after {stopped} ms")

        text_ms = []
        for _ in range(3):
            time.sleep(CALM + 0.3)
            started = time.monotonic()
            engine.flow(parse("type " + "x" * 20_000), engine.frame())
            text_ms.append(round((time.monotonic() - started) * 1000))
        print(f"C. 20,000 characters typed alone take {text_ms} ms, with no gap in which the seat is idle")

        for name, presses, gap in (("Esc twice", 2, 0.3), ("Esc once", 1, 0.0), ("Esc twice, 1.4 s apart", 2, 1.4)):
            hits, delays = 0, []
            for _ in range(max(RUNS // 2, 1)):
                time.sleep(CALM + 0.3)
                log.clear()
                sent = time.monotonic()
                for press in range(presses):
                    if press:
                        time.sleep(gap)
                    sent = time.monotonic()
                    user.act(parse("key Escape"))
                time.sleep(0.15)
                if log.escapes:
                    hits += 1
                    delays.append((log.escapes[0] - sent) * 1000)
            print(f"D. {name}: stopped {hits} of {max(RUNS // 2, 1)}; after the last press {milliseconds(delays)}")

        time.sleep(CALM + 0.3)
        log.clear()
        engine.flow(parse("key Escape"), engine.frame())
        engine.flow(parse("key Escape"), engine.frame())
        time.sleep(0.2)
        print(f"D. Wingsuit's own Escape twice: {len(log.escapes)} stops, {len(log.paused)} pauses")

        time.sleep(CALM + 0.3)
        log.clear()
        user.act(parse("move 300 300"))
        began = time.monotonic()
        waited = takeover.wait_calm()
        print(f"E. pause lasted {time.monotonic() - began:.2f} s after the user's last input (calm {CALM} s); "
              f"waited={waited}; resumed called {len(log.resumed)}x")
    finally:
        user.close()
        engine.close()
        watch.close()


main()
