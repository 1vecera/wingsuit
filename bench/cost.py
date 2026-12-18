"""Measure where one click spends its time: the engine's own work against waiting for the app and the compositor.

Run inside the stage: `. bench/env.sh; PORT=8793 python bench/cost.py wayland-1 wayland-2`. Each stage is timed by
wrapping its function, so the sums leave out a few microseconds of wrapping.
"""

import os
import statistics
import sys
import time
from collections import defaultdict

from fast import PORT, open_browser, read_events
from wingsuit import engine as engine_module
from wingsuit import screen as screen_module
from wingsuit.engine import Engine
from wingsuit.input import Keyboard, Pointer
from wingsuit.steps import parse

CLICKS = 30
TEXT = 'Příliš žluťoučký kůň, 10 × "ok"'
spent: dict[str, list[float]] = defaultdict(list)


def measure(owner, name, label):
    """Wrap a function so that each call adds its milliseconds to `spent[label]`."""
    inner = getattr(owner, name)

    def timed(*args, **kwargs):
        started = time.perf_counter()
        try:
            return inner(*args, **kwargs)
        finally:
            spent[label].append((time.perf_counter() - started) * 1000)

    setattr(owner, name, timed)


def show(label, values):
    """Print the median and the 90th percentile of one stage."""
    ordered = sorted(values)
    print(f"  {label:44} {statistics.median(ordered):8.3f} {ordered[int(len(ordered) * 0.9)]:8.3f}  n={len(ordered)}")


def profile(display):
    """Click, then type nothing but pack it, and print the cost of each stage on one display."""
    spent.clear()
    before = len(read_events("placed"))
    with open_browser(display, f"http://127.0.0.1:{PORT}/"):
        while len(read_events("placed")) == before:
            time.sleep(0.1)
        time.sleep(7)  # until Chromium's fullscreen hint has faded
        started = time.perf_counter()
        engine = Engine(display)
        opened = (time.perf_counter() - started) * 1000
        spent.clear()
        calls, processor, first_changes, last_changes, reactions = [], [], [], [], []
        for _ in range(CLICKS):
            target = read_events("placed")[-1]
            left, top = engine.size[0] - int(target["w"]), engine.size[1] - int(target["h"])
            line = f"click {int(float(target['x'])) + left} {int(float(target['y'])) + top}"
            step, serial = parse(line), engine.frame().serial
            cpu, started = time.process_time(), time.monotonic()
            engine.act(step)
            calls.append((time.monotonic() - started) * 1000)
            processor.append((time.process_time() - cpu) * 1000)
            changes = [change for change in engine._screen.changes if change.serial > serial]
            first_changes.append((changes[0].at - started) * 1000)
            last_changes.append((changes[-1].at - started) * 1000)
            reactions.append(calls[-1] - last_changes[-1])
            time.sleep(0.15)
        print(f"{display} {engine.size[0]}x{engine.size[1]}, opened in {opened:.0f} ms; ms: median, 90th percentile")
        show("act(click) wall time", calls)
        show("  first changed frame drawn after", first_changes)
        show("  last changed frame drawn after", last_changes)
        show("  from last change to return (60 is the rule)", reactions)
        show("  processor time of the whole process", processor)
        for label in list(spent):
            show(label, spent[label])
        frames = [engine.frame() for _ in range(20)]
        for label, work in {
            "frame(): copy out of shared memory": lambda _: engine.frame(),
            "pixels: RGB array": lambda frame: frame.pixels,
            "jpeg(80), full size": lambda frame: frame.jpeg(),
            "jpeg(80), longest side 1568": lambda frame: frame.jpeg(max_side=1568),
            "parse a step": lambda _: parse("click 100 200"),
            "roundtrip to the compositor": lambda _: engine._connection.roundtrip(),
        }.items():
            times = []
            for frame in frames:
                started = time.perf_counter()
                work(frame)
                times.append((time.perf_counter() - started) * 1000)
            show(label, times)
        sent = engine._connection.send_raw
        engine._connection.send_raw = lambda *args, **kwargs: None
        times = []
        for _ in range(20):
            started = time.perf_counter()
            engine._keyboard.type(TEXT)
            times.append((time.perf_counter() - started) * 1000)
        engine._connection.send_raw = sent
        show(f"pack {len(TEXT)} characters, not sent", times)
        engine.close()


measure(Pointer, "_send", "send one pointer event")
measure(screen_module, "find_change", "compare two frames (inside the damage)")
measure(screen_module.Screen, "_publish", "publish a frame (compare included)")
measure(engine_module.Motion, "moving", "look up idle motion")
measure(engine_module.Settler, "add", "settle: take in one change")
measure(engine_module, "Keymap" if hasattr(engine_module, "Keymap") else "Keyboard", "build keyboard")
for name in sys.argv[1:] or ["wayland-1", "wayland-2"]:
    profile(name)
