"""Film the panel while real work runs on the booking form, with a fixed plan instead of a model: panel_work.py FOLDER.

Run it through run.sh on a stage from real_up.sh, with PORT naming the page server. It speaks a request into the
live panel, then runs a fixed plan through the same planner, driver, controls and engine as `wingsuit live`, with the
engine kept out of the panel. In auto mode the plan asks before it books, and a second pointer presses Yes on the
panel; in bypass mode nothing is asked and the mark stays. FOLDER gets `work-auto.mp4` and `work-bypass.mp4`, the
bottom of the screen, a full screenshot while it asks, and `work.json` with what the page booked, the work's time
from start to done, and which window had the keyboard before and after the press. Modes after FOLDER pick the runs:
`auto`, `bypass`, and `quiet`, bypass with no panel at all, to compare the work's time with and without it.
"""

import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from wingsuit.controls import Controls
from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland
from wingsuit.live_panel import LivePanel
from wingsuit.panel import View
from wingsuit.planning import PlannerWork
from wingsuit.steps import parse
from wingsuit.window import Window, find_buttons

PORT = os.environ["PORT"]
WORDS = ["Book", "Book a table for", "Book a table for Jana Nováková,", "Book a table for Jana Nováková, four guests"]
TURNS = [
    ["click 271 162", "type Jana Nováková", "key Tab", "type 4", "key Tab", "type 2026-12-19", "key Tab", "key space",
     "click 113 423", "look"],
    ["click 63 295", "confirm Book the table for Jana Nováková, 4 guests, on 19 December?"],
    ["click 98 352", "done Booked a table for Jana Nováková, 4 guests, on 19 December"],
]
"""The plan, in the picture's logical pixels of the stage's form, as Claude Opus wrote it for the same page; the
driver asks anew after a question, so the plan goes on in a third turn."""


class _ScriptedBrain:
    """A planner that writes the fixed plan a line at a time, as a model streams it, one turn per look."""

    def __init__(self) -> None:
        self._turn = 0

    def lines(self, text: str, *jpegs: bytes) -> Iterator[str]:
        turn, self._turn = TURNS[min(self._turn, len(TURNS) - 1)], self._turn + 1
        time.sleep(0.6)
        for line in turn:
            time.sleep(0.05)
            yield line

    def interrupt(self) -> None:
        pass

    def close(self) -> None:
        pass


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    report: dict[str, list[dict]] = {}
    for mode in sys.argv[2:] or ("auto", "bypass"):
        report.setdefault(mode, []).append(_run(folder, mode=mode))
    (folder / "work.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))


def _run(folder: Path, *, mode: str) -> dict:
    hyprland = Hyprland()
    for window in hyprland.windows():
        hyprland.close(window.address)
    time.sleep(1)
    hyprland.run(f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/task")
    while not hyprland.windows():
        time.sleep(0.2)
    time.sleep(2.5)
    booked_before = len(_read_log())
    engine, user = Engine(), Engine()
    controls = Controls(out=sys.stdout, answers=None, timeout=30.0, mode="auto" if mode == "auto" else "bypass")
    work: list[PlannerWork] = []
    panel_box: list[LivePanel] = []

    def press(button: str) -> None:
        print(f"pressed {button} on the panel", flush=True)
        if button == "stop":
            work[0].stop()
            panel_box[0].doing("Stopped", "stopped")
        else:
            controls.press(button)

    window = None if mode == "quiet" else Window(on_press=press, reserve=False, bypass=mode == "bypass")
    if window:
        engine.keep_out(window.box)
    panel = LivePanel(window)
    panel_box.append(panel)
    controls.window = panel
    work.append(
        PlannerWork(screen=engine, make_brain=_ScriptedBrain, controls=controls, on_step=controls.show, context=lambda: "")
    )
    film = _Film(user, folder / f"work-{mode}.mp4")
    film.start()
    result: dict[str, object] = {"presses": []}
    finished = threading.Event()
    time.sleep(1.5)
    panel.doing("", "listening")
    for words in WORDS:
        panel.heard(words)
        time.sleep(0.3)
    time.sleep(0.6)
    task = WORDS[-1]
    panel.doing(f"Working: {task}")
    started = time.monotonic()

    def done(text: str) -> None:
        result["work s"] = round(time.monotonic() - started, 2)
        panel.doing(text, "done")
        finished.set()

    work[0].start(task, done)
    while not finished.wait(0.05):
        if panel.asking and not result["presses"]:
            time.sleep(2.5)
            subprocess.run(["grim", str(folder / f"work-{mode}-asking.png")], check=True)
            before = json.loads(hyprland.request("j/activewindow")).get("class", "")
            box = find_buttons(View(kind="asking", text="?", stop=True), output=user.size, bypass=mode == "bypass")["yes"]
            user.flow(parse(f"click {(box[0] + box[2]) // 2} {(box[1] + box[3]) // 2}"), user.frame())
            time.sleep(0.3)
            after = json.loads(hyprland.request("j/activewindow")).get("class", "")
            result["presses"].append({"pressed": "yes", "keyboard before": before, "after": after})
    time.sleep(4.0)
    film.stop()
    booked = [event for event in _read_log()[booked_before:] if event.get("k") == "booked"]
    result["booked"] = {key: value for key, value in booked[-1].items() if key != "t"} if booked else None
    panel.close()
    work[0].close()
    engine.close()
    user.close()
    return result


def _read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


class _Film:
    """Film the bottom centre of the stage's screen to MP4 through the engine, at 20 frames a second."""

    def __init__(self, engine: Engine, path: Path) -> None:
        self._engine, self._path, self._running = engine, path, False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._running = True
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._thread.join()

    def _run(self) -> None:
        height, width = self._engine.frame().raw.shape[:2]
        crop_width, crop_height = 1920, 760
        left = (width - crop_width) // 2
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr0"]
        command += ["-s", f"{crop_width}x{crop_height}", "-r", "20", "-i", "-", "-pix_fmt", "yuv420p", str(self._path)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        due = time.monotonic()
        while self._running:
            frame = self._engine.frame().raw[height - crop_height :, left : left + crop_width]
            encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
            due += 0.05
            time.sleep(max(0.0, due - time.monotonic()))
        encoder.stdin.close()
        encoder.wait()


if __name__ == "__main__":
    main()
