"""Time the visible work of the two-page form with and without the panel, the planner replaced by a recording.

window_replay.py RUNS. Each run replays the same 13 steps through the real engine and driver on a fresh agentdesk,
alternately with the panel beside the browser (as `wingsuit` opens it) and without, so the only difference is the
panel. Run inside the private stage through run.sh.
"""

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from collections.abc import Iterator
from io import StringIO

from wingsuit.cli import _open_window
from wingsuit.controls import Controls, Hands
from wingsuit.driver import Driver
from wingsuit.engine import Engine
from wingsuit.steps import parse

PORT, RUNS = os.environ["PORT"], int(sys.argv[1])
HOST = os.environ["WAYLAND_DISPLAY"]
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
TURNS = [
    ["click 260 151", "type Jana Nováková", "key Tab", "type 4", "key Tab", "type 2026-12-19", "key Tab", "key space",
     "click 101 412", "look"],
    ["click 258 174", "type One guest is vegan", "click 51 281", "click 86 339", "done Booked"],
]
WANTED = {"name": "Jana Nováková", "guests": "4", "date": "2026-12-19", "terrace": "true", "note": "One guest is vegan", "mail": "true"}


class Recording:
    """A planner that answers each turn with the recorded lines, at once."""

    def __init__(self) -> None:
        self._turns = [list(turn) for turn in TURNS]

    def lines(self, text: str, jpeg: bytes) -> Iterator[str]:
        yield from self._turns.pop(0)

    def interrupt(self) -> None:
        pass


def run_once(with_window: bool) -> tuple[float, bool]:
    os.environ["WAYLAND_DISPLAY"] = HOST
    subprocess.run([*DESK, "stop"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(1)
    subprocess.run([*DESK, "start"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([*DESK, "open", "--cmd", f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/task"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(4)
    subprocess.run([*DESK, "windows", "maximize"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    with open(os.path.join(os.environ["XDG_RUNTIME_DIR"], "agentdesk/state.json")) as state:
        socket = json.load(state)["socket"]
    os.environ["WAYLAND_DISPLAY"] = socket
    engine = Engine(socket)
    controls = Controls(out=StringIO(), answers=None, timeout=3)
    window = _open_window(engine, controls=controls, display=None) if with_window else None
    driver = Driver(Hands(engine), parse, Recording(), tell=controls.say, on_step=controls.show, ask=controls.ask)
    before = len(read_log())
    report = driver.run("book")
    time.sleep(0.3)
    if window:
        window.close()
    engine.close()
    booked = [event for event in read_log()[before:] if event["k"] == "booked"]
    return report.seconds, len(booked) == 1 and WANTED.items() <= booked[0].items()


def read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


times: dict[bool, list[float]] = {True: [], False: []}
for run in range(RUNS * 2):
    with_window = run % 2 == 0
    seconds, correct = run_once(with_window)
    times[with_window].append(seconds)
    print(f"{'window' if with_window else 'none  '} {seconds:.3f} s {'CORRECT' if correct else 'WRONG'}", flush=True)
for with_window, values in times.items():
    print(f"{'window' if with_window else 'none  '} median {statistics.median(values):.3f} s, {min(values):.3f} to {max(values):.3f}")
