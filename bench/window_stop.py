"""Press the panel's Stop while a long `type` step runs and time how fast input halts: window_stop.py RUNS.

A recording stands in for the planner: click the name field, type 21,000 characters, then more steps. The user's own
virtual pointer presses Stop 100 ms into the typing. One extra run without Stop times the whole typing for comparison.
Run inside the private stage through run.sh; writes pictures to ../tmp/runs/window/.
"""

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from io import StringIO
from pathlib import Path

from wingsuit.cli import _halt, _open_window
from wingsuit.controls import Controls, Hands
from wingsuit.driver import Driver
from wingsuit.engine import Engine
from wingsuit.panel import View
from wingsuit.steps import parse
from wingsuit.window import find_buttons

PORT, RUNS = os.environ["PORT"], int(sys.argv[1])
HOST = os.environ["WAYLAND_DISPLAY"]
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
OUT = Path(__file__).resolve().parent.parent / "tmp/runs/window"
LONG = "Jana Nováková " * 1500
LINES = ["click 260 151", f"type {LONG}", "key Tab", "type 4", "done typed"]
PRESS_AFTER = 0.1


class Recording:
    def lines(self, text: str, jpeg: bytes) -> Iterator[str]:
        yield from LINES

    def interrupt(self) -> None:
        pass


def run_once(name: str, *, press_stop: bool) -> str:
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
    engine, user = Engine(socket), Engine(socket)
    controls = Controls(out=StringIO(), answers=None, timeout=3)
    window = _open_window(engine, controls=controls, display=None)
    hands = Hands(engine)
    starts: dict[str, float] = {}
    pressed: list[float] = []

    def on_step(line: str) -> None:
        starts[line.split()[0] + str(len(starts))] = time.monotonic()
        controls.show(line)
        if press_stop and line.startswith("type Jana"):
            threading.Timer(PRESS_AFTER, lambda: pressed.append(press(user))).start()

    driver = Driver(hands, parse, Recording(), tell=controls.say, on_step=on_step, ask=controls.ask)
    controls.on_stop = lambda: _halt(hands, driver)
    report = driver.run("type")
    time.sleep(0.6)
    engine.frame().image().save(OUT / f"{name}-end.png")
    window.close()
    user.close()
    engine.close()
    typed = starts.get("type1")
    if not press_stop:
        return f"{name}: no Stop; typing the 21,000 characters took {(starts['key2'] - typed) * 1000:.0f} ms"
    delivered = (hands.stopped_at - pressed[0]) * 1000 if pressed and hands.stopped_at else float("nan")
    return (
        f"{name}: Stop pressed {(pressed[0] - typed) * 1000:.0f} ms into the typing, reached wingsuit "
        f"{delivered:.1f} ms later, input halted {hands.halt_ms:.1f} ms after that; steps run {report.steps}, "
        f"result {report.result!r}"
    )


def press(user: Engine) -> float:
    box = find_buttons(View(kind="working", stop=True), output=user.size, bypass=False)["stop"]
    pressed_at = time.monotonic()
    user.flow(parse(f"click {(box[0] + box[2]) // 2} {(box[1] + box[3]) // 2}"), user.frame())
    return pressed_at


print(run_once("typing-nostop", press_stop=False), flush=True)
for run in range(1, RUNS + 1):
    print(run_once(f"typing-stop-{run}", press_stop=True), flush=True)
