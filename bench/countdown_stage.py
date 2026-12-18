"""Time the bypass countdown on the stage and press its Stop: countdown_stage.py. Run inside the stage through run.sh.

A recording stands in for the planner: it writes `confirm`, then a step and done. Bypass mode answers the confirm after
a 3 s countdown that the panel shows through its question, with its ring. Three rounds: nobody presses (the step runs
after 3 s), the user presses Stop one second in (no step runs), and `--no-countdown` (no wait). Pictures of the panel
go to ../tmp/runs/safety/.
"""

import json
import os
import subprocess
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

PORT = os.environ["PORT"]
HOST = os.environ["WAYLAND_DISPLAY"]
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
OUT = Path(__file__).resolve().parent.parent / "tmp/runs/safety"


class Recording:
    def lines(self, text: str, *jpegs: bytes) -> Iterator[str]:
        yield "confirm Send the booking to Jana?" if "Task" in text else "done Sent"
        if "Task" not in text:
            return
        yield "key Tab"
        yield "done Sent"

    def interrupt(self) -> None:
        pass


def start_sandbox() -> str:
    os.environ["WAYLAND_DISPLAY"] = HOST
    subprocess.run([*DESK, "stop"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(1)
    subprocess.run([*DESK, "start"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run([*DESK, "open", "--cmd", f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/task"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(4)
    subprocess.run([*DESK, "windows", "maximize"], check=False, stdout=subprocess.DEVNULL)
    with open(os.path.join(os.environ["XDG_RUNTIME_DIR"], "agentdesk/state.json")) as state:
        socket = json.load(state)["socket"]
    os.environ["WAYLAND_DISPLAY"] = socket
    return socket


def round_of(name: str, socket: str, *, countdown: float, press_stop_at: float | None, shot_at: float | None) -> str:
    engine, user = Engine(socket), Engine(socket)
    controls = Controls(out=StringIO(), answers=None, timeout=3, mode="bypass", countdown=countdown)
    window = _open_window(engine, controls=controls, display=None, bypass=True)
    hands = Hands(engine)
    ran: list[tuple[str, float]] = []
    began = time.monotonic()

    def on_step(line: str) -> None:
        ran.append((line, time.monotonic() - began))
        controls.show(line)
        if line.startswith("confirm"):
            return
        if shot_at is not None:
            return

    driver = Driver(hands, parse, Recording(), tell=controls.say, on_step=on_step, ask=controls.ask)
    controls.on_stop = lambda: _halt(hands, driver)
    import threading

    if shot_at is not None:
        threading.Timer(shot_at, lambda: engine.frame().image().save(OUT / f"{name}-countdown.png")).start()
    if press_stop_at is not None:
        def press() -> None:
            box = find_buttons(View(kind="asking", stop=True, goes_on=True), output=user.size, bypass=True)["stop"]
            user.flow(parse(f"click {(box[0] + box[2]) // 2} {(box[1] + box[3]) // 2}"), user.frame())

        threading.Timer(press_stop_at, press).start()
    controls.start()
    report = driver.run("book it")
    time.sleep(0.4)
    engine.frame().image().save(OUT / f"{name}-end.png")
    answered = [line for line in controls._out.getvalue().splitlines() if "Going on" in line or "Answer" in line or "Stop" in line]
    window.close()
    user.close()
    engine.close()
    steps = [(line.split()[0], round(at, 2)) for line, at in ran]
    return f"{name}: steps {steps}; stopped_by={controls.stopped_by!r}; result {report.result!r}; lines {answered}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    socket = start_sandbox()
    print(round_of("alone", socket, countdown=3.0, press_stop_at=None, shot_at=1.5), flush=True)
    print(round_of("stop", socket, countdown=3.0, press_stop_at=1.0, shot_at=0.6), flush=True)
    print(round_of("none", socket, countdown=0.0, press_stop_at=None, shot_at=None), flush=True)


main()
