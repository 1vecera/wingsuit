"""Run the `wingsuit` command on the two-page form and play its user: window_runs.py SCENARIO MODE [RUNS].

SCENARIO is `form` (just the task), `stop` (press Stop mid-task), `ctrlc` (Ctrl-C mid-task), `yes` or `no` (answer
the confirm in the window),
`typed` (answer y in the terminal) or `silent` (nobody answers). MODE says where the window goes: `same` puts it on
the agentdesk desktop beside the browser, `host` on the stage's own desktop with `--display agentdesk`, `terminal`
nowhere (`--no-window`), and `sway` works on the stage's headless Sway itself, with the browser tiled there. FAST=1 adds `--fast`. Run inside the private stage through run.sh; writes transcripts and pictures to
../tmp/runs/window/.
"""

import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path

from wingsuit.engine import Engine
from wingsuit.panel import View
from wingsuit.steps import parse
from wingsuit.window import find_buttons

PORT, SCENARIO, MODE = os.environ["PORT"], sys.argv[1], sys.argv[2]
RUNS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
WINGSUIT = str(Path(__file__).resolve().parent.parent / ".venv/bin/wingsuit")
OUT = Path(__file__).resolve().parent.parent / "tmp/runs/window"
BOOKING = (
    "In the browser that is already open, book a table for Jana Nováková, 4 guests, on 2026-12-19, on the terrace, "
    "with the kitchen note 'One guest is vegan', and an email reminder."
)
TASK = BOOKING + (" Finish the booking; it is already confirmed." if SCENARIO in ("form", "stop", "ctrlc") else " Ask me before you press Book.")
WANTED = {"name": "Jana Nováková", "guests": "4", "date": "2026-12-19", "terrace": "true", "note": "One guest is vegan", "mail": "true"}
STOP_AFTER = 4
"""The step line after which the user presses Stop."""
SHOT_AFTER = 3
"""The step line after which the mid-run picture is taken."""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for run in range(1, RUNS + 1):
        print(run_once(f"{'fast-' if os.environ.get('FAST') else ''}{SCENARIO}-{MODE}-{run}"), flush=True)


def run_once(name: str) -> str:
    """Do one run on a fresh page and return a one-line verdict."""
    socket, read_focus, close_page = open_on_sway() if MODE == "sway" else open_booking_page()
    window_display = {"same": socket, "sway": socket, "host": "wayland-2"}.get(MODE)
    work = Engine(socket)
    user = Engine(window_display) if window_display and window_display != socket else work
    command = [WINGSUIT, "--confirm-timeout", "3" if SCENARIO == "silent" else "30"]
    command += {"host": ["--display", "agentdesk"], "terminal": ["--no-window"]}.get(MODE, [])
    command += ["--fast"] if os.environ.get("FAST") else []
    environment = {**os.environ, "WAYLAND_DISPLAY": window_display or socket}
    if MODE == "terminal":
        environment.pop("WAYLAND_DISPLAY")
        command += ["--display", socket]
    before, started = len(read_log()), time.monotonic()
    process = subprocess.Popen(
        [*command, TASK], env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True,
    )
    lines: queue.Queue[tuple[float, str]] = queue.Queue()
    threading.Thread(target=lambda: [lines.put((time.monotonic(), line.rstrip())) for line in process.stdout], daemon=True).start()
    transcript, notes, steps, pressed_at = [], [], 0, None
    while process.poll() is None or not lines.empty():
        try:
            at, line = lines.get(timeout=0.2)
        except queue.Empty:
            continue
        transcript.append(f"[{at - started:6.2f}] {line}")
        is_step = " s  " in line and not line.split(" s  ", 1)[1].startswith(("Says", "Confirm", "Answer", "Stop"))
        steps += is_step
        if is_step and steps == 1 and MODE in ("same", "sway"):
            notes.append(f"focus {read_focus()}")
        if is_step and steps == SHOT_AFTER and window_display:
            user.frame().image().save(OUT / f"{name}-mid.png")
            if MODE == "host":
                work.frame().image().save(OUT / f"{name}-work-mid.png")
        if SCENARIO == "stop" and is_step and steps == STOP_AFTER:
            pressed_at = press(user, "stop", asking=False)
            transcript.append(f"[{pressed_at - started:6.2f}] (the user presses Stop)")
        if SCENARIO == "ctrlc" and is_step and steps == STOP_AFTER:
            pressed_at = time.monotonic()
            process.send_signal(signal.SIGINT)
            transcript.append(f"[{pressed_at - started:6.2f}] (the user presses Ctrl-C)")
        if "Confirm:" in line:
            if SCENARIO in ("yes", "no"):
                time.sleep(0.5)
                user.frame().image().save(OUT / f"{name}-question.png")
                press(user, SCENARIO, asking=True)
            elif SCENARIO == "typed":
                time.sleep(0.5)
                process.stdin.write("y\n")
                process.stdin.flush()
    seconds = time.monotonic() - started
    if pressed_at is not None:
        notes.append(watch_after_stop(work, pressed_at))
        work.frame().image().save(OUT / f"{name}-end.png")
    time.sleep(0.3)
    booked = [event for event in read_log()[before:] if event["k"] == "booked"]
    correct = len(booked) == 1 and WANTED.items() <= booked[0].items()
    (OUT / f"{name}.txt").write_text("\n".join([" ".join([*command, repr(TASK)]), *transcript, *notes]) + "\n")
    if user is not work:
        user.close()
    work.close()
    close_page()
    verdict = "BOOKED CORRECTLY" if correct else ("NOT BOOKED" if not booked else f"BOOKED WRONG {booked}")
    return f"{name}: exit {process.returncode}, {seconds:.2f} s wall, {verdict} | {transcript[-1] if transcript else ''} | {'; '.join(notes)}"


def open_booking_page() -> tuple[str, Callable[[], str], Callable[[], None]]:
    """Restart agentdesk with the booking page maximized; return its socket, a focus reader and a closer."""
    subprocess.run([*DESK, "stop"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(1)
    subprocess.run([*DESK, "start"], check=True, stdout=subprocess.DEVNULL)
    page = f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/task"
    subprocess.run([*DESK, "open", "--cmd", page], check=False, stdout=subprocess.DEVNULL)
    time.sleep(4)
    subprocess.run([*DESK, "windows", "maximize"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(0.5)
    with open(os.path.join(os.environ["XDG_RUNTIME_DIR"], "agentdesk/state.json")) as state:
        found = json.load(state)
    return found["socket"], lambda: read_hyprland_focus(found["instance"]), lambda: None


def open_on_sway() -> tuple[str, Callable[[], str], Callable[[], None]]:
    """Open the booking page in a browser tiled on the stage's Sway, with agentdesk stopped so that its page is gone."""
    subprocess.run([*DESK, "stop"], check=False, stdout=subprocess.DEVNULL)
    profile = tempfile.mkdtemp(dir=OUT)
    command = ["chromium", "--disable-extensions", "--ozone-platform=wayland", "--no-first-run", "--password-store=basic"]
    command += [f"--app=http://127.0.0.1:{PORT}/task", f"--user-data-dir={profile}"]
    browser = subprocess.Popen(
        command, env={**os.environ, "WAYLAND_DISPLAY": "wayland-1"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )
    time.sleep(4)

    def close() -> None:
        browser.terminate()
        browser.wait(10)
        shutil.rmtree(profile, ignore_errors=True)

    return "wayland-1", read_sway_focus, close


def press(user: Engine, button: str, *, asking: bool) -> float:
    """Press one of the panel's buttons with the user's own pointer and return when the press was sent."""
    view = View(kind="asking", text="?", stop=True) if asking else View(kind="working", stop=True)
    box = find_buttons(view, output=user.size, bypass=False)[button]
    x, y = (box[0] + box[2]) // 2, (box[1] + box[3]) // 2
    pressed_at = time.monotonic()
    user.flow(parse(f"click {x} {y}"), user.frame())
    return pressed_at


def watch_after_stop(work: Engine, pressed_at: float) -> str:
    """Describe the work screen's changes after Stop, from the engine's own list of changes."""
    time.sleep(1.5)
    after = [change for change in list(work._screen.changes) if change.at > pressed_at]
    described = [f"+{(change.at - pressed_at) * 1000:.0f} ms {change.box}{' caret' if change.blink else ''}" for change in after]
    return "screen changes after Stop: " + (", ".join(described) or "none")


def read_sway_focus() -> str:
    """Return the focused window on the stage's Sway and the size of every window there."""
    socket = next(Path(os.environ["XDG_RUNTIME_DIR"]).glob("sway-ipc.*.sock"))
    tree = json.loads(subprocess.run(["swaymsg", "-s", str(socket), "-t", "get_tree"], capture_output=True, text=True, check=True).stdout)
    windows, nodes = [], [tree]
    while nodes:
        node = nodes.pop()
        nodes += node.get("nodes", []) + node.get("floating_nodes", [])
        if node.get("pid"):
            windows.append(node)
    focused = next((node for node in windows if node["focused"]), None)
    sizes = ", ".join(f"{node.get('app_id') or node['name']} {node['rect']['width']}x{node['rect']['height']}" for node in windows)
    return f"keyboard on {focused and (focused.get('app_id') or focused['name'])}; windows {sizes}"


def read_hyprland_focus(instance: str) -> str:
    """Return the class of the window with the keyboard and the layer surfaces on agentdesk's Hyprland."""
    active = json.loads(subprocess.run(["hyprctl", "-i", instance, "-j", "activewindow"], capture_output=True, text=True, check=True).stdout)
    layers = subprocess.run(["hyprctl", "-i", instance, "-j", "layers"], capture_output=True, text=True, check=True).stdout
    size = active.get("size")
    return f"keyboard on {active.get('class')} ({size[0]}x{size[1]}), wingsuit layer {'present' if 'wingsuit' in layers else 'absent'}"


def read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


main()
