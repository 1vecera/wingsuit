"""Run the longer tasks through the `wingsuit` command, each on a fresh sandbox: long_runs.py LABEL RUNS TASK... [-- ARGS].

RUNS is a count, or FIRST-LAST to run only those run numbers, as when a batch is taken up again.

Run inside the private stage through run.sh. ARGS go to the command. The panel shows on the stage's own desktop while
the work happens on agentdesk. Each run appends one JSON line to ../tmp/runs/long/runs.jsonl and keeps the command's
output, its trace and pictures of the sandbox before and after in ../tmp/runs/long/.
"""

import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from long_tasks import Context, Program, Task, convert_template, make_tasks

from wingsuit.engine import Engine

DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
WINGSUIT = str(Path(__file__).resolve().parent.parent / ".venv/bin/wingsuit")
OUT = Path(__file__).resolve().parent.parent / "tmp/runs/long"
STAGE = Path(os.environ["XDG_RUNTIME_DIR"])
HOME = STAGE / "home"
PORT = os.environ["PORT"]
LIBREOFFICE_FIRST_RUN_DONE = """<?xml version="1.0" encoding="UTF-8"?>
<oor:items xmlns:oor="http://openoffice.org/2001/registry" xmlns:xs="http://www.w3.org/2001/XMLSchema" \
xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">
<item oor:path="/org.openoffice.Office.Common/Misc"><prop oor:name="FirstRun" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Office.Common/Misc"><prop oor:name="ShowTipOfTheDay" oor:op="fuse"><value>false</value></prop></item>
<item oor:path="/org.openoffice.Setup/Product"><prop oor:name="ooSetupLastVersion" oor:op="fuse"><value>26.8</value></prop></item>
<item oor:path="/org.openoffice.Setup/Office"><prop oor:name="ooSetupInstCompleted" oor:op="fuse"><value>true</value></prop></item>
</oor:items>
"""
PHASES = ("picture", "planner", "first_line", "tail", "acting", "waited", "read", "settle")


def main() -> None:
    """Run each named task RUNS times, the tasks taking turns, and print one line per run."""
    arguments, extra = sys.argv[1:], []
    if "--" in arguments:
        arguments, extra = arguments[: arguments.index("--")], arguments[arguments.index("--") + 1 :]
    label, names = arguments[0], arguments[2:]
    first, _, last = arguments[1].rpartition("-")
    runs = range(int(first or 1), int(last) + 1)
    OUT.mkdir(parents=True, exist_ok=True)
    convert_template(STAGE)
    tasks = make_tasks(port=PORT, home=HOME)
    for run in runs:
        for name in names:
            record = run_once(tasks[name], label=label, run=run, extra=extra)
            with (OUT / "runs.jsonl").open("a") as runs_file:
                runs_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(summarize(record), flush=True)


def run_once(task: Task, *, label: str, run: int, extra: list[str]) -> dict:
    """Prepare a fresh sandbox for `task`, run the command on it and return everything measured, the truth included."""
    name = f"{label}-{task.name}-{run}"
    socket = open_programs(task)
    _save_picture(socket, OUT / f"{name}-start.png")
    before = len(_read_log())
    trace = OUT / f"{name}.json"
    trace.unlink(missing_ok=True)
    command = [WINGSUIT, "--display", "agentdesk", "--trace", str(trace), "--confirm-timeout", "5", *extra, task.text]
    started = time.monotonic()
    process = subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    lines: queue.Queue[tuple[float, str]] = queue.Queue()
    threading.Thread(target=lambda: [lines.put((time.monotonic(), line.rstrip())) for line in process.stdout], daemon=True).start()
    transcript, answered = [], 0
    while process.poll() is None or not lines.empty():
        try:
            at, line = lines.get(timeout=0.2)
        except queue.Empty:
            continue
        transcript.append(f"[{at - started:6.2f}] {line}")
        if "Confirm:" in line:
            process.stdin.write("y\n")
            process.stdin.flush()
            answered += 1
    wall = time.monotonic() - started
    time.sleep(2.0)  # programs write their files and settings a moment after the last input
    try:
        correct, truth = task.check(Context(home=HOME, events=_read_log()[before:]))
    except (OSError, ValueError, KeyError) as error:
        correct, truth = False, f"could not read the result: {error!r}"
    _save_picture(socket, OUT / f"{name}-end.png")
    (OUT / f"{name}.txt").write_text("\n".join([repr(task.text), *transcript]) + "\n")
    report = json.loads(trace.read_text()) if trace.exists() else {}
    looks = report.get("looks", [])
    return {
        "label": label, "task": task.name, "run": run, "exit": process.returncode, "wall": round(wall, 2),
        "correct": correct, "truth": truth, "answered": answered,
        "seconds": report.get("seconds"), "first": report.get("first"), "looks": report.get("turns"),
        "steps": report.get("steps"), "verified": report.get("verified"), "check": report.get("check"),
        "check_seconds": report.get("check_seconds"), "repairs": report.get("repairs"), "result": report.get("result"),
        "phases": {phase: round(sum(look.get(phase, 0.0) for look in looks), 3) for phase in PHASES},
        "per_look": [{**{phase: round(look.get(phase, 0.0), 3) for phase in PHASES}, "steps": look["steps"]} for look in looks],
        "extra": extra,
    }


def open_programs(task: Task) -> str:
    """Restart agentdesk with a clean home and profiles, open the task's programs where they belong, return the socket."""
    subprocess.run([*DESK, "stop"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    shutil.rmtree(HOME, ignore_errors=True)
    HOME.mkdir()
    shutil.rmtree(STAGE / "data/agentdesk/profiles", ignore_errors=True)
    libreoffice = STAGE / "cfg/libreoffice/4/user"
    shutil.rmtree(libreoffice.parent.parent, ignore_errors=True)
    libreoffice.mkdir(parents=True)
    (libreoffice / "registrymodifications.xcu").write_text(LIBREOFFICE_FIRST_RUN_DONE)
    task.prepare(HOME)
    environment = {**os.environ, "HOME": str(HOME)}
    subprocess.run([*DESK, "start"], check=True, stdout=subprocess.DEVNULL, env=environment)
    for program in task.programs:
        subprocess.run([*DESK, "open", "--cmd", program.command], check=True, stdout=subprocess.DEVNULL)
        _wait_for_window(program.window)
        _place(program)
    with open(STAGE / "agentdesk/state.json") as state:
        socket = json.load(state)["socket"]
    engine = Engine(socket)
    time.sleep(1.0)
    engine.settle(quiet_ms=1000, first_ms=1000, cap_ms=10000)
    engine.close()
    return socket


def summarize(record: dict) -> str:
    """Say in one line how a run went."""
    phases = ", ".join(f"{phase} {seconds:.1f}" for phase, seconds in record["phases"].items())
    return (
        f"{record['label']} {record['task']} {record['run']}: {'CORRECT' if record['correct'] else 'WRONG'} "
        f"({record['truth']}) | exit {record['exit']}, {record['seconds'] or 0:.2f} s, {record['looks']} looks, "
        f"{record['steps']} steps, check {record['verified']} ({record['check']}) | {phases}"
    )


def _wait_for_window(window: str) -> None:
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        listed = subprocess.run([*DESK, "windows"], check=False, capture_output=True, text=True).stdout.lower()
        if window in listed:
            return
        time.sleep(0.3)
    raise RuntimeError(f"no {window} window opened")


def _place(program: Program) -> None:
    """Maximize the program's window or put it in its place, retrying while a splash window comes and goes."""
    if program.place is None:
        actions = [["maximize", program.window]]
    else:
        x, y, width, height = program.place
        actions = [
            ["resize", program.window, "--width", str(width), "--height", str(height)],
            ["move", program.window, "--x", str(x), "--y", str(y)],
        ]
    for attempt in range(8):
        time.sleep(1.0)
        _unmaximize(program.window)
        done = [
            subprocess.run([*DESK, "windows", *action], check=False, capture_output=True) for action in actions
        ]
        if all(result.returncode == 0 for result in done) and attempt:
            return
    raise RuntimeError(f"could not place the {program.window} window")


def _unmaximize(window: str) -> None:
    """Undo the maximized state that LibreOffice asks for, which keeps agentdesk from moving or resizing the window."""
    with open(STAGE / "agentdesk/state.json") as state:
        instance = json.load(state)["instance"]
    listed = subprocess.run(["hyprctl", "-i", instance, "-j", "clients"], check=True, capture_output=True, text=True)
    clients = json.loads(listed.stdout)
    for client in clients:
        if client["fullscreen"] and window in (client["class"] + client["title"]).lower():
            unset = f'hl.dispatch(hl.dsp.window.fullscreen({{window="address:{client["address"]}", mode="maximized", action="unset"}}))'
            subprocess.run(["hyprctl", "-i", instance, "eval", unset], capture_output=True, check=False)


def _save_picture(socket: str, path: Path) -> None:
    engine = Engine(socket)
    engine.frame().image().save(path)
    engine.close()


def _read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


if __name__ == "__main__":
    main()
