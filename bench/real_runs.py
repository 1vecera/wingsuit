"""Run tasks the way a user does, on the stage made like an Omarchy desktop: real_runs.py LABEL RUNS TASK ... [-- ARGS].

Run through as_terminal.sh on a stage from real_up.sh, with PORT naming the page server. For each run it closes the
stage's windows, opens the task's programs, and then types what the README says into a shell: `cd` into the checkout
and `uv run wingsuit "TASK"`, with ARGS added and a trace. While the command works it keeps pictures of the whole
screen at full resolution, panel included. It reads the truth from the page server and appends one JSON line per run
to ../tmp/runs/real/runs.jsonl. TASK is `form`, the two-page booking form, or a long task from long_tasks.py.
"""

import json
import os
import queue
import shlex
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

from long_tasks import Context, Program, Task, make_tasks
from PIL import Image

from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland

CHECKOUT = Path(__file__).resolve().parent.parent
OUT = CHECKOUT / "tmp/runs/real"
STAGE = Path(os.environ["XDG_RUNTIME_DIR"])
PORT = os.environ["PORT"]
SHOTS = (0.6, 1.6)
"""Seconds after the start at which the whole screen is kept, to show the panel while the work goes on."""
FORM = "In the browser that is already open, book a table for Jana Nováková, 4 guests, on 2026-12-19, on the terrace, with the kitchen note 'One guest is vegan', and an email reminder. Finish the booking; it is already confirmed."
FORM_WANTED = {"name": "Jana Nováková", "guests": "4", "date": "2026-12-19", "terrace": "true", "note": "One guest is vegan", "mail": "true"}


def main() -> None:
    if not str(STAGE).startswith("/tmp/"):
        raise SystemExit("run this through as_terminal.sh on a stage")
    arguments, extra = sys.argv[1:], []
    if "--" in arguments:
        arguments, extra = arguments[: arguments.index("--")], arguments[arguments.index("--") + 1 :]
    label, runs, names = arguments[0], int(arguments[1]), arguments[2:]
    OUT.mkdir(parents=True, exist_ok=True)
    tasks = {**make_tasks(port=PORT, home=STAGE / "home"), "form": form_task()}
    for run in range(1, runs + 1):
        for name in names:
            record = run_once(tasks[name], label=label, run=run, extra=extra)
            with (OUT / "runs.jsonl").open("a") as runs_file:
                runs_file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(summarize(record), flush=True)


def form_task() -> Task:
    """Return the two-page booking form as a task."""
    command = f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/task"

    def check(context: Context) -> tuple[bool, str]:
        booked = [event for event in context.events if event["k"] == "booked"]
        fields = {key: value for key, value in booked[-1].items() if key != "t"} if booked else {}
        return len(booked) == 1 and FORM_WANTED.items() <= fields.items(), json.dumps(fields, ensure_ascii=False)

    return Task(name="form", text=FORM, programs=[Program(command=command, window="127.0.0.1")], prepare=lambda home: None, check=check)


def run_once(task: Task, *, label: str, run: int, extra: list[str]) -> dict:
    """Open the task's programs on a clean desktop, run the command as typed and return what it did and the truth."""
    name = f"{label}-{task.name}-{run}"
    open_programs(task)
    before = len(read_log())
    trace = OUT / f"{name}.json"
    trace.unlink(missing_ok=True)
    words = ["uv", "run", "wingsuit", "--trace", str(trace), "--confirm-timeout", "5", *extra, task.text]
    typed = f"cd {shlex.quote(str(CHECKOUT))} && {shlex.join(words)}"
    started = time.monotonic()
    process = subprocess.Popen(
        ["bash", "-c", typed], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    threading.Thread(target=keep_shots, args=(name, started), daemon=True).start()
    lines: queue.Queue[tuple[float, str]] = queue.Queue()
    threading.Thread(
        target=lambda: [lines.put((time.monotonic(), line.rstrip())) for line in process.stdout], daemon=True
    ).start()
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
    time.sleep(2.0)
    try:
        correct, truth = task.check(Context(home=STAGE / "home", events=read_log()[before:]))
    except (OSError, ValueError, KeyError) as error:
        correct, truth = False, f"could not read the result: {error!r}"
    (OUT / f"{name}.txt").write_text("\n".join([typed, *transcript]) + "\n")
    report = json.loads(trace.read_text()) if trace.exists() else {}
    looks = report.get("looks", [])
    phases = ("picture", "planner", "first_line", "acting", "waited", "read", "settle")
    return {
        "label": label, "task": task.name, "run": run, "exit": process.returncode, "wall": round(wall, 2),
        "correct": correct, "truth": truth, "answered": answered, "seconds": report.get("seconds"),
        "first": report.get("first"), "looks": report.get("turns"), "steps": report.get("steps"),
        "verified": report.get("verified"), "check": report.get("check"), "check_seconds": report.get("check_seconds"),
        "result": report.get("result"),
        "phases": {phase: round(sum(look.get(phase, 0.0) for look in looks), 3) for phase in phases},
        "picture_per_look": [round(look.get("picture", 0.0), 3) for look in looks],
        "extra": extra,
    }


def open_programs(task: Task) -> None:
    """Close every window on the stage, then open the task's programs and wait until the screen is still."""
    hyprland = Hyprland()
    for window in hyprland.windows():
        hyprland.close(window.address)
    wait_for(lambda: not hyprland.windows(), 10)
    task.prepare(STAGE / "home")
    for program in task.programs:
        hyprland.run(program.command)
        wait_for(lambda word=program.window: any(word in (w.app + w.title).lower() for w in hyprland.windows()), 30)
    engine = Engine()
    time.sleep(1.0)
    engine.settle(quiet_ms=1000, first_ms=1000, cap_ms=10000)
    engine.close()
    hyprland.close_connection()


def keep_shots(name: str, started: float) -> None:
    """Keep the whole screen at full resolution at each of SHOTS seconds after the start."""
    engine = Engine()
    try:
        for second in SHOTS:
            time.sleep(max(0.0, started + second - time.monotonic()))
            frame = engine.frame()
            height, width = frame.raw.shape[:2]
            image = Image.frombuffer("RGB", (width, height), frame.raw, "raw", frame.order, width * 4, 1)
            image.save(OUT / f"{name}-{second:.1f}s.png")
    finally:
        engine.close()


def wait_for(condition, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            raise RuntimeError("the stage did not get there in time")
        time.sleep(0.2)


def read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


def summarize(record: dict) -> str:
    phases = ", ".join(f"{phase} {seconds:.2f}" for phase, seconds in record["phases"].items())
    return (
        f"{record['label']} {record['task']} {record['run']}: {'CORRECT' if record['correct'] else 'WRONG'} | exit "
        f"{record['exit']}, {record['seconds'] or 0:.2f} s, first {record['first'] or 0:.2f}, {record['looks']} looks, "
        f"{record['steps']} steps, check {record['verified']} in {record['check_seconds'] or 0:.2f} s | {phases}"
    )


if __name__ == "__main__":
    main()
