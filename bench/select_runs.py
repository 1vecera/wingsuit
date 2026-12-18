"""Try live mode's planner on selecting things: STAGE=/tmp/x bench/run.sh -u select_runs.py LABEL [N].

Inside a stage from real_up.sh or live_up.sh. It opens `pages/results.html` in Chromium, rests the pointer on the
second paragraph of its article, and gives live mode's planner, as `wingsuit live` builds it, the selection requests
of the bench. The page names its selection in its title, so the window title tells what got selected. Writes
`../tmp/runs/select/LABEL.jsonl` and a picture of the end of each run.
"""

import json
import os
import sys
import threading
import time
from pathlib import Path

from wingsuit.controls import Controls
from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland
from wingsuit.planning import PlannerWork
from wingsuit.steps import parse
from wingsuit.catalogue import load_apps
from wingsuit.desktop import HyprDesktop
from wingsuit.voice import _make_brain, _pointer_note

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tmp/runs/select"
PAGE = (Path(__file__).resolve().parent / "pages/results.html").as_uri()
TASKS = ["Select the second result.", "Select this paragraph.", "Select the, um, the whole first paragraph and copy it."]
if not os.environ.get("XDG_RUNTIME_DIR", "").startswith("/tmp/"):
    raise SystemExit("run this inside a stage")


class Quiet:
    def write(self, text: str) -> int:
        return len(text)

    def flush(self) -> None:
        pass


def main() -> None:
    label, rounds = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    OUT.mkdir(parents=True, exist_ok=True)
    engine, hyprland = Engine(None), Hyprland()
    flags = "--no-first-run --password-store=basic --disable-extensions --ozone-platform=wayland"
    if not any(w.app == "chromium" for w in hyprland.windows()):
        hyprland.run(f"chromium {flags} --new-window {PAGE}")
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline and not any(w.app == "chromium" for w in hyprland.windows()):
            time.sleep(0.2)
        time.sleep(3)
    steps: list[str] = []
    desktop = HyprDesktop(hyprland, apps=load_apps(data_dirs=["/usr/share"], config_dirs=[], terminal="foot -e"), hands=engine)
    work = PlannerWork(
        screen=engine,
        make_brain=lambda: _make_brain("claude", size=engine.size, model="opus", effort="low"),
        controls=Controls(out=Quiet(), answers=None, timeout=5.0),
        on_step=steps.append,
        context=(lambda: "") if label.startswith("before") else (lambda: _pointer_note(desktop)),
    )
    with (OUT / f"{label}.jsonl").open("a") as out:
        for round_number in range(rounds):
            for task in TASKS:
                reset(engine, hyprland)
                pointer = rest_pointer(engine)
                steps.clear()
                done = threading.Event()
                result: list[str] = []
                started = time.monotonic()
                work.start(task, lambda text: (result.append(text), done.set()))
                done.wait(90)
                engine.settle(quiet_ms=500, first_ms=500, cap_ms=4000)
                title = hyprland.windows()[0].title
                row = {
                    "label": label, "round": round_number, "task": task, "pointer": pointer, "steps": list(steps),
                    "result": result[0] if result else "", "title": title, "seconds": round(time.monotonic() - started, 2),
                }
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
                print(f"{task!r}: {title!r} in {row['seconds']} s; steps {steps}", flush=True)
                engine.frame().image().save(OUT / f"{label}-{round_number}-{TASKS.index(task)}.png")
    work.close()
    engine.close()


def reset(engine: Engine, hyprland: Hyprland) -> None:
    """Load the page again, unselected and scrolled to the top, and give its window the focus."""
    chromium = next(w for w in hyprland.windows() if w.app == "chromium")
    hyprland.focus(chromium.address)
    engine.flow(parse("key ctrl+l"), engine.frame())
    engine.flow(parse(f"type {PAGE}\\n"), engine.frame())
    time.sleep(1.5)
    engine.flow(parse("key Escape"), engine.frame())


def rest_pointer(engine: Engine) -> tuple[int, int]:
    """Move the pointer onto the second paragraph of the article, as a person would rest it there, and say where."""
    width, height = engine.size
    point = (width // 4, int(height * 0.605))
    engine.flow(parse(f"move {point[0]} {point[1]}"), engine.frame())
    time.sleep(0.3)
    return point


main()
