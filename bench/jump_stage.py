"""A desktop that jumps under a running task: is the work put back, and is a desktop shortcut refused?

Run it through run.sh on a stage from real_up.sh: `STAGE=/tmp/x PORT=n bench/run.sh jump_stage.py`. It adds a second
screen, `DP-1` at 2560x1440 left of the first, as in a real two-screen layout, opens a terminal on each screen, and
works on DP-1 through `Hands` with an `Anchor`, as `wingsuit live` does. Then, with real Hyprland dispatches:

1. a click while nothing moves: no note, no dispatch;
2. the focus goes to the terminal on the other screen (what Alt+Tab did in a real session) and the next step is a
   key: the focus is back on DP-1's terminal before the key is sent, and the step's note says so;
3. DP-1 is switched to another workspace during a step (an app that asks for attention): put back the same way;
4. `key super+shift+b` and `key alt+Tab`: refused with a note and nothing sent; `key ctrl+l` goes through.

Each put-back is timed, which is what a step pays for the check, and so is a check that finds nothing moved. It
touches only the stage's Hyprland.
"""

import json
import subprocess
import time

from wingsuit.anchor import Anchor
from wingsuit.controls import Hands
from wingsuit.desktop import HyprDesktop
from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland
from wingsuit.steps import parse

SECOND = "DP-1"
LAYOUT = "hl.monitor({output='DP-1', mode='2560x1440@60', position='-2560x0', scale='1'})"


def main() -> None:
    hyprland = Hyprland()
    _add_second_screen()
    first = next(m["name"] for m in _monitors() if m["name"] != SECOND)
    for window in hyprland.windows():
        hyprland.close(window.address)
    time.sleep(1)
    here = _open_terminal(hyprland, SECOND)
    there = _open_terminal(hyprland, first)
    _focus_monitor(hyprland, SECOND)
    print(f"terminals: {here} on {SECOND}, {there} on {first}; the work is on {SECOND}")
    engine = Engine(output=SECOND)
    desktop = HyprDesktop(hyprland, apps=None, hands=engine, output=SECOND)
    anchor = Anchor(desktop)
    hands = Hands(engine, task="draw a flower", anchor=anchor)
    anchor.hold()
    started = desktop.place()
    print(f"held: workspace {started.workspace}, window {started.focused}")

    quiet = hands.flow(parse("click 600 600"), engine.frame())
    print(f"1. nothing moved: ok={quiet.ok} note={quiet.note!r}")

    hyprland.focus(there)
    time.sleep(0.3)
    print(f"   the focus now: {desktop.place().focused} (the other screen's terminal)")
    began = time.monotonic()
    jumped = hands.flow(parse("key ctrl+a"), engine.frame())
    print(f"2. focus on another screen, then a key: note={jumped.note!r}")
    print(f"   back on {desktop.place().focused}: {desktop.place().focused == here}; the step took {(time.monotonic() - began) * 1000:.0f} ms")

    hyprland.show_workspace(9)
    time.sleep(0.3)
    print(f"   {SECOND} shows workspace {desktop.place().workspace}")
    began = time.monotonic()
    moved = hands.flow(parse("click 600 600"), engine.frame())
    print(f"3. workspace switched: note={moved.note!r}")
    print(f"   {SECOND} shows workspace {desktop.place().workspace} again: {desktop.place().workspace == started.workspace}; {(time.monotonic() - began) * 1000:.0f} ms")

    before = len(hyprland.windows())
    for line in ("key super+shift+b", "key alt+Tab", "key ctrl+l"):
        outcome = hands.flow(parse(line), engine.frame())
        print(f"4. {line}: ok={outcome.ok} {outcome.note[:110]!r}")
    time.sleep(0.5)
    print(f"   windows before {before}, after {len(hyprland.windows())}; the focus is on {desktop.place().focused}")
    began = time.perf_counter()
    for _ in range(200):
        anchor.check()
    print(f"5. a check with nothing moved costs {(time.perf_counter() - began) / 200 * 1000:.2f} ms")
    engine.close()


def _open_terminal(hyprland: Hyprland, monitor: str) -> str:
    _focus_monitor(hyprland, monitor)
    known = {window.address for window in hyprland.windows()}
    hyprland.run("foot")
    for _ in range(50):
        time.sleep(0.2)
        new = [window.address for window in hyprland.windows() if window.address not in known]
        if new:
            return new[0]
    raise SystemExit(f"no terminal opened on {monitor}")


def _focus_monitor(hyprland: Hyprland, name: str) -> None:
    hyprland._dispatch(lua=f'hl.dsp.focus({{ monitor = "{name}" }})', classic=f"focusmonitor {name}")
    time.sleep(0.4)


def _add_second_screen() -> None:
    if SECOND not in [monitor["name"] for monitor in _monitors()]:
        subprocess.run(["hyprctl", "output", "create", "headless", SECOND], check=True, capture_output=True)
    subprocess.run(["hyprctl", "eval", LAYOUT], check=True, capture_output=True)
    for _ in range(50):
        if any(m["name"] == SECOND and m["x"] == -2560 and m["width"] == 2560 for m in _monitors()):
            return
        time.sleep(0.2)
    raise SystemExit("the second screen did not take its place")


def _monitors() -> list[dict]:
    return json.loads(subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, check=True).stdout)


if __name__ == "__main__":
    main()
