"""Work on each of two screens of different scale, one at a negative x, and say where capture, clicks and panel land.

Run it through run.sh on a stage from real_up.sh, with PORT naming the page server. It adds a second output to the
stage's Hyprland, `DP-1` at 2560x1440, scale 1, left of the first at x = -2560 (the first, `WAYLAND-1`, is 3840x2400 at
scale 2), then for each screen in turn: puts the focus on it, opens `pages/clicks` there, starts an engine and a panel
on it by name, and clicks a grid of points of its picture. Each click's place on the page is read back in CSS pixels and
compared with where it was aimed; the pointer's place in Hyprland's layout is checked against the screen's corner plus
the point. It also says what `pick_screen` chooses with each screen focused, which layer of which monitor holds the
panel, and that a click on the panel is refused.
"""

import json
import os
import subprocess
import time
import urllib.request

from wingsuit.engine import KEPT_OUT, Engine
from wingsuit.hyprland import Hyprland, pick_screen
from wingsuit.steps import parse
from wingsuit.window import Window

PORT = os.environ["PORT"]
SECOND = "DP-1"
LAYOUT = "hl.monitor({output='DP-1', mode='2560x1440@60', position='-2560x0', scale='1'})"
GRID = [(dx, dy) for dx in (5, 301, 777, 1200, -6) for dy in (5, 233, 601, -6)]


def main() -> None:
    hyprland = Hyprland()
    _add_second_screen()
    names = [monitor["name"] for monitor in _monitors()]
    print("monitors:", [(m["name"], m["x"], m["y"], m["width"], m["height"], m["scale"]) for m in _monitors()])
    for name in names:
        _focus(hyprland, name)
        print(f"\nwith {name} focused, pick_screen chooses {pick_screen(None, None)}")
        _try(hyprland, name)


def _try(hyprland: Hyprland, name: str) -> None:
    for window in hyprland.windows():
        hyprland.close(window.address)
    time.sleep(1)
    hyprland.run(f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/pages/clicks")
    while not hyprland.windows():
        time.sleep(0.2)
    engine = Engine(output=name)
    panel = Window(on_press=lambda button: None, reserve=True, output=name)
    engine.keep_out(panel.box)
    time.sleep(2)
    engine.settle(quiet_ms=800, first_ms=800, cap_ms=8000)
    monitor = next(m for m in _monitors() if m["name"] == name)
    page = json.loads(hyprland.request("j/clients"))[0]
    (left, top), (width, height) = page["at"], page["size"]
    corner = (monitor["x"], monitor["y"])
    layers = json.loads(hyprland.request("j/layers"))
    held = [monitor_name for monitor_name, levels in layers.items() if "wingsuit" in json.dumps(levels)]
    raw = engine.frame().raw
    print(f"engine says: {engine.describe_screen()}; frame {raw.shape[1]}x{raw.shape[0]}, picture {engine.size}")
    print(f"page on monitor id {page['monitor']} at {left},{top} {width}x{height}; panel layer is on {held}")
    before = len(_read_log())
    points = [(left - corner[0] + (dx if dx > 0 else width + dx), top - corner[1] + (dy if dy > 0 else height + dy)) for dx, dy in GRID]
    cursor_errors = []
    for x, y in points:
        engine.act(parse(f"click {x} {y}"))
        placed = json.loads(hyprland.request("j/cursorpos"))
        cursor_errors.append((placed["x"] - (corner[0] + x), placed["y"] - (corner[1] + y)))
        time.sleep(0.05)
    refused = engine.act(parse(f"click {panel.box[0] + 20} {panel.box[1] + 30}"))
    time.sleep(0.5)
    clicks = [event for event in _read_log()[before:] if event["k"] == "click"]
    errors = [
        (float(c["x"]) - (x - (left - corner[0])), float(c["y"]) - (y - (top - corner[1])))
        for c, (x, y) in zip(clicks, points, strict=False)
    ]
    worst = max((abs(e) for pair in errors for e in pair), default=float("nan"))
    cursor = max(abs(e) for pair in cursor_errors for e in pair)
    print(f"{len(clicks)} of {len(points)} clicks landed on the page, the largest error {worst:.1f} CSS px;")
    print(f"the pointer stood within {cursor:.1f} layout px of the screen's corner {corner} plus the point")
    print(f"a click on the panel at {panel.box}: ok={refused.ok}, kept out={refused.note == KEPT_OUT}")
    panel.close()
    engine.close()


def _add_second_screen() -> None:
    if SECOND not in [monitor["name"] for monitor in _monitors()]:
        subprocess.run(["hyprctl", "output", "create", "headless", SECOND], check=True, capture_output=True)
    subprocess.run(["hyprctl", "eval", LAYOUT], check=True, capture_output=True)
    for _ in range(50):
        found = [m for m in _monitors() if m["name"] == SECOND and m["x"] == -2560 and m["width"] == 2560]
        if found:
            return
        time.sleep(0.2)
    raise SystemExit("the second screen did not take its place")


def _focus(hyprland: Hyprland, name: str) -> None:
    hyprland._dispatch(lua=f'hl.dsp.focus({{ monitor = "{name}" }})', classic=f"focusmonitor {name}")
    time.sleep(0.5)


def _monitors() -> list[dict]:
    return json.loads(subprocess.run(["hyprctl", "monitors", "-j"], capture_output=True, text=True, check=True).stdout)


def _read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


if __name__ == "__main__":
    main()
