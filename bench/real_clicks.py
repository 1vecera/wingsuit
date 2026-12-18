"""Click a grid of points through the engine on the stage and read where each landed: real_clicks.py

Run through as_terminal.sh on a stage from real_up.sh, with PORT naming the page server. It opens a page that logs
every click's position in CSS pixels, clicks picture points across the screen, odd ones among them, and prints how
far each landed from where it was aimed. A point in wingsuit's own panel must be refused.
"""

import json
import os
import time
import urllib.request

from wingsuit.engine import KEPT_OUT, Engine
from wingsuit.hyprland import Hyprland
from wingsuit.steps import parse
from wingsuit.window import Window

PORT = os.environ["PORT"]


def main() -> None:
    hyprland = Hyprland()
    for window in hyprland.windows():
        hyprland.close(window.address)
    time.sleep(1)
    hyprland.run(f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/pages/clicks")
    while not hyprland.windows():
        time.sleep(0.2)
    engine = Engine()
    panel = Window(on_press=lambda name: None, reserve=True)
    engine.keep_out(panel.box)
    time.sleep(2)
    engine.settle(quiet_ms=800, first_ms=800, cap_ms=8000)
    page = json.loads(hyprland.request("j/clients"))[0]
    (left, top), (width, height) = page["at"], page["size"]
    before = len(read_log())
    points = [(left + dx, top + dy) for dx in (5, 301, 777, 1200, width - 6) for dy in (5, 233, 601, height - 6)]
    for x, y in points:
        engine.act(parse(f"click {x} {y}"))
        time.sleep(0.05)
    refused = engine.act(parse(f"click {panel.box[0] + 20} {panel.box[1] + 30}"))
    time.sleep(0.5)
    clicks = [event for event in read_log()[before:] if event["k"] == "click"]
    errors = [(float(c["x"]) - (x - left), float(c["y"]) - (y - top)) for c, (x, y) in zip(clicks, points, strict=False)]
    print(f"output {engine.frame().raw.shape[1]}x{engine.frame().raw.shape[0]}, picture {engine.size}, page at {left},{top} {width}x{height}")
    print(f"{len(clicks)} of {len(points)} clicks landed; largest error {max(abs(e) for pair in errors for e in pair):.1f} CSS px")
    for (x, y), (ex, ey) in zip(points, errors, strict=False):
        print(f"  aimed {x},{y} -> landed off by {ex:+.1f},{ey:+.1f}")
    print(f"a click on the panel at {panel.box}: ok={refused.ok}, note={refused.note!r}, kept out={refused.note == KEPT_OUT}")
    panel.close()
    engine.close()


def read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


if __name__ == "__main__":
    main()
