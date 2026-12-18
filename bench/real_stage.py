"""Look at and prepare the stage that real_up.sh started: real_stage.py open COMMAND | shot FILE | picture FILE | windows.

Run through as_terminal.sh, so that it finds the stage's Hyprland as wingsuit does. `shot` keeps the output's full
resolution; `picture` saves what the planner is shown.
"""

import json
import sys

from PIL import Image

from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland


def main() -> None:
    action, *rest = sys.argv[1:]
    if action == "open":
        Hyprland().run(" ".join(rest))
    elif action == "windows":
        for window in Hyprland().windows():
            print(window)
    elif action == "layers":
        print(json.dumps(json.loads(Hyprland().request("j/layers")), indent=1))
    elif action in ("shot", "picture"):
        engine = Engine()
        frame = engine.frame()
        height, width = frame.raw.shape[:2]
        full = Image.frombuffer("RGB", (width, height), frame.raw, "raw", frame.order, width * 4, 1)
        (full if action == "shot" else frame.image()).save(rest[0])
        print(f"output {width}x{height}, picture {engine.size[0]}x{engine.size[1]}")
        engine.close()


if __name__ == "__main__":
    main()
