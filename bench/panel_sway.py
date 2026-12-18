"""Picture the panel on a plain Sway desktop at scale 2, where no blur rule can reach it: panel_sway.py FOLDER.

Run it inside a Sway-only stage (`STAGE=/tmp/x STAGE_OUTPUT=3840x2400 bench/stage.sh`, then
`swaymsg output HEADLESS-1 scale 2`) with SWAYSOCK and WAYLAND_DISPLAY set to it. It opens `pages/backdrop.html` in
Chromium, then takes the same pictures of the bottom of the screen as `panel_look.py`: his words, work, a question
and the bypass mark. The panel has only its translucent glass and its drawn shadow there.
"""

import math
import subprocess
import sys
import time
from pathlib import Path

from wingsuit.live_panel import LivePanel
from wingsuit.window import Window

PAGE = (Path(__file__).parent / "pages" / "backdrop.html").as_uri()


def speech_level() -> float:
    now = time.monotonic()
    return max(0.0, min(1.0, 0.55 + 0.35 * math.sin(now * 2 * math.pi * 5) * math.sin(now * 1.3)))


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    subprocess.Popen(
        ["chromium", "--disable-extensions", "--ozone-platform=wayland", f"--app={PAGE}"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    time.sleep(5)
    for bypass in (False, True):
        window = Window(on_press=lambda name: None, reserve=False, bypass=bypass, level=speech_level)
        panel = LivePanel(window)
        mode = "bypass" if bypass else "auto"
        shoot = lambda name, mode=mode: subprocess.run(
            ["grim", "-g", "610,940 700x260", str(folder / f"{mode}-{name}.png")], check=True
        )
        time.sleep(1.0)
        panel.doing("", "listening")
        for words in ("Open", "Open the", "Open the terminal"):
            panel.heard(words)
            time.sleep(0.35)
        time.sleep(1.0)
        shoot("hearing")
        panel.doing("Working: Click “Terminal”")
        time.sleep(0.6)
        shoot("working")
        if not bypass:
            panel.ask("Close the other terminal first?", time.monotonic() + 30)
            time.sleep(1.0)
            shoot("asking")
        panel.doing("", "listening")
        time.sleep(3.0)
        window.close()
        time.sleep(0.4)


if __name__ == "__main__":
    main()
