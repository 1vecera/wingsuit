"""Picture the panel over a busy page state by state, and film a request spoken to it: panel_look.py FOLDER [LABEL].

Run it through run.sh on a stage from real_up.sh, so that it draws on the stage's Hyprland at scale 2. It opens
`pages/backdrop.html`, which has stripes, colour and big type behind the panel, then shows his words, a longer
dictation, work with Stop, a question, a result and the bypass mark, one `grim` picture each of the bottom of the
screen at full resolution. The panel's light and line follow a level that rises and falls like speech. Run it from a
checkout without the glass and it still works; the level is then not asked for.

BLUR=rule asks the stage's Hyprland to blur what lies behind the panel's layer, with the rule the README gives;
BLUR=rule+global also turns Hyprland's blur on. The film of a spoken request is
`live_runs.py`'s, with FILM=path.mp4, PAGE=backdrop and the same BLUR.
"""

import inspect
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import blur
from wingsuit.hyprland import Hyprland
from wingsuit.live_panel import LivePanel
from wingsuit.window import Window

PAGE = (Path(__file__).parent / "pages" / "backdrop.html").as_uri()
SHORT = ["Open", "Open the", "Open the terminal"]
LONG = (
    "Write Hi Jana, thank you for the photos from Saturday, they came out really well and I would love to print "
    "two of them for the hallway. Could you send me the originals when you have a moment?"
)


def speech_level() -> float:
    """Return a level that rises and falls like speech: syllables of about 0.2 s with a slow swell."""
    now = time.monotonic()
    return max(0.0, min(1.0, 0.55 + 0.35 * math.sin(now * 2 * math.pi * 5) * math.sin(now * 1.3) + 0.1 * math.sin(now * 9)))


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    blur.enable(os.environ.get("BLUR", ""))
    hyprland = Hyprland()
    for window in hyprland.windows():
        hyprland.close(window.address)
    time.sleep(0.5)
    hyprland.run(f"chromium --disable-extensions --app={PAGE}")
    while not hyprland.windows():
        time.sleep(0.2)
    time.sleep(2.5)
    kwargs = {"level": speech_level} if "level" in inspect.signature(Window).parameters else {}
    for bypass in (False, True):
        window = Window(on_press=lambda name: None, reserve=False, bypass=bypass, **kwargs)
        panel = LivePanel(window)
        mode = "bypass" if bypass else "auto"
        shoot = lambda name, mode=mode: _grim(folder / f"{mode}-{name}.png")
        time.sleep(1.0)
        panel.doing("", "listening")
        for words in SHORT:
            panel.heard(words)
            time.sleep(0.35)
        time.sleep(1.0)
        shoot("hearing")
        if not bypass:
            panel.doing("", "listening")
            time.sleep(0.5)
            words = LONG.split()
            for count in range(1, len(words) + 1):
                panel.heard(" ".join(words[:count]))
                time.sleep(0.12)
            time.sleep(1.0)
            shoot("dictation")
            panel.doing("Working: Book the 14:00 slot for Jana")
            time.sleep(0.6)
            shoot("working")
            panel.ask("Send the booking confirmation to jana@example.com?", time.monotonic() + 30)
            time.sleep(1.0)
            shoot("asking")
            panel.doing("Booked the 14:00 slot for Jana", "done")
            time.sleep(0.8)
            shoot("done")
        else:
            panel.doing("Working: Find the cheapest flight to Lisbon")
            time.sleep(0.6)
            shoot("working")
        panel.doing("", "listening")
        time.sleep(3.0)
        window.close()
        time.sleep(0.4)
    blur.disable()


def _grim(path: Path) -> None:
    """Take the bottom centre of the screen, 700 by 260 logical pixels, at full resolution: 1400 by 520 at scale 2."""
    subprocess.run(["grim", "-g", "610,940 700x260", str(path)], check=True)


if __name__ == "__main__":
    main()
