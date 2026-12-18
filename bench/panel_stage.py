"""Film wingsuit's panel on the stage through every state, with no model: panel_stage.py FOLDER.

Run it through run.sh on a stage from real_up.sh, so that it draws on the stage's Hyprland at scale 2. It opens a
browser page as the work's window, then plays a scripted session into the live panel as the conductor and the planner
would: idle, a short request that is acted on and done, a request that runs on the planner and asks a question which
a second pointer answers with Yes, a dictation, words spoken while work runs and a Stop pressed on the panel, and the
same in bypass mode with its mark. FOLDER gets `panel.mp4`, the bottom of the screen at full resolution, a full
screenshot of each state, and `panel.json` with how soon the panel showed after his first word, twelve times (when it
committed its frame and when a captured frame showed it), which window had the keyboard before and after each press,
and the milliseconds each kind of frame took to draw.
"""

import inspect
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland
from wingsuit.live_panel import LivePanel
from wingsuit.panel import View
from wingsuit.steps import parse
from wingsuit.window import Window, find_buttons

FPS = 20
CROP = (1920, 760)
"""Device pixels filmed: the bottom centre of the screen, where the panel shows."""
PAGE = (Path(__file__).parent / "pages" / "booking.html").as_uri()
SHORT = ["Open", "Open the", "Open the term in all", "Open the terminal"]
BOOKING = ["Book", "Book the 14:00", "Book the 14:00 slot for", "Book the 14:00 slot for Jana"]
DICTATION = (
    "Write Hi Jana, thank you for the photos from Saturday, they came out really well and I would love to print two "
    "of them for the hallway. Could you send me the originals when you have a moment? I will bring the frames on "
    "Sunday, and we can hang them together."
)


def main() -> None:
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    hyprland = Hyprland()
    for window in hyprland.windows():
        hyprland.close(window.address)
    time.sleep(0.5)
    hyprland.run(f"chromium --disable-extensions --app={PAGE}")
    while not hyprland.windows():
        time.sleep(0.2)
    time.sleep(2)
    user = Engine()
    report: dict[str, object] = {"focus": [], "first shown ms": []}
    film = _Film(user, folder / "panel.mp4")
    film.start()
    try:
        for bypass in (False, True):
            _play(user, hyprland, folder, report, bypass=bypass)
    finally:
        film.stop()
    (folder / "panel.json").write_text(json.dumps(report, indent=1, ensure_ascii=False))
    print(json.dumps(report, indent=1, ensure_ascii=False))
    user.close()


def _play(user: Engine, hyprland: Hyprland, folder: Path, report: dict, *, bypass: bool) -> None:
    """Play one scripted session into a live panel, pressing its buttons with the user's pointer where it asks."""
    mode = "bypass" if bypass else "auto"
    presses: list[str] = []
    window = Window(on_press=presses.append, reserve=False, bypass=bypass, **_with_level())
    panel = LivePanel(window)
    shoot = lambda name: subprocess.run(["grim", str(folder / f"{mode}-{name}.png")], check=True)
    time.sleep(1.5)
    shoot("idle")
    panel.doing("", "listening")
    report["first shown ms"].append(_first_shown(user, window, lambda: panel.heard(SHORT[0])))
    _speak(panel, SHORT[1:], gap=0.3)
    shoot("hearing")
    time.sleep(0.6)
    panel.doing("Open Ghostty", "done")
    time.sleep(0.3)
    shoot("done")
    time.sleep(3.0)
    shoot("gone")
    if not bypass:
        panel.doing("", "listening")
        _speak(panel, BOOKING, gap=0.3)
        time.sleep(0.6)
        panel.doing(f"Working: {BOOKING[-1]}")
        time.sleep(0.4)
        shoot("working")
        for step in ("Click “14:00”", "Type “Jana Nováková”", "Click “Continue”"):
            panel.show(step)
            time.sleep(0.5)
        panel.ask("Send the booking confirmation to jana@example.com?", time.monotonic() + 30)
        time.sleep(1.5)
        shoot("asking")
        _press(user, hyprland, View(kind="asking", text="?", stop=True), "yes", report, presses, bypass=bypass)
        panel.show("Going on")
        time.sleep(0.4)
        panel.show("Click “Book”")
        time.sleep(0.5)
        panel.doing("Booked the 14:00 slot for Jana; the page says Booked. See you soon!", "done")
        time.sleep(4.5)
        panel.doing("", "listening")
        words = DICTATION.split()
        for count in range(1, len(words) + 1):
            panel.heard(" ".join(words[:count]))
            time.sleep(0.9 if words[count - 1].endswith((",", ".", "?")) else 0.18)
            if count == 30:
                shoot("dictation")
        time.sleep(1.2)
        panel.doing(f"Type “{' '.join(words[1:7])}…”", "done")
        time.sleep(3.5)
    panel.doing("", "listening")
    _speak(panel, ["Find", "Find the cheapest", "Find the cheapest flight to Lisbon"], gap=0.3)
    time.sleep(0.5)
    panel.doing("Working: Find the cheapest flight to Lisbon")
    for step in ("Click “Flights”", "Type “Lisbon”", "Press Return", "Scroll down"):
        panel.show(step)
        time.sleep(0.5)
    panel.doing("", "listening")
    _speak(panel, ["no", "no, the", "no, the cheapest"], gap=0.3)
    time.sleep(0.3)
    shoot("hearing-while-working")
    _press(user, hyprland, View(kind="working", stop=True), "stop", report, presses, bypass=bypass)
    panel.doing("Stopped", "stopped")
    time.sleep(0.4)
    shoot("stopped")
    time.sleep(5.0)
    shoot("end")
    if not bypass:
        for trial in range(10):
            panel.doing("", "listening")
            time.sleep(1.0)
            report["first shown ms"].append(_first_shown(user, window, lambda trial=trial: panel.heard(f"Open tab {trial}")))
            time.sleep(0.3)
        panel.doing("", "listening")
        time.sleep(1.0)
        report["draw ms"] = _time_frames(window)
    panel.close()
    report[f"{mode} presses"] = presses


LEVEL = [0.0]
"""The level of his voice that the panel is told, which `_time_frames` changes from one frame to the next."""


def _with_level() -> dict[str, object]:
    """Return the keyword that gives the window his voice's level, or nothing for a window that has no such thing."""
    return {"level": lambda: LEVEL[0]} if "level" in inspect.signature(Window).parameters else {}


def _speak(panel: LivePanel, partials: list[str], *, gap: float) -> None:
    for words in partials:
        panel.heard(words)
        time.sleep(gap)


def _first_shown(user: Engine, window: Window, start: object) -> dict[str, float]:
    """Call `start` and return the milliseconds until the panel committed a frame and until a captured frame showed it."""
    before = user.frame().raw
    height, width = before.shape[:2]
    patch = (slice(height - 140, height - 40), slice(width // 2 - 100, width // 2 + 100))
    drawn = window._shown_key
    started = time.monotonic()
    start()
    committed = seen = -1.0
    while time.monotonic() - started < 2 and seen < 0:
        if committed < 0 and window._shown_key != drawn:
            committed = round((time.monotonic() - started) * 1000, 1)
        if np.any(user.frame().raw[patch] != before[patch]):
            seen = round((time.monotonic() - started) * 1000, 1)
        time.sleep(0.001)
    return {"committed": committed, "seen": seen}


def _press(
    user: Engine, hyprland: Hyprland, view: View, button: str, report: dict, presses: list[str], *, bypass: bool
) -> None:
    """Press `button` with the user's pointer and note which window had the keyboard before and after."""
    before = json.loads(hyprland.request("j/activewindow")).get("class", "")
    box = find_buttons(view, output=user.size, bypass=bypass)[button]
    count = len(presses)
    user.flow(parse(f"click {(box[0] + box[2]) // 2} {(box[1] + box[3]) // 2}"), user.frame())
    deadline = time.monotonic() + 2
    while len(presses) == count and time.monotonic() < deadline:
        time.sleep(0.01)
    after = json.loads(hyprland.request("j/activewindow")).get("class", "")
    report["focus"].append({"pressed": button, "received": presses[count:], "keyboard before": before, "after": after})


class _Film:
    """Film the bottom centre of the stage's screen to MP4 through the engine, at FPS frames a second."""

    def __init__(self, engine: Engine, path: Path) -> None:
        self._engine, self._path = engine, path
        self._running = False
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self._running = True
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._thread.join()

    def _run(self) -> None:
        raw = self._engine.frame().raw
        height, width = raw.shape[:2]
        crop_width, crop_height = min(CROP[0], width), min(CROP[1], height)
        left = (width - crop_width) // 2
        size = f"{crop_width}x{crop_height}"
        command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr0", "-s", size]
        command += ["-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", str(self._path)]
        encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        due = time.monotonic()
        while self._running:
            frame = self._engine.frame().raw[height - crop_height :, left : left + crop_width]
            encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
            due += 1 / FPS
            time.sleep(max(0.0, due - time.monotonic()))
        encoder.stdin.close()
        encoder.wait()


def _time_frames(window: Window) -> dict[str, float]:
    """Draw breath frames, whole frames of new words and fading frames, and return the median milliseconds of each."""
    times: dict[str, list[float]] = {"breath frame": [], "voice frame": [], "new words frame": [], "fading frame": []}
    words = View(kind="hearing", text="Open Firefox and go to the news site")
    window._draw(words, now=time.monotonic() + 10)
    for index in range(40):
        started = time.perf_counter()
        window._draw(words, now=time.monotonic() + 10 + index * 0.05)
        times["breath frame"].append((time.perf_counter() - started) * 1000)
    if "level" in inspect.signature(Window).parameters:
        for index in range(40):
            LEVEL[0] = 0.15 + 0.7 * (index % 4) / 3
            started = time.perf_counter()
            window._draw(words, now=time.monotonic() + 15 + index * 0.05)
            times["voice frame"].append((time.perf_counter() - started) * 1000)
        LEVEL[0] = 0.0
    else:
        del times["voice frame"]
    for index in range(20):
        changed = View(kind="hearing", text=f"{words.text} and then {index}")
        started = time.perf_counter()
        window._draw(changed, now=time.monotonic() + 20)
        times["new words frame"].append((time.perf_counter() - started) * 1000)
    begun = time.monotonic() + 30
    window._draw(View(), now=begun)
    for index in range(1, 6):
        started = time.perf_counter()
        window._draw(View(), now=begun + index * 0.03)
        times["fading frame"].append((time.perf_counter() - started) * 1000)
    return {name: round(sorted(values)[len(values) // 2], 2) for name, values in times.items()}


if __name__ == "__main__":
    main()
