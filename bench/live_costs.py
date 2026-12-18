"""Measure where Python spends time in `wingsuit live`, part by part: STAGE=/tmp/x bench/run.sh live_costs.py.

Run inside a stage: Hyprland requests go to the stage's Hyprland, and the engine reads the stage's screen. Programs come
from this user's desktop entries as on a real desktop, read only.
"""

import base64
import json
import os
import queue
import statistics
import threading
import time
from pathlib import Path

import numpy as np

from wingsuit.catalogue import FileIndex, load_apps
from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland
from wingsuit.intent import Situation, Words, World, ask
from wingsuit.settle import find_change
from wingsuit.speech import CHUNK_BYTES, Gate

if not os.environ.get("XDG_RUNTIME_DIR", "").startswith("/tmp/"):
    raise SystemExit("run this inside a stage")
WORDS = [
    "Open the terminal.", "Switch to the browser.", "Search for weather in Prague.",
    "Write hi Peter, I will be, um, I will be a little bit late today because the train is delayed again.",
]


def measure(name: str, work, repeat: int) -> None:
    """Print the median and the 95th percentile of `work` in milliseconds."""
    times = []
    for _ in range(repeat):
        started = time.perf_counter()
        work()
        times.append((time.perf_counter() - started) * 1000)
    times.sort()
    print(f"{name:52} median {statistics.median(times):8.3f} ms   p95 {times[int(len(times) * 0.95) - 1]:8.3f} ms")


def main() -> None:
    home = Path.home()
    started = time.perf_counter()
    apps = load_apps(
        data_dirs=[str(home / ".local/share"), "/usr/local/share", "/usr/share"],
        config_dirs=[str(home / ".config"), "/etc/xdg"],
        terminal="xdg-terminal-exec",
    )
    print(f"{'read the desktop entries (once at start)':52} {(time.perf_counter() - started) * 1000:8.1f} ms, {len(apps.all)} programs")
    index = FileIndex(roots=[home])
    started = time.perf_counter()
    index._read()
    print(f"{'index the home folder (once, in the background)':52} {(time.perf_counter() - started) * 1000:8.1f} ms, {len(index.entries)} entries")
    hyprland = Hyprland()
    world = World(apps=apps, windows=hyprland.windows, files=index)
    asked = [Words(pieces=((0, words),), silence=0.4) for words in WORDS]
    measure("write the decision model's request (all bench words)", lambda: [ask(w, Situation(), world) for w in asked], 50)
    measure("find a file by name in the home index (word index)", lambda: index.find("faktura"), 200)
    wanted = {"faktur"}
    measure("the same by scanning every entry, as first written", lambda: [p for n, p in index.entries if wanted <= set(n)], 20)
    measure("Hyprland request j/clients over the socket", lambda: hyprland.request("j/clients"), 200)
    measure("Hyprland request j/activeworkspace", lambda: hyprland.request("j/activeworkspace"), 200)
    gate, sent = Gate(lambda chunk: None), []
    chunk = np.random.default_rng(1).integers(-3000, 3000, CHUNK_BYTES // 2, dtype=np.int16).tobytes()
    measure("gate one 50 ms audio chunk (RMS in pure Python)", lambda: gate.feed(chunk, 0.0), 2000)
    event = {"message_type": "input_audio_chunk", "audio_base_64": ""}
    measure("encode one chunk for Scribe (base64 + JSON)", lambda: json.dumps({**event, "audio_base_64": base64.b64encode(chunk).decode()}), 2000)
    answer = json.dumps({"message_type": "partial_transcript", "text": "Open GitHub and search for Hyprland."})
    measure("decode one Scribe answer (JSON)", lambda: json.loads(answer), 2000)
    hops = queue.Queue()
    delays = []

    def receive() -> None:
        while (item := hops.get()) is not None:
            delays.append((time.perf_counter() - item) * 1000)

    receiver = threading.Thread(target=receive)
    receiver.start()
    for _ in range(300):
        hops.put(time.perf_counter())
        time.sleep(0.002)
    hops.put(None)
    receiver.join()
    delays.sort()
    print(f"{'pass a transcript between threads, idle':52} median {statistics.median(delays):8.3f} ms   p95 {delays[284]:8.3f} ms")
    engine = Engine()
    width, height = engine.size
    rng = np.random.default_rng(2)
    old = rng.integers(0, 2**32, (height, width), dtype=np.uint32)
    new = old.copy()
    new[: height // 2] ^= 0x00FFFFFF
    measure(f"compare two {width}x{height} frames, half changed (per frame)", lambda: find_change(new, old, within=(0, 0, width, height), at=0.0, serial=1), 60)
    small = old.copy()
    small[100:140, 100:400] ^= 0x00FFFFFF
    measure("compare two frames, a small damaged box (per frame)", lambda: find_change(small, old, within=(90, 90, 410, 150), at=0.0, serial=1), 300)
    frame = engine.frame()
    measure("encode the screen as JPEG for the planner", lambda: frame.jpeg(), 30)
    stop = threading.Event()

    def busy() -> None:
        while not stop.is_set():
            find_change(new, old, within=(0, 0, width, height), at=0.0, serial=1)

    load = threading.Thread(target=busy)
    load.start()
    hops, delays = queue.Queue(), []
    receiver = threading.Thread(target=receive)
    receiver.start()
    for _ in range(300):
        hops.put(time.perf_counter())
        time.sleep(0.002)
    hops.put(None)
    receiver.join()
    stop.set()
    load.join()
    delays.sort()
    print(f"{'pass a transcript between threads, frames comparing':52} median {statistics.median(delays):8.3f} ms   p95 {delays[284]:8.3f} ms")
    engine.close()
    hyprland.close_connection()


main()
