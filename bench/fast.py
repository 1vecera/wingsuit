"""Click the same ten targets as base.py through Engine.act and report the times.

Run inside the stage: `. bench/env.sh; PORT=8793 python bench/fast.py wayland-1 wayland-2`.
"""

import json
import os
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.request
from contextlib import contextmanager

from wingsuit.engine import Engine
from wingsuit.steps import parse

PORT = os.environ.get("PORT", "8791")


def read_events(kind):
    """Return the page's events of one kind."""
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log") as reply:
        return [event for event in json.load(reply) if event["k"] == kind]


@contextmanager
def open_browser(display, url):
    """Run Chromium as an app window with a throwaway profile on one display."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        command = [
            "chromium",
            "--disable-extensions",
            "--ozone-platform=wayland",
            "--no-first-run",
            "--start-fullscreen",
        ]
        command += ["--password-store=basic", f"--app={url}", f"--user-data-dir={profile}"]
        environment = {**os.environ, "WAYLAND_DISPLAY": display}
        browser = subprocess.Popen(command, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            yield
        finally:
            browser.terminate()
            browser.wait(10)


def time_clicks(display, count=10):
    """Click `count` targets on one display and print the milliseconds each needed."""
    before = len(read_events("placed"))
    with open_browser(display, f"http://127.0.0.1:{PORT}/"):
        while len(read_events("placed")) == before:
            time.sleep(0.1)
        time.sleep(2)
        engine = Engine(display)
        calls, hits = [], []
        for _ in range(count):
            target = read_events("placed")[-1]
            left, top = engine.size[0] - int(target["w"]), engine.size[1] - int(target["h"])
            step = parse(f"click {int(float(target['x'])) + left} {int(float(target['y'])) + top}")
            started = time.time()
            result = engine.act(step)
            calls.append((time.time() - started) * 1000)
            time.sleep(0.05)
            hits += [(event["t"] - started) * 1000 for event in read_events("hit") if event["t"] > started][:1]
            print(f"  {step.line:16} {calls[-1]:6.1f} ms  changed={result.changed} region={result.region}")
            time.sleep(float(os.environ.get("PAUSE", "0.2")))
        started = time.perf_counter()
        picture = engine.frame().jpeg()
        encoded = (time.perf_counter() - started) * 1000
        engine.close()
    print(
        f"{display} {engine.size[0]}x{engine.size[1]}: median call {statistics.median(calls):.0f} ms, "
        f"to pointerdown {statistics.median(hits) if hits else float('nan'):.0f} ms, hits {len(hits)}/{count}, "
        f"frame as JPEG {encoded:.0f} ms {len(picture) // 1024} KB"
    )


if __name__ == "__main__":
    for name in sys.argv[1:] or ["wayland-1", "wayland-2"]:
        time_clicks(name)
