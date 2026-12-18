"""Check that typed text and keys arrive exactly in Chromium and in a GTK 4 window.

Run inside the stage: `. bench/env.sh; python bench/type.py wayland-1 wayland-2`.
"""

import http.server
import json
import os
import pathlib
import subprocess
import sys
import threading
import time
import urllib.parse
from contextlib import contextmanager
from typing import ClassVar

from fast import open_browser

from wingsuit.engine import Engine
from wingsuit.steps import parse

HERE = pathlib.Path(__file__).parent
CZECH = 'Příliš žluťoučký kůň, 10 × "ok"'
RARE = "Ελλάδα, Київ, 日本語, ½ ~^`'[]{}|\\<>@#$%&*"
LONG = " ".join(f"{i}. Nechť již hříšné saxofony ďáblů rozezvučí síň!" for i in range(20))


class Page(http.server.BaseHTTPRequestHandler):
    """Serve the typing page and keep the newest value of everything it reports."""

    seen: ClassVar[dict[str, str]] = {}
    newest: ClassVar[dict[str, int]] = {}
    keys: ClassVar[list[str]] = []
    lock = threading.Lock()

    def do_GET(self):
        """Answer with the page, or record an event."""
        url = urllib.parse.urlparse(self.path)
        if url.path == "/ev":
            event = dict(urllib.parse.parse_qsl(url.query, keep_blank_values=True))
            with Page.lock:  # requests run in parallel, so an older value may arrive last
                if int(event["n"]) > Page.newest.get(event["k"], -1):
                    Page.newest[event["k"]] = int(event["n"])
                    Page.seen[event["k"]] = event["v"]
            if event["k"] == "key":
                Page.keys.append(event["v"].replace("  ", "Space "))
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write((HERE / "typing.html").read_bytes())

    def log_message(self, *_):
        """Stay quiet."""


@contextmanager
def open_gtk(display, seen):
    """Run the GTK window on one display and copy what it prints into `seen`."""
    environment = {**os.environ, "WAYLAND_DISPLAY": display, "GDK_BACKEND": "wayland"}
    command = ["/usr/bin/python3", str(HERE / "typing_gtk.py")]
    window = subprocess.Popen(command, env=environment, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    threading.Thread(target=lambda: [seen.update(json.loads(line)) for line in window.stdout], daemon=True).start()
    try:
        yield
    finally:
        window.terminate()
        window.wait(10)


def check_app(engine, seen, *, text_at, field_at):
    """Type into both fields, compare what arrived and return the number of failures."""
    failures = 0

    def run(*lines):
        return [engine.act(parse(line)) for line in lines]

    def compare(what, kind, wanted):
        nonlocal failures
        deadline = time.monotonic() + 2
        while seen.get(kind) != wanted and time.monotonic() < deadline:
            time.sleep(0.02)
        ok = seen.get(kind) == wanted
        failures += not ok
        print(f"  {'ok  ' if ok else 'FAIL'} {what}" + ("" if ok else f": {seen.get(kind)!r}"))

    click = f"click {text_at[0]} {text_at[1]}"
    result = run(click, f"type {CZECH}")[-1]
    compare(f"Czech text, {result.ms:.0f} ms", "text", CZECH)
    if seen is Page.seen:
        odd = [key for key in Page.keys if not key.split()[1].startswith(("Key", "Digit", "Space", "Comma", "Quote"))]
        print(f"  key codes that are not plain letters, digits, comma, quote or space: {odd}")
    run("key ctrl+a", "type x")
    compare("ctrl+a replaces all", "text", "x")
    run("key Return", "type second", "key BackSpace")
    compare("Return and BackSpace", "text", "x\nsecon")
    run("key ctrl+a", "type " + RARE.replace("\\", "\\\\"))
    compare("characters outside the first keymap", "text", RARE)
    run("key ctrl+a", f"type {CZECH}")
    compare("Czech again after the swap", "text", CZECH)
    result = run("key ctrl+a", f"type {LONG}")[-1]
    compare(f"{len(LONG)} characters, {result.ms:.0f} ms", "text", LONG)
    run("key ctrl+a", "type one\\ntwo\\tthree" if seen is not Page.seen else "type one\\ntwo")
    compare("newline escape", "text", "one\ntwo\tthree" if seen is not Page.seen else "one\ntwo")
    run(f"click {field_at[0]} {field_at[1]}", f"type {CZECH}", "key Home", "type A", "key shift+End", "key ctrl+x")
    compare("Home, shift+End and ctrl+x", "field", "A")
    run("key ctrl+v", "key Return")
    compare("ctrl+v and Return submit", "submit", "A" + CZECH)
    return failures


def check_display(display, port):
    """Check both apps on one display."""
    failures = 0
    Page.seen.clear()
    Page.newest.clear()
    Page.keys.clear()
    with open_browser(display, f"http://127.0.0.1:{port}/"):
        _wait_ready(Page.seen)
        engine = Engine(display)
        print(f"{display} Chromium")
        failures += check_app(engine, Page.seen, text_at=(300, 150), field_at=(300, 340))
        engine.close()
    seen: dict[str, str] = {}
    with open_gtk(display, seen):
        _wait_ready(seen)
        engine = Engine(display)
        print(f"{display} GTK 4")
        failures += check_app(engine, seen, text_at=(300, 300), field_at=(300, 15))
        engine.close()
    return failures


def _wait_ready(seen):
    while "ready" not in seen:
        time.sleep(0.1)
    time.sleep(2)


if __name__ == "__main__":
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Page)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    sys.exit(sum(check_display(name, server.server_port) for name in sys.argv[1:] or ["wayland-1", "wayland-2"]))
