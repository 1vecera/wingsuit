"""Record a desktop to MP4 through the engine: record.py DISPLAY OUT.mp4; stop with SIGTERM."""

import signal
import subprocess
import sys
import time

from wingsuit.engine import Engine

FPS = 20
running = True


def stop(*_: object) -> None:
    global running
    running = False


signal.signal(signal.SIGTERM, stop)
engine = Engine(sys.argv[1])
size = f"{engine.size[0]}x{engine.size[1]}"
command = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", size, "-r", str(FPS), "-i", "-"]
encoder = subprocess.Popen([*command, "-pix_fmt", "yuv420p", sys.argv[2]], stdin=subprocess.PIPE)
due = time.monotonic()
while running:
    encoder.stdin.write(engine.frame().pixels.tobytes())
    due += 1 / FPS
    time.sleep(max(0, due - time.monotonic()))
encoder.stdin.close()
encoder.wait()
