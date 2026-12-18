"""Run the driver on the stage with a recording as planner while a second engine, the user, takes the desktop over.

takeover_run.py: through run.sh on a stage. The recording's first turn writes a move, waits, then writes a click and a
done; the user moves his pointer in between. It prints the controls' lines, what the planner was told in its next turn
and how long the pause lasted.
"""

import io
import threading
import time
from collections.abc import Iterator

from wingsuit.controls import Controls, Hands
from wingsuit.driver import Driver
from wingsuit.engine import Engine
from wingsuit.steps import parse
from wingsuit.takeover import start


class Recording:
    def __init__(self) -> None:
        self.messages: list[str] = []
        self.turn = 0

    def lines(self, text: str, *jpegs: bytes) -> Iterator[str]:
        self.messages.append(text)
        self.turn += 1
        if self.turn == 1:
            yield "move 300 300"
            time.sleep(0.4)  # the user's pointer moves now
            yield "click 400 300"
            yield "type should not be typed"
            yield "done never reached"
        else:
            yield "click 410 310"
            yield "done after the pause"

    def interrupt(self) -> None:
        pass


def main() -> None:
    out = io.StringIO()
    controls = Controls(out=out, answers=None, timeout=3)
    watch = start(None, on_pause=controls.paused, on_resume=controls.resumed, on_escape=lambda: controls.stop("Esc twice"))
    engine, user = Engine(takeover=watch.takeover), Engine()
    watch.takeover.working = lambda: True
    brain = Recording()
    hands = Hands(engine)
    driver = Driver(hands, parse, brain, tell=controls.say, on_step=controls.show, ask=controls.ask)
    controls.on_stop = lambda: (hands.halt(), driver.stop())
    moved = []
    threading.Timer(0.2, lambda: (moved.append(time.monotonic()), [user.act(parse(f"move {500 + i * 9} {200 + i * 4}")) for i in range(5)])).start()
    started = time.monotonic()
    report = driver.run("take over test")
    print(out.getvalue(), end="")
    print("--- what the planner heard in its second turn:")
    print(brain.messages[1])
    print(f"--- {report.steps} steps, result {report.result!r}; total {time.monotonic() - started:.2f} s; "
          f"second look began {time.monotonic() - moved[0]:.2f} s after the user's first move")
    user.close(); engine.close(); watch.close()


main()
