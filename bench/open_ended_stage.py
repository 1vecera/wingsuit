"""An open-ended request on a real document, with the real planner: does it stop on its own with a plain line?

Run it through run.sh on a stage from real_up.sh: `STAGE=/tmp/x PORT=n bench/run.sh open_ended_stage.py [LOOKS|plain]`;
`plain` gives the words alone and 15 looks, as a real session did. It
opens a Writer document of four short lines in LibreOffice, then gives Claude Opus the words "Now make it pretty." the
way `wingsuit live` does after Gemini found them open-ended: the task with the note that it has no clear end and
LOOKS looks (6 by default), the session's memory below it, and the same driver, hands and prompt. Without the note and
with the earlier turn limit, the same words ran 15 looks and ended with "stopped after 15 turns".
Uses one Opus planner run; it prints each look, each step with its note, and how it ended.
"""

import os
import sys
import time
from pathlib import Path

from wingsuit.controls import Hands
from wingsuit.driver import PROMPT, Claude, Driver
from wingsuit.engine import Engine
from wingsuit.hyprland import Hyprland
from wingsuit.live import OPEN_ENDED_LOOKS, OPEN_ENDED_NOTE
from wingsuit.memory import Memory
from wingsuit.planning import OUT_OF_LOOKS
from wingsuit.steps import parse
from wingsuit.voice import LIVE_NOTE, _context_note

DOCUMENT = Path(__file__).resolve().parent / "pages/notes.fodt"


def main() -> None:
    plain = sys.argv[1:] == ["plain"]
    looks = 15 if plain else int(sys.argv[1]) if len(sys.argv) > 1 else OPEN_ENDED_LOOKS
    hyprland = Hyprland()
    for window in hyprland.windows():
        hyprland.close(window.address)
    time.sleep(1)
    profile = Path(os.environ["XDG_RUNTIME_DIR"]) / "lo-profile"
    hyprland.run(f"soffice -env:UserInstallation=file://{profile} --nologo --norestore --writer {DOCUMENT}")
    for _ in range(120):
        time.sleep(0.5)
        if any("notes" in window.title.lower() for window in hyprland.windows()):
            break
    else:
        raise SystemExit("Writer did not open")
    time.sleep(4)
    engine = Engine()
    memory = Memory()
    entry = memory.begin("Type the title and three lines about my favorite things.")
    memory.finish(entry, "Typed a title and three lines on the page.")
    task = "Now make it pretty." if plain else f"Now make it pretty. {OPEN_ENDED_NOTE.format(looks=looks)}"
    note = _context_note(_Quiet(), memory, engine.screen_name)
    brain = Claude(PROMPT.format(width=engine.size[0], height=engine.size[1]) + "\n" + LIVE_NOTE, model="opus", effort="low")
    hands = Hands(engine, task=task)
    shown: list[str] = []
    driver = Driver(
        hands, parse, brain, max_turns=looks, on_step=shown.append,
        watch=lambda event, **fields: print(f"  {event} {fields.get('line', fields.get('turn', ''))} {fields.get('note', '')}"[:150]),
    )
    began = time.monotonic()
    report = driver.run(f"{task}\n{note}")
    seconds = time.monotonic() - began
    result = OUT_OF_LOOKS.format(looks=report.turns, steps=report.steps) if report.out_of_looks else report.result
    print(f"\n{seconds:.1f} s, {report.turns} looks of {looks}, {report.steps} steps, out of looks: {report.out_of_looks}")
    print(f"the panel would say: {result}")
    brain.close()
    engine.close()


class _Quiet:
    """A desktop that knows nothing of the pointer, for the context note."""

    def pointer(self):
        return None


if __name__ == "__main__":
    main()
