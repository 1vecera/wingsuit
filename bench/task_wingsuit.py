"""Time the wingsuit driver on the same booking task, on agentdesk's own desktop. Run inside the private stage.

`task_wingsuit.py [MODEL] [--fresh] [--no-check]`; JUDGE picks the model that checks the result, opus by default.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request

from wingsuit.check import PROMPT as CHECK_PROMPT
from wingsuit.driver import PROMPT, Claude, Driver
from wingsuit.engine import Engine
from wingsuit.inkling import Inkling
from wingsuit.steps import parse

PORT, MODEL = os.environ.get("PORT", "8792"), sys.argv[1] if len(sys.argv) > 1 else "opus"
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
TASK = (
    "In the browser that is already open, book a table for Jana Nováková, 4 guests, on 2026-12-19, on the terrace, "
    "with the kitchen note 'One guest is vegan', and an email reminder. Finish the booking; it is already confirmed."
)
if "--fresh" in sys.argv:
    subprocess.run([*DESK, "stop"], check=False)
    time.sleep(1)
subprocess.run([*DESK, "start"], check=True)
page = f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/task"
subprocess.run([*DESK, "open", "--cmd", page], check=False)
time.sleep(4)
subprocess.run([*DESK, "windows", "maximize"], check=False)
with open(os.path.join(os.environ["XDG_RUNTIME_DIR"], "agentdesk/state.json")) as state:
    engine = Engine(json.load(state)["socket"])
brain = Inkling(engine.size) if MODEL == "inkling" else Claude(PROMPT.format(width=engine.size[0], height=engine.size[1]), model=MODEL)
judge = None if "--no-check" in sys.argv else Claude(CHECK_PROMPT, model=os.environ.get("JUDGE", "opus"))
started = time.time()
report = Driver(engine, parse, brain).run(TASK, judge=judge)
print("seconds", round(report.seconds, 2), "first", round(report.first, 2), "turns", report.turns, "steps", report.steps, "|", report.result)
print("check", report.verified, round(report.check_seconds, 2), "s,", report.repairs, "repairs |", report.check)
print("\n".join(report.log))
brain.close()
if judge:
    judge.close()
engine.close()
log = json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))
booked = [event for event in log if event["k"] == "booked" and event["t"] > time.time() - report.seconds - 5]
wanted = {"name": "Jana Nováková", "guests": "4", "date": "2026-12-19", "terrace": "true", "note": "One guest is vegan", "mail": "true"}
landed = f"booked {booked[-1]['t'] - started:.2f} s after the start" if booked else "nothing booked"
print("CORRECT" if len(booked) == 1 and wanted.items() <= booked[0].items() else "WRONG", landed, booked)
