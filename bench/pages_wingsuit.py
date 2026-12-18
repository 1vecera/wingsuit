"""Run the one-screen test pages through the whole prototype: pages_wingsuit.py MODEL RUNS [PAGE ...].

Run inside the private stage. JUDGE picks the model that checks each result, opus by default, or none.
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

PORT, MODEL, RUNS = os.environ["PORT"], sys.argv[1], int(sys.argv[2])
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
WAITING = {f"k{n}": True for n in (1041, 1044, 1046, 1049, 1051, 1054)}
TASKS = {
    "booking": (
        "Book a double room for Jana Malá, jana@example.com, phone 777123456, arriving 2026-12-20 for 3 nights, "
        "with breakfast and parking.",
        {"name": "Jana Malá", "email": "jana@example.com", "phone": "777123456", "arrive": "2026-12-20", "nights": "3",
         "room": "double", "breakfast": True, "parking": True, "booked": 1},
    ),
    "settings": (
        "Turn on Bluetooth and night light, turn off location services, then apply.",
        {"bt": True, "night": True, "loc": False, "applied": 1},
    ),
    "orders": ("Select every order on this page that is waiting, then mark them as paid.", {**WAITING, "paid": 1}),
}


def read_log() -> list[dict]:
    return json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log"))


JUDGE = os.environ.get("JUDGE", "opus")
for page in sys.argv[3:] or TASKS:
    task, wanted = TASKS[page]
    for _ in range(RUNS):
        subprocess.run([*DESK, "stop"], check=False)
        time.sleep(1)
        subprocess.run([*DESK, "start"], check=True)
        window = f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/pages/{page}"
        subprocess.run([*DESK, "open", "--cmd", window], check=False, stdout=subprocess.DEVNULL)
        time.sleep(4)
        subprocess.run([*DESK, "windows", "maximize"], check=False, stdout=subprocess.DEVNULL)
        with open(os.path.join(os.environ["XDG_RUNTIME_DIR"], "agentdesk/state.json")) as state:
            engine = Engine(json.load(state)["socket"])
        brain, before = Inkling(engine.size) if MODEL == "inkling" else Claude(PROMPT.format(width=engine.size[0], height=engine.size[1]), model=MODEL), len(read_log())
        judge = None if JUDGE == "none" else Claude(CHECK_PROMPT, model=JUDGE)
        time.sleep(float(os.environ.get("PAUSE", "1.5")))
        driver = Driver(engine, parse, brain)
        try:
            report = driver.run(f"{task} I have already confirmed it.", judge=judge)
        except RuntimeError as error:
            print(page, "NO RESULT", error, flush=True)
            engine.close()
            continue
        time.sleep(0.3)
        states = [json.loads(event["s"]) for event in read_log()[before:] if event["k"] == "state"]
        got = {key: value for key, value in states[-1].items() if value is not False or key == "loc"} if states else {}
        verdict = "CORRECT" if got == wanted else f"WRONG {got}"
        print(f"{page:9} {report.seconds:.2f} s, first {report.first:.2f}, {report.turns} looks, {report.steps} steps {verdict}", flush=True)
        print(f"          check {report.verified} in {report.check_seconds:.2f} s, {report.repairs} repairs: {report.check}", flush=True)
        if got != wanted or report.verified is not True:
            print("   ", " | ".join(report.log)[:2000], flush=True)
        brain.close()
        if judge:
            judge.close()
        engine.close()
