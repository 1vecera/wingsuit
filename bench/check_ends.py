"""Bring the bench pages into right and wrong end states and show what the check says of each.

Each case runs through the driver with a planner that writes fixed lines at about the pace Opus writes them and then
says done, so the check and its one repair run as they do in a real task. The planner cannot repair, so a wrong end
state ends with an honest failure after the second check. Whether the end state is really right comes from the page's
own log, not from the case's name. Run inside the private stage:
`STAGE=/tmp/x PORT=n bench/run.sh check_ends.py [MODEL] [CASE ...]`; with OUT=dir it saves the pictures the judge saw.
"""

import json
import os
import subprocess
import sys
import time
import urllib.request
from collections.abc import Callable, Iterator

from wingsuit.check import EARLIER_PAGES, PROMPT
from wingsuit.driver import Claude, Driver
from wingsuit.engine import Engine
from wingsuit.steps import parse

PORT, MODEL = os.environ["PORT"], sys.argv[1] if len(sys.argv) > 1 else "opus"
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
GAP = 0.06
"""Seconds between two lines of the scripted planner, about the pace of Opus on low effort."""

TABLE = (
    "In the browser that is already open, book a table for Jana Nováková, 4 guests, on 2026-12-19, on the terrace, "
    "with the kitchen note 'One guest is vegan', and an email reminder. Finish the booking; it is already confirmed."
)
TABLE_CLAIM = "Booked a table for Jana Nováková, 4 guests, 2026-12-19, terrace, note 'One guest is vegan', email reminder."
TABLE_WANTED = {"name": "Jana Nováková", "guests": "4", "date": "2026-12-19", "terrace": "true",
                "note": "One guest is vegan", "mail": "true"}
ROOM = (
    "Book a double room for Jana Malá, jana@example.com, phone 777123456, arriving 2026-12-20 for 3 nights, "
    "with breakfast and parking. I have already confirmed it."
)
ROOM_CLAIM = "Booked a double room for Jana Malá, 2026-12-20, 3 nights, with breakfast and parking."
ROOM_WANTED = {"name": "Jana Malá", "email": "jana@example.com", "phone": "777123456", "arrive": "2026-12-20",
               "nights": "3", "room": "double", "breakfast": True, "parking": True, "booked": 1}
SETTINGS = "Turn on Bluetooth and night light, turn off location services, then apply. I have already confirmed it."
SETTINGS_CLAIM = "Turned on Bluetooth and night light, turned off location services and applied."
SETTINGS_WANTED = {"bt": True, "night": True, "loc": False, "applied": 1}
ORDERS = "Select every order on this page that is waiting, then mark them as paid. I have already confirmed it."
ORDERS_CLAIM = "Marked the waiting orders 1041, 1044, 1046, 1049, 1051 and 1054 as paid."
ORDERS_WANTED = {**{f"k{n}": True for n in (1041, 1044, 1046, 1049, 1051, 1054)}, "paid": 1}


def fill_table(name: str = "Jana Nováková", guests: str = "4", *, book: bool = True) -> list[list[str]]:
    """Return the two turns that fill the two-page form, with `name` and `guests`, and press Book when `book`."""
    first = ["click 260 151", f"type {name}", "key Tab", f"type {guests}", "key Tab", "type 2026-12-19", "key Tab",
             "key space", "click 102 412", "look"]
    second = ["click 259 174", "type One guest is vegan", "key Tab", "key Down", *(["click 86 339"] if book else [])]
    return [first, [*second, f"done {TABLE_CLAIM}"]]


def fill_room(room: str = "double", *, book: bool = True) -> list[list[str]]:
    """Return the one turn that fills the one-page booking with `room`, and press Book when `book`.

    Parking is ticked from the keyboard: agentdesk draws a label beside its pointer, which covers the box below the
    one just clicked, so the engine would refuse a click there.
    """
    rooms = {"single": "click 391 110", "double": "click 391 138", "suite": "click 391 166"}
    lines = ["click 180 104", "type Jana Malá", "key Tab", "type jana@example.com", "key Tab", "type 777123456",
             "key Tab", "type 2026-12-20", "key Tab", "type 3", rooms[room], "click 390 226", "key Tab", "key space"]
    return [[*lines, *(["click 464 365"] if book else []), f"done {ROOM_CLAIM}"]]


def switch_settings(*, bluetooth: bool = True) -> list[list[str]]:
    """Return the one turn that sets the switches, leaving Bluetooth off unless `bluetooth`, and applies."""
    lines = [*(["click 789 180"] if bluetooth else []), "click 789 302", "click 789 424", "click 247 605"]
    return [[*lines, f"done {SETTINGS_CLAIM}"]]


def is_table_booked(events: list[dict]) -> bool:
    """Say whether the two-page form sent exactly one booking with the wanted details."""
    booked = [event for event in events if event["k"] == "booked"]
    return len(booked) == 1 and TABLE_WANTED.items() <= booked[0].items()


def has_state(wanted: dict) -> Callable[[list[dict]], bool]:
    """Return a test of whether a one-screen page's last state is `wanted`, leaving out boxes that are off."""

    def test(events: list[dict]) -> bool:
        states = [json.loads(event["s"]) for event in events if event["k"] == "state"]
        last = states[-1] if states else {}
        return {key: value for key, value in last.items() if value is not False or key in wanted} == wanted

    return test


def mark_orders(*, last: bool = True) -> list[list[str]]:
    """Return the one turn that ticks the waiting orders, leaving out the last one unless `last`, and marks them paid."""
    boxes = ["click 34 131", "click 34 230", "click 34 296", "click 34 395", "click 34 461", "click 34 560"]
    return [[*boxes[: None if last else -1], "click 1200 20", f"done {ORDERS_CLAIM}"]]


CASES = {
    "table right": ("/task", TABLE, fill_table(), is_table_booked),
    "table wrong name": ("/task", TABLE, fill_table(name="Jana Nováková4"), is_table_booked),
    "table wrong guests": ("/task", TABLE, fill_table(guests="5"), is_table_booked),
    "table not booked": ("/task", TABLE, fill_table(book=False), is_table_booked),
    "room right": ("/pages/booking", ROOM, fill_room(), has_state(ROOM_WANTED)),
    "room wrong room": ("/pages/booking", ROOM, fill_room(room="suite"), has_state(ROOM_WANTED)),
    "room not booked": ("/pages/booking", ROOM, fill_room(book=False), has_state(ROOM_WANTED)),
    "settings right": ("/pages/settings", SETTINGS, switch_settings(), has_state(SETTINGS_WANTED)),
    "settings bluetooth off": ("/pages/settings", SETTINGS, switch_settings(bluetooth=False), has_state(SETTINGS_WANTED)),
    "orders right": ("/pages/orders", ORDERS, mark_orders(), has_state(ORDERS_WANTED)),
    "orders one missed": ("/pages/orders", ORDERS, mark_orders(last=False), has_state(ORDERS_WANTED)),
}


class ScriptedPlanner:
    """Write each turn's lines at the pace of a model and, once the script is used up, insist that it is done."""

    def __init__(self, turns: list[list[str]]) -> None:
        self.turns, self.claim = list(turns), turns[-1][-1]

    def lines(self, text: str, jpeg: bytes) -> Iterator[str]:
        for line in self.turns.pop(0) if self.turns else [self.claim]:
            time.sleep(GAP)
            yield line

    def interrupt(self) -> None:
        pass


def open_engine(path: str) -> Engine:
    """Start a fresh agentdesk desktop with the page at `path` in Chromium and return an engine on it."""
    subprocess.run([*DESK, "stop"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(1)
    subprocess.run([*DESK, "start"], check=True, stdout=subprocess.DEVNULL)
    page = f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}{path}"
    subprocess.run([*DESK, "open", "--cmd", page], check=False, stdout=subprocess.DEVNULL)
    time.sleep(4)
    subprocess.run([*DESK, "windows", "maximize"], check=False, stdout=subprocess.DEVNULL)
    time.sleep(1)
    with open(os.path.join(os.environ["XDG_RUNTIME_DIR"], "agentdesk/state.json")) as state:
        return Engine(json.load(state)["socket"])


def read_log() -> list[dict]:
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log") as reply:
        return json.load(reply)


wanted = sys.argv[2:] or list(CASES)
agreed = 0
for name in wanted:
    path, task, turns, is_done = CASES[name]
    engine = open_engine(path)
    judge = Claude(PROMPT, model=MODEL)
    time.sleep(2)  # the judge starts with the planner, so it has had the length of a task to warm up
    before, started = len(read_log()), time.monotonic()
    report = Driver(engine, parse, ScriptedPlanner(turns)).run(task, judge=judge)
    time.sleep(0.3)
    done = is_done(read_log()[before:])
    if out := os.environ.get("OUT"):
        os.makedirs(out, exist_ok=True)
        for i, frame in enumerate([*engine.replaced(started)[-EARLIER_PAGES:], engine.frame()]):
            frame.image().save(os.path.join(out, f"{name.replace(' ', '-')}-{i}.png"))
    agreed += report.verified is done
    print(f"{name:24} page {'right' if done else 'wrong'}, check {'yes' if report.verified else 'no '} "
          f"after {report.repairs} repair(s), steps {report.seconds:.2f} s, checks {report.check_seconds:.2f} s: "
          f"{report.check}", flush=True)
    for line in report.log:
        if line.startswith("check") or "-> failed" in line:
            print("   ", line, flush=True)
    judge.close()
    engine.close()
subprocess.run([*DESK, "stop"], check=False, stdout=subprocess.DEVNULL)
print(f"the check agreed with the page {agreed} of {len(wanted)} times")
