"""`wingsuit replay FILE`: show a recorded live session in the terminal view again, without speech or any model.

The record keeps each event with its second, so the view shows them at the pace they happened, or faster with
`--speed`. Nothing is sent anywhere; the record is only read.
"""

import argparse
import json
import sys
import time
from pathlib import Path

from wingsuit.console import Console, Story

__all__ = ["main", "parse_arguments", "read_events"]


def main(argv: list[str] | None = None) -> int:
    """Replay the record named in `argv` and return 0, or 1 when it cannot be read."""
    arguments = parse_arguments(argv)
    try:
        events = read_events(arguments.record)
    except (OSError, ValueError) as error:
        print(f"wingsuit: cannot read {arguments.record}: {error}", file=sys.stderr)
        return 1
    if arguments.plain or not sys.stdout.isatty():
        for event, t, fields in _paced(events, speed=arguments.speed, start=arguments.start):
            if event not in ("partial", "ask"):
                print(f"{t:7.2f}  {event:12} {fields.get('detail', '')}", flush=True)
        return 0
    told = next((fields for event, _, fields in events if event == "session"), {})
    planner, mode = told.get("planner", arguments.planner), told.get("mode", arguments.mode)
    events = [item for item in events if item[0] != "session"]
    console = Console(Story(command="replay", planner=planner, mode=mode))
    console.write("session", t=0.0, command="replay", planner=planner, mode=mode, record=str(arguments.record))
    console.start(capture=False)
    try:
        for event, t, fields in _paced(events, speed=arguments.speed, start=arguments.start):
            console.write(event, t=t, **fields)
        time.sleep(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        console.close()
    return 0


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the record's path and the options from `argv`, or else from the command line."""
    parser = argparse.ArgumentParser(prog="wingsuit replay", description="Show a recorded live session again.")
    parser.add_argument("record", type=Path, help="a session's record, from ~/.local/state/wingsuit/live/")
    parser.add_argument("--speed", type=float, default=1.0, help="how many times faster than it happened; 0 for at once")
    parser.add_argument("--start", type=float, default=0.0, help="the second of the session to begin at")
    parser.add_argument("--plain", action="store_true", help="print one line per event, as a log")
    parser.add_argument(
        "--planner", default="Claude Opus", help="the planner's name, for records that do not say (default: Claude Opus)"
    )
    parser.add_argument(
        "--mode", default="auto", choices=("auto", "bypass"), help="the mode, for records that do not say (default: auto)"
    )
    return parser.parse_args(argv)


def read_events(path: Path) -> list[tuple[str, float, dict]]:
    """Return each event of a record with its second and its other fields, in order."""
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            fields = json.loads(line)
            events.append((fields.pop("event"), float(fields.pop("t")), fields))
    return events


def _paced(events: list[tuple[str, float, dict]], *, speed: float, start: float):
    """Yield the events from second `start` on, each once its moment has come at `speed`."""
    began = time.monotonic()
    for event, t, fields in events:
        if t < start:
            continue
        if speed > 0:
            time.sleep(max(0.0, began + (t - start) / speed - time.monotonic()))
        yield event, t, fields
