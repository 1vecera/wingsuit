"""Compare batches of long_runs.py, before and after, per task: targets_table.py LABEL [LABEL ...].

Prints one row per task and label from ../tmp/runs/long/runs.jsonl: correct runs, how often the check agreed with the
truth, median time, looks, steps per look, the planner's wait per look and the time at equal planner speed. That last
column replays each run with every look waiting the pooled median planner time of all the labels' looks, plus whatever
the run spent outside the planner, since the planner's speed moves between batches more than most changes do.
"""

import json
import re
import statistics
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "tmp/runs/long/runs.jsonl"
ORDER = ("trip", "catalog", "invoice", "letter", "files", "settings")


def main() -> None:
    """Print the table for the labels given, in their order, and the pooled planner time it used."""
    labels = sys.argv[1:]
    records = [json.loads(line) for line in RUNS.read_text().splitlines() if line.strip()]
    chosen = [record for record in records if record["label"] in labels and record["seconds"]]
    pooled = statistics.median(look["planner"] for record in chosen for look in record["per_look"])
    print(f"Pooled planner wait per look: {pooled:.2f} s over {sum(len(r['per_look']) for r in chosen)} looks\n")
    print(
        "| Task | Label | Correct | Check agrees | Time, median (range) | Looks | Steps per look | Planner per look |"
        " At equal planner speed |"
    )
    print("|---|---|---|---|---|---|---|---|---|")
    for task in ORDER:
        for label in labels:
            rows = [record for record in records if record["label"] == label and record["task"] == task]
            if rows:
                print(_row(task, label, rows, pooled=pooled))
    print(
        "\n| Label | Label clicks clicked | refused | Seconds each, median | Scans | Pictures per scan | Seconds per scan |"
        " back |"
    )
    print("|---|---|---|---|---|---|---|---|")
    for label in labels:
        print(_new_steps(label))


def _row(task: str, label: str, records: list[dict], *, pooled: float) -> str:
    finished = [record for record in records if record["seconds"]]
    seconds = [record["seconds"] for record in finished]
    looks = [record["looks"] for record in finished]
    steps_per_look = [record["steps"] / record["looks"] for record in finished]
    planner = [record["phases"]["planner"] / record["looks"] for record in finished]
    equal = [record["seconds"] - record["phases"]["planner"] + record["looks"] * pooled for record in finished]
    correct = sum(record["correct"] for record in records)
    agrees = sum(record["verified"] is record["correct"] for record in records)
    return (
        f"| {task} | {label} | {correct} of {len(records)} | {agrees} of {len(records)} | "
        f"{statistics.median(seconds):.1f} s ({min(seconds):.1f} to {max(seconds):.1f}) | "
        f"{statistics.median(looks):g} ({min(looks)} to {max(looks)}) | {statistics.median(steps_per_look):.1f} | "
        f"{statistics.median(planner):.2f} s | {statistics.median(equal):.1f} s |"
    )


def _new_steps(label: str) -> str:
    """Count the label clicks, scans and backs in the label's traces, with how they ended and what they took."""
    clicked, refused, label_seconds, scans, pictures, scan_seconds, backs = 0, 0, [], 0, [], [], 0
    traces = (RUNS.parent / f"{label}-{task}-{run}.json" for task in ORDER for run in range(1, 10))
    for trace in (path for path in traces if path.exists()):
        for look in json.loads(trace.read_text())["looks"]:
            for _, took, line in look["lines"]:
                word, _, rest = line.partition(" ")
                if word in ("click", "double", "right") and rest[:1] in "\"“'":
                    clicked, refused = clicked + ("-> sent" in line), refused + ("-> failed" in line)
                    label_seconds.append(took)
                elif word == "scan":
                    scans += 1
                    scan_seconds.append(took)
                    found = re.search(r"pictures 1 to (\d+)", line)
                    pictures.append(int(found.group(1)) if found else 0)
                elif word == "back":
                    backs += 1
    median = lambda values: f"{statistics.median(values):.2f}" if values else "-"
    return (
        f"| {label} | {clicked} | {refused} | {median(label_seconds)} | {scans} | {median(pictures)} | "
        f"{median(scan_seconds)} | {backs} |"
    )


if __name__ == "__main__":
    main()
