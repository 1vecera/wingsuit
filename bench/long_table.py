"""Turn the runs of long_runs.py into tables: long_table.py LABEL [LABEL ...] [--runs].

Prints one row per task and label with medians, then where the time went, from ../tmp/runs/long/runs.jsonl.
`--runs` adds one row per run.
"""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

RUNS = Path(__file__).resolve().parent.parent / "tmp/runs/long/runs.jsonl"
ORDER = ("trip", "catalog", "invoice", "letter", "files", "settings")


def main() -> None:
    """Print the tables for the labels given, in their order."""
    labels = [argument for argument in sys.argv[1:] if not argument.startswith("--")]
    records = [json.loads(line) for line in RUNS.read_text().splitlines() if line.strip()]
    chosen = defaultdict(list)
    for record in records:
        if record["label"] in labels:
            chosen[(record["task"], record["label"])].append(record)
    keys = sorted(chosen, key=lambda key: (ORDER.index(key[0]), labels.index(key[1])))
    print("| Task | Label | Correct | Check agrees | Time (median, range) | Looks | Time per look | Steps per look |")
    print("|---|---|---|---|---|---|---|---|")
    for key in keys:
        print(_summary_row(key, chosen[key]))
    print()
    print("| Task | Label | Planner wait | of which first line | Waiting for the screen | Input | Picture | Check |")
    print("|---|---|---|---|---|---|---|---|")
    for key in keys:
        print(_phase_row(key, chosen[key]))
    if "--runs" in sys.argv:
        print()
        print("| Task | Label | Run | Correct | Check | Time | Looks | Steps | Truth |")
        print("|---|---|---|---|---|---|---|---|---|")
        for key in keys:
            for record in chosen[key]:
                print(
                    f"| {key[0]} | {key[1]} | {record['run']} | {_yes(record['correct'])} | {record['verified']} | "
                    f"{record['seconds'] or 0:.2f} s | {record['looks']} | {record['steps']} | {record['truth']} |"
                )


def _summary_row(key: tuple[str, str], records: list[dict]) -> str:
    finished = [record for record in records if record["seconds"]]
    seconds = [record["seconds"] for record in finished]
    looks = [record["looks"] for record in finished]
    per_look = [record["seconds"] / record["looks"] for record in finished]
    steps_per_look = [record["steps"] / record["looks"] for record in finished]
    correct = sum(record["correct"] for record in records)
    agrees = sum(record["verified"] is record["correct"] for record in records)
    return (
        f"| {key[0]} | {key[1]} | {correct} of {len(records)} | {agrees} of {len(records)} | "
        f"{statistics.median(seconds):.1f} s ({min(seconds):.1f} to {max(seconds):.1f}) | "
        f"{statistics.median(looks):g} ({min(looks)} to {max(looks)}) | {statistics.median(per_look):.2f} s | "
        f"{statistics.median(steps_per_look):.1f} |"
    )


def _phase_row(key: tuple[str, str], records: list[dict]) -> str:
    """Show each phase's share of the summed run time, the check apart since it follows the run."""
    total = sum(record["seconds"] or 0 for record in records)
    phases = {phase: sum(record["phases"][phase] for record in records) for phase in ("planner", "first_line", "picture")}
    # A look's waits are part of its acting; runs from before the cap in the engine could count more, so cap here too.
    waited = [min(look["waited"], look["acting"]) for record in records for look in record["per_look"]]
    phases["screen"] = sum(look["settle"] for record in records for look in record["per_look"]) + sum(waited)
    phases["input"] = sum(look["acting"] for record in records for look in record["per_look"]) - sum(waited)
    check = statistics.median([record["check_seconds"] or 0 for record in records])
    share = {phase: f"{seconds / total:.0%}" for phase, seconds in phases.items()}
    return (
        f"| {key[0]} | {key[1]} | {share['planner']} | {share['first_line']} | {share['screen']} | {share['input']} | "
        f"{share['picture']} | {check:.2f} s median |"
    )


def _yes(value: bool) -> str:
    return "yes" if value else "no"


if __name__ == "__main__":
    main()
