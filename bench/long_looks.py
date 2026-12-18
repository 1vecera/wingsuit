"""Sort the looks of one label's traced runs by what ended them, and sum the planner's own waits: long_looks.py LABEL.

Reads the traces that long_runs.py keeps in ../tmp/runs/long/.
"""

import json
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "tmp/runs/long"


def main() -> None:
    """Print how the label's looks ended, the planner's waits per task and how long the planner took per look."""
    label = sys.argv[1]
    ends, by_task, waits, firsts = Counter(), defaultdict(Counter), defaultdict(list), []
    for trace in sorted(OUT.glob(f"{label}-*-[0-9].json")):
        task = trace.stem.split("-")[1]
        for number, look in enumerate(json.loads(trace.read_text())["looks"]):
            firsts.append(look["first_line"])
            kind = _sort_look(look, first=number == 0)
            ends[kind] += 1
            by_task[task][kind] += 1
            waits[task] += [took for _, took, line in look["lines"] if line.startswith("wait")]
    print(f"{label}: {sum(ends.values())} looks")
    for kind, count in ends.most_common():
        print(f"  {count:3}  {kind}")
    for task, kinds in by_task.items():
        print(f"  {task}: " + ", ".join(f"{kind} {count}" for kind, count in kinds.most_common()))
    print("planner's own waits:", {task: f"{sum(took):.1f} s in {len(took)}" for task, took in waits.items() if took})
    firsts.sort()
    print(
        f"first line per look: median {statistics.median(firsts):.2f} s, p10 {firsts[len(firsts) // 10]:.2f}, "
        f"p90 {firsts[9 * len(firsts) // 10]:.2f}, max {firsts[-1]:.2f}"
    )


def _sort_look(look: dict, *, first: bool) -> str:
    """Name what ended one look, from its last line and its number of steps."""
    last = look["lines"][-1][2] if look["lines"] else ""
    word = last.split(" ", 1)[0]
    if "not a command" in last:
        return "prose or a bad command"
    if "the target looks different" in last:
        return "the guard refused a click"
    if word == "done":
        return "steps then done" if look["steps"] or first else "a look only to see the end, then done"
    if word == "look":
        return "steps then look" if look["steps"] else "a look with no step"
    return word or "no lines"


if __name__ == "__main__":
    main()
