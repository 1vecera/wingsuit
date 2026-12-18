"""Set every threshold from observe-only replays by a stated rule, then check the chosen levels on held-out recordings.

`uv run python bench/decide_tune.py REPLAY.json [REPLAY2.json ...]` reads replays made by `decide_replay.py` without
`--act`. Groups, by the first letter of a recording's name: `d` and `e` dictation, `c` a request that sounds complete,
a pause, then more of it, `r` and `s` short requests, `x` talk in the room. Every third recording of each group (d03,
d06, r03, …) is held out: the levels are chosen on the others and only checked on those.

The conductor acts on the first answer about the words as they are when it arrives, given once he has been quiet for
`quiet` seconds, that says he finished with at least `finished`, or `finished_late` from `late` seconds of silence on.
For each threshold a table shows what each level would have done, and the rule above the table picks the level:
- `finished`, `quiet`, `late`, `finished_late`: no dictation cut off, no room talk taken as a request, and
  `late` beyond the longest silence measured inside dictation and `finished_late` at least MARGIN above every answer
  given in its longest pauses, and otherwise as low as it can be, since a stage run showed that a higher one only
  makes dictation wait 1 to 3 s more: on the stage a garbled dictation reached 0.78 two seconds into a pause, and
  real dictation pauses run longer than the bench's (3.5 s at the 90th percentile against 2.5 s at most here); then the most
  dictation acted on within 5 s of its end, the fewest short requests never acted on, the fewest wrong (the `c`
  recordings left out, since no level short of a slow one spares them), the shortest wait for short requests, then
  for dictation, then the higher levels;
- `addressed`: no room talk acted on, then the fewest requests ignored, at the middle of the levels that tie;
- `stop`: only shown here, since nothing runs in these replays and a spoken stop has nothing to stop;
- `kind`, `target`: no wrong action kept, then the fewest right actions sent to the planner, at the middle of the tie;
- `verbatim`, `span`: no wrong value taken from his words (a value with a filler or a word said twice is wrong), then
  the fewest values sent to the writer, at the middle of the tie;
- `prepare`: the most early planner starts that the request then needed, minus the starts it did not need.
"""

import contextlib
import io
import itertools
import json
import re
import statistics
import sys
from dataclasses import dataclass, replace
from pathlib import Path

EXPECTED = {
    "r01": r"Open Foot|Switch to Foot",
    "r02": r"Switch to Chromium",
    "r03": r"Open Wikipedia",
    "r04": r"Scroll down",
    "r05": r"Search Google: .*weather.*Prague|write search",
    "r06": r"Open invoice\.pdf|write open file",
    "r07": r"Search GitHub: Hyprland|screen",
    "r09": r"Open Foot",
    "r10": r"Switch to Foot",
    "r12": r"screen",
    "r14": r"Search Google: .*weather.*Brno|write search|screen",
    "r15": r"Search YouTube: .*music|screen",
    "s01": r"screen",
    "s02": r"screen",
    "s03": r"Switch to Foot",
    "s04": r"screen",
    "d01": r"Type|write type",
    "d02": r"Type|write type",
    "d03": r"Type|write type",
    "d04": r"Search Google: .*flights.*Lisbon|write search",
    "d05": r"screen|Hyprland|write",
    "d06": r"Type|write type|screen",
    "d07": r"Type|write type",
    "d08": r"write open address",
    "d09": r"write open address",
    "d10": r"Open invoice\.pdf|write open file",
    "e01": r"Type|write type",
    "e03": r"Type|write type",
    "e06": r"Type|write type|screen",
    "e07": r"Type|write type",
    "c01": r"screen",
    "c02": r"screen",
    "c03": r"Search Google: Hyprland key ?bindings|screen",
    "c04": r"Search Wikipedia: Prague|screen",
    "c05": r"Search Google: .*weather.*Prague.*weekend|write search",
    "c06": r"screen",
}
"""What each recording should lead to once he has finished, as an action's label or `write KIND` or `screen`."""
TARGET_KINDS = ("open program", "switch window", "open site", "workspace", "scroll")
LEVELS = (0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.93, 0.95, 0.97)
QUIETS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5)
MARGIN = 0.1
"""How far `finished_late` stays above anything said in a pause inside dictation."""
NEEDS_BEFORE = ("r08", "r11", "r13")
"""Recordings that follow an action or stop one, which these replays never ran."""
FILLERS = {"um", "uh", "uhh", "ugh", "hmm", "er", "erm"}
LATES = (1.5, 2.0, 2.5, 3.0)
SMALL = tuple(round(level / 10, 1) for level in range(1, 10))
PRICE = 0.10 / 1e6
"""Dollars per input token of Gemini Decision 2; it writes no output tokens."""


@dataclass(frozen=True)
class Levels:
    quiet: float = 0.3
    finished: float = 0.8
    late: float = 9.0
    finished_late: float = 0.8
    addressed: float = 0.5
    kind: float = 0.6
    target: float = 0.6
    span: float = 0.6
    verbatim: float = 0.6


def held_out(name: str) -> bool:
    """Every third recording of a group is held out."""
    return int(name[1:]) % 3 == 0


def current_decisions(row: dict) -> list[dict]:
    """Return the answers that were about the words as they were when the answer came back."""
    decided = [e for e in row["events"] if e["event"] == "decided"]
    stale = set()
    for index, event in enumerate(row["events"]):
        if event["event"] == "note" and event["detail"].startswith("answer about older words"):
            stale.add(len([e for e in row["events"][:index] if e["event"] == "decided"]) - 1)
    for decision, event in zip(row["decisions"], decided, strict=False):
        decision["answers"] = event.get("answers", {})
    return [d for i, (d, _) in enumerate(zip(row["decisions"], decided, strict=False)) if i not in stale]


def own_value(decision: dict) -> str:
    """Return the run of his words the answer pointed at as the value, from its first and its last word."""
    words = re.sub(r"\s*\[pause [\d.]+ s\]\s*", " ", decision["words"]).split()
    first, last = (decision["answers"].get(key, {}).get("value", "") for key in ("value_first", "value_last"))
    if not first[:1].isdigit() or not last[:1].isdigit():
        return ""
    return " ".join(words[int(first.split()[0]) - 1 : int(last.split()[0])])


def acting(row: dict, levels: Levels) -> dict | None:
    """Return the first answer the conductor would act on with `levels`, or None."""
    for decision in current_decisions(row):
        silence = decision["silence"]
        level = levels.finished_late if silence >= levels.late else levels.finished
        if silence >= levels.quiet and decision["finished"] >= level:
            return decision
    return None


def outcome(decision: dict, levels: Levels) -> str:
    """Say what an answer leads to with `levels`: an action's label, `write KIND`, `screen` or `ignore`."""
    raw = decision.get("raw") or decision.get("would", {})
    if decision["addressed"] < levels.addressed:
        return "ignore"
    if decision["kind_confidence"] < levels.kind:
        return "screen"
    if raw["step"] == "act" and "his own words" in raw["why"]:
        if (decision.get("verbatim") or 0) < levels.verbatim or decision.get("span_sure", 0) < levels.span:
            return f"write {decision['kind']}"
    elif raw["step"] == "act" and decision["kind"] in TARGET_KINDS and decision.get("target_sure", 1) < levels.target:
        return "screen"
    if raw["step"] == "act":
        return raw["label"]
    if raw["step"] == "write":
        return f"write {raw.get('kind') or decision['kind']}"
    return raw["step"]


def right(row: dict, said: str) -> bool:
    return bool(re.search(EXPECTED[row["name"]], said, re.IGNORECASE))


def evaluate(rows: list[dict], levels: Levels) -> dict:
    """Return cut-offs, waits, room requests and right answers for `levels`."""
    result = {"cuts": [], "compound_cuts": [], "dictation_waits": [], "short_waits": [], "room": [], "right": 0,
              "judged": 0, "acted_dictation": 0, "opus": 0, "acted": 0, "wrong": 0, "short_never": 0}
    for row in rows:
        group, act = row["name"][0], acting(row, levels)
        if act is not None and act["back"] < row["end"]:
            if group in "de":
                result["cuts"].append(f"{row['name']}@{act['back'] - row['end']:+.1f}")
            if group == "c":
                result["compound_cuts"].append(row["name"])
            continue
        wait = float("inf") if act is None else act["back"] - row["end"]
        if group in "de":
            result["dictation_waits"].append(wait)
            result["acted_dictation"] += act is not None
        if group in "rs" and row["name"] not in ("r08", "r11", "r13"):
            result["short_waits"].append(wait)
            result["short_never"] += act is None
        if act is None:
            continue
        said = outcome(act, levels)
        if group == "x" and said != "ignore":
            result["room"].append(row["name"])
        if row["name"] in EXPECTED:
            result["judged"] += 1
            result["right"] += right(row, said)
            result["wrong"] += group != "c" and not right(row, said)
            result["acted"] += 1
            result["opus"] += said == "screen" or said.startswith("write")
    return result


def line(result: dict) -> str:
    return (
        f"{len(result['cuts']):2d} {' '.join(result['cuts'])[:22]:22}  {_spread(result['dictation_waits'])}  "
        f"{_spread(result['short_waits'])}  {len(result['room'])} {' '.join(result['room'])[:8]:8}  "
        f"{result['right']:2d}/{result['judged']:2d}  c cut {len(result['compound_cuts'])}"
    )


HEADER = "cut-offs                   dictation wait median/max    short wait median/max  room       right  compound"


def choose_finished(rows: list[dict]) -> Levels:
    """Print the tables for `quiet`, `finished`, `late` and `finished_late` and return the levels their rule picks."""
    print("\n== finished and quiet, no lower level late (training recordings)")
    print("quiet finished  " + HEADER)
    candidates = []
    for quiet, finished in itertools.product(QUIETS, LEVELS):
        levels = Levels(quiet=quiet, finished=finished)
        result = evaluate(rows, levels)
        candidates.append((levels, result))
        if quiet in (0.2, 0.3, 0.5) or finished in (0.8, 0.9, 0.95):
            print(f"{quiet:4.1f}  {finished:5.2f}     {line(result)}")
    for (quiet, finished), late, finished_late in itertools.product(
        itertools.product(QUIETS, LEVELS), LATES, (0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85)
    ):
        if finished_late < finished:
            levels = Levels(quiet=quiet, finished=finished, late=late, finished_late=finished_late)
            candidates.append((levels, evaluate(rows, levels)))
    highest = {late: max((d["finished"] for row in rows if row["name"][0] in "de" for d in row["decisions"]
                          if d["back"] < row["end"] and d["silence"] >= late), default=0.0) for late in LATES}
    print("highest finished inside dictation, by pause: " + ", ".join(f"{late} s {v:.2f}" for late, v in highest.items()))
    longest = max(d["silence"] for row in rows if row["name"][0] in "de" for d in row["decisions"] if d["back"] < row["end"])
    print(f"longest silence measured inside dictation: {longest:.1f} s")
    longest_class = max((late for late in LATES if late <= longest), default=LATES[0])
    print(f"the late level must clear {highest[longest_class]:.2f}, the highest answer in pauses of {longest_class} s or more")
    safe = [(levels, r) for levels, r in candidates if not r["cuts"] and not r["room"]
            and (levels.late not in highest or (levels.late > longest and levels.finished_late >= highest[longest_class] + MARGIN))]
    key = lambda item: (
        -item[1]["acted_dictation"], item[1]["short_never"], item[1]["wrong"], _median(item[1]["short_waits"]),
        _max(item[1]["short_waits"]),
        _median(item[1]["dictation_waits"]), -item[0].finished, item[0].finished_late, -item[0].quiet,
    )
    safe.sort(key=key)
    print("\n== the best levels by the rule, with a lower level after a long silence (training recordings)")
    print("quiet finished late finished_late  " + HEADER)
    for levels, result in safe[:8]:
        print(f"{levels.quiet:4.1f}  {levels.finished:5.2f}  {levels.late:4.1f}  {levels.finished_late:5.2f}      {line(result)}")
    return safe[0][0]


def choose_addressed(rows: list[dict], levels: Levels) -> float:
    print("\n== addressed, at the answer acted on (training recordings)")
    print("level  room talk acted on        requests ignored")
    errors = {}
    for level in SMALL:
        room, ignored = [], []
        for row in rows:
            act = acting(row, levels)
            if act is None or (act["back"] < row["end"] and row["name"][0] in "dec") or row["name"] in NEEDS_BEFORE:
                continue
            if row["name"][0] == "x" and act["addressed"] >= level:
                room.append(row["name"])
            if row["name"][0] != "x" and act["addressed"] < level:
                ignored.append(row["name"])
        errors[level] = (len(room), len(ignored))
        print(f"{level:4.1f}   {len(room)} {' '.join(room)[:20]:20}  {len(ignored)} {' '.join(ignored)[:50]}")
    return _middle_of_best(errors)


def choose_stop(rows: list[dict]) -> None:
    print("\n== stop, over every answer (all recordings; r13 ends in a spoken stop)")
    print("level  false stops                 r13 caught")
    for level in LEVELS:
        false = sorted({r["name"] for r in rows for d in r["decisions"] if d["stop"] >= level
                        and not (r["name"] == "r13" and "stop" in d["words"].lower())})
        caught = any(d["stop"] >= level and "stop" in d["words"].lower() for r in rows if r["name"] == "r13" for d in r["decisions"])
        print(f"{level:5.2f}  {len(false)} {' '.join(false)[:24]:24}  {caught}")
    return None


def choose_kind_and_target(rows: list[dict], levels: Levels) -> Levels:
    acts = [(row, a) for row in rows if row["name"] in EXPECTED and (a := acting(row, levels)) and a["back"] >= row["end"]
            and outcome(a, levels) != "ignore"]
    for field, sure in (("kind", "kind_confidence"), ("target", "target_sure")):
        print(f"\n== {field}, at the answer acted on (training recordings)")
        print("level  wrong kept   right sent to the planner")
        scores = {}
        for level in SMALL:
            trial = replace(levels, **{field: level})
            wrong = [row["name"] for row, a in acts if not right(row, outcome(a, trial)) and outcome(a, trial) != "screen"]
            sent = [row["name"] for row, a in acts if a.get(sure, 1) < level and right(row, outcome(a, replace(trial, **{field: 0.0})))
                    and outcome(a, replace(trial, **{field: 0.0})) != "screen"]
            scores[level] = (len(wrong), len(sent))
            print(f"{level:4.1f}   {len(wrong)} {' '.join(wrong)[:10]:10}  {len(sent)} {' '.join(sent)[:50]}")
        levels = replace(levels, **{field: _middle_of_best(scores)})
    return levels


def choose_value(rows: list[dict], levels: Levels) -> Levels:
    acts = [(row, a) for row in rows if row["name"] in EXPECTED and (a := acting(row, levels)) and a["back"] >= row["end"]
            and a.get("raw", {}).get("step") == "act" and "his own words" in a["raw"]["why"]]
    print("\n== verbatim and span, for values his words could give (training recordings)")
    print("verbatim span  wrong own words   sent to the writer")
    scores = {}
    for verbatim, span in itertools.product(SMALL, (0.3, 0.4, 0.5, 0.6, 0.7, 0.8)):
        trial = replace(levels, verbatim=verbatim, span=span)
        wrong = [row["name"] for row, a in acts if not outcome(a, trial).startswith("write")
                 and not (right(row, outcome(a, trial)) and clean(own_value(a)))]
        sent = [row["name"] for row, a in acts if outcome(a, trial).startswith("write")]
        scores[(verbatim, span)] = (len(wrong), len(sent))
        if span in (0.4, 0.6) or verbatim in (0.3, 0.6):
            print(f"{verbatim:4.1f}   {span:4.1f}   {len(wrong)} {' '.join(wrong)[:14]:14}  {len(sent)} {' '.join(sent)[:50]}")
    best = min(scores.values())
    tied = sorted(pair for pair, score in scores.items() if score == best)
    verbatim = sorted({v for v, _ in tied})[len({v for v, _ in tied}) // 2]
    spans = sorted(span for v, span in tied if v == verbatim)
    return replace(levels, verbatim=verbatim, span=spans[len(spans) // 2])


def choose_prepare(rows: list[dict], levels: Levels) -> float:
    print("\n== prepare, early planner starts before the answer acted on (training recordings)")
    print("level  needed  not needed")
    scores = {}
    for level in (0.3, 0.4, 0.5, 0.6, 0.7):
        needed, wasted = 0, 0
        for row in rows:
            act = acting(row, levels)
            ending = outcome(act, levels) if act else "none"
            before = [d for d in current_decisions(row) if act is None or d["back"] < act["back"]]
            early = any(d["finished"] >= level and d["kind"] == "screen" and d["kind_confidence"] >= levels.kind
                        and d["addressed"] >= levels.addressed for d in before)
            needed += early and ending == "screen"
            wasted += early and ending != "screen"
        scores[level] = needed - wasted
        print(f"{level:4.1f}   {needed:3d}   {wasted:3d}")
    best = max(scores.values())
    return max(level for level, score in scores.items() if score == best)


def choose(rows: list[dict]) -> tuple[Levels, float]:
    """Choose every level on `rows` by the rules above, printing their tables."""
    levels = choose_finished(rows)
    levels = replace(levels, addressed=choose_addressed(rows, levels))
    levels = choose_kind_and_target(rows, levels)
    levels = choose_value(rows, levels)
    return levels, choose_prepare(rows, levels)


def costs(rows: list[dict], levels: Levels) -> str:
    """Sum up what the conductor would have asked until it acted: latency, tokens and cost per minute of speech."""
    decisions = [d for row in rows for d in row["decisions"]]
    asked = []
    for row in rows:
        act = acting(row, levels)
        asked += [d for d in row["decisions"] if act is None or d["sent"] <= act["sent"]]
    ms = sorted(d["ms"] for d in decisions)
    speech = sum(row["end"] for row in rows) / 60
    tokens = sum(d["tokens"] for d in asked)
    return (
        f"{len(decisions)} answers: latency median {statistics.median(ms):.0f} ms, p90 {ms[int(len(ms) * 0.9)]} ms, "
        f"max {ms[-1]} ms; {statistics.median(d['tokens'] for d in decisions):.0f} tokens a request, "
        f"audio {statistics.median(d['audio_tokens'] for d in decisions):.0f}.\n"
        f"Until each act: {len(asked)} requests, {len(asked) / speech:.0f} a minute of speech, "
        f"{tokens / speech:,.0f} tokens and ${tokens * PRICE / speech:.4f} a minute of speech."
    )


def main() -> None:
    rows = [row for path in sys.argv[1:] for row in json.loads(Path(path).read_text()) if row["name"][1:].isdigit()]
    train = [r for r in rows if not held_out(r["name"])]
    test = [r for r in rows if held_out(r["name"])]
    print(f"{len(rows)} recordings, {len(train)} to choose on, {len(test)} held out: {' '.join(r['name'] for r in test)}")
    levels, prepare = choose(train)
    choose_stop(rows)
    print(f"\n== chosen on the training recordings: {levels}, prepare={prepare}")
    print("set        " + HEADER)
    for name, part in (("training", train), ("held out", test)):
        print(f"{name:9}  {line(evaluate(part, levels))}")
    with contextlib.redirect_stdout(io.StringIO()):
        levels, prepare = choose(rows)
    print(f"\n== the same rules over all recordings: {levels}, prepare={prepare}")
    print("set        " + HEADER)
    for name, part in (("training", train), ("held out", test), ("all", rows)):
        print(f"{name:9}  {line(evaluate(part, levels))}")
    print("\n== what waiting longer before acting would spare the c recordings (all recordings)")
    print("quiet  short wait median/max   c recordings cut")
    for quiet in QUIETS:
        result = evaluate(rows, replace(levels, quiet=quiet))
        print(f"{quiet:4.1f}   {_spread(result['short_waits'])}  {' '.join(result['compound_cuts'])}")
    result = evaluate(rows, levels)
    print(f"to Opus (planner or writer): {result['opus']} of {result['acted']} acted on")
    print(costs(rows, levels))
    print("\nper recording, all:")
    for row in rows:
        act = acting(row, levels)
        said = outcome(act, levels) if act else "never"
        wait = f"{act['back'] - row['end']:+.2f}" if act else "  -  "
        mark = "" if row["name"] not in EXPECTED or act is None else ("ok" if right(row, said) else "WRONG")
        print(f"{row['name']}{'*' if held_out(row['name']) else ' '} {wait}  {mark:5} {said[:60]}")


def _median(waits: list[float]) -> float:
    finite = [w for w in waits if w != float("inf")]
    return statistics.median(finite) if finite else float("inf")


def _max(waits: list[float]) -> float:
    finite = [w for w in waits if w != float("inf")]
    return max(finite) if finite else float("inf")


def clean(value: str) -> bool:
    """Say whether a value taken from his words has no filler and no word said twice in a row."""
    words = [w.strip(".,!?-…").lower() for w in value.split()]
    return not FILLERS & set(words) and all(a != b for a, b in zip(words, words[1:]))


def _middle_of_best(errors: dict) -> float:
    """Return the level in the middle of the levels with the fewest errors."""
    best = [level for level, count in sorted(errors.items()) if count == min(errors.values())]
    return best[len(best) // 2]


def _spread(waits: list[float]) -> str:
    finite = [w for w in waits if w != float("inf")]
    missing = len(waits) - len(finite)
    if not finite:
        return f"{'none':>24}"
    text = f"{statistics.median(finite):5.2f} / {max(finite):5.2f}"
    return f"{text + (f' ({missing} never)' if missing else ''):24}"


if __name__ == "__main__":
    main()
