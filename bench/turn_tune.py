"""Set how Smart Turn and Gemini's `finished` combine, from an observe replay and the recordings, with no new requests.

`uv run python bench/turn_tune.py REPLAY.json TIMELINES.json [AUDIO_DIR]` reads an observe replay of
`decide_replay.py` (every answer Gemini gave about each recording's words while the silence grew) and the Scribe
timelines it came from, and runs Smart Turn on each recording every 0.1 s, on the audio from its start to that
moment with the silence that followed (kept in `tmp/runs/turn/grid.json`). It then plays the answers through two
rules and prints what each would have done:
- before: act once he has been quiet `quiet` s and `finished` >= 0.93, or `late` s and >= 0.6, on drafts too;
- after: act only on committed words; once Smart Turn's latest probability in this silence reaches `turn_done`,
  `finished` >= `finished_turn` is enough from `turn_quiet` s of silence, and `finished_turn_late` from `turn_late`
  s; below `turn_hold` nothing acts before `late`; otherwise the rule before holds.

The rule above the table picks the levels, on two thirds of the recordings (every third of each group is held out,
as in `decide_tune.py`): no dictation cut off and no room talk acted on, then the shortest median wait for short
requests, then the shortest longest wait for them, then the shortest median wait for dictation, then the higher
levels, which act on less. The held-out recordings are then checked with the chosen levels.
"""

import functools
import itertools
import json
import statistics
import sys
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from decide_tune import EXPECTED, Levels, current_decisions, held_out, outcome, right

from wingsuit.turn import SmartTurn

ROOT = Path(__file__).resolve().parent.parent
GRID = ROOT / "tmp/runs/turn/grid.json"
STEP = 0.1
"""Seconds between two runs of Smart Turn, in the grid and in `wingsuit live`."""
AFTER = 5.0
INFERENCE = 0.025
"""Seconds one run of Smart Turn takes: its answer is there this long after the audio it read ends."""
TURN_SILENCE = 0.1
"""Seconds of silence from which Smart Turn runs."""
OLD = Levels(quiet=0.4, finished=0.93, late=3.0, finished_late=0.6, addressed=0.5, kind=0.6, target=0.5, span=0.6, verbatim=0.4)
ROWS: dict[str, dict] = {}
UNSURE = ("r08", "r11", "r13")
"""Corrections and a spoken stop, whose wait is not a short request's."""


@dataclass(frozen=True)
class Rule:
    turn_quiet: float = 0.4
    turn_done: float = 1.1
    finished_turn: float = 0.93
    turn_hold: float = 0.0
    turn_late: float = 9.0
    finished_turn_late: float = 1.1
    quiet: float = 0.4
    finished: float = 0.93
    late: float = 3.0
    finished_late: float = 0.6
    committed: bool = True


BEFORE = Rule(committed=False)


def grid(rows: list[dict], audio: Path) -> dict[str, list[float]]:
    """Return Smart Turn's probability every STEP s of each recording, computing what the cache lacks."""
    cached = json.loads(GRID.read_text()) if GRID.exists() else {}
    missing = [row for row in rows if row["name"] not in cached]
    if missing:
        model = SmartTurn()
        for row in missing:
            with wave.open(str(audio / f"{row['name']}.wav")) as recording:
                pcm = np.frombuffer(recording.readframes(recording.getnframes()), "<i2").astype(np.float32) / 32768
            pcm = np.concatenate([pcm, np.zeros(int(AFTER * 16_000), dtype=np.float32)])
            steps = int((float(row["end"]) + AFTER) / STEP)
            cached[row["name"]] = [round(model.probability(pcm[: int(i * STEP * 16_000)]), 4) for i in range(1, steps + 1)]
            print(f"{row['name']}: {steps} runs", file=sys.stderr, flush=True)
        GRID.parent.mkdir(parents=True, exist_ok=True)
        GRID.write_text(json.dumps(cached))
    return cached


def silence_at(voices: list, t: float) -> float:
    """Return the seconds since the gate last heard a voice, at `t` of the recording."""
    last = max((v for fed, v in voices if fed <= t), default=None)
    return t - last if last is not None else t


def turn_at(name: str, grids: dict, voices: list, t: float) -> float | None:
    """Return Smart Turn's latest answer that is there at `t`, from a run made in the current silence, or None."""
    ready = t - INFERENCE
    index = int(ready / STEP + 1e-9)
    if index < 1 or index > len(grids[name]):
        return None
    run_at = index * STEP
    if silence_at(voices, run_at) < TURN_SILENCE or silence_at(voices, run_at) > silence_at(voices, t) + 1e-6:
        return None
    return grids[name][index - 1]


@functools.cache
def _commit(name: str, sent: float) -> tuple[float, bool]:
    return commit_time(ROWS[name], sent)


def commit_time(row: dict, sent: float) -> tuple[float, bool]:
    """Return when every stretch heard by `sent` was committed, and whether the commits kept the words as sent."""
    texts: dict[int, str] = {}
    finals: dict[int, tuple[float, str]] = {}
    for event in row["events"]:
        if event["event"] not in ("partial", "final"):
            continue
        if event["t"] <= sent and event["detail"].strip():
            texts[event["segment"]] = event["detail"]
        if event["event"] == "final" and event["segment"] not in finals:
            finals[event["segment"]] = (event["t"], event["detail"])
    if not texts:
        return float("inf"), False
    if any(segment not in finals for segment in texts):
        return float("inf"), False
    at = max(finals[segment][0] for segment in texts)
    same = all(finals[segment][1].strip() == text.strip() or finals[segment][0] <= sent for segment, text in texts.items())
    return at, same


def first_act(row: dict, rule: Rule, grids: dict, voices: list) -> tuple[float, dict] | None:
    """Return when the conductor would act with `rule`, and on which answer, or None."""
    for decision in row.get("_current") or current_decisions(row):
        silence, finished = decision["silence"], decision["finished"]
        at = decision["back"]
        if rule.committed:
            committed, same = _commit(row["name"], decision["sent"])
            if not same:
                continue
            at = max(at, committed)
        turn = turn_at(row["name"], grids, voices, at)
        quiet = silence + (at - decision["sent"])
        if turn is not None and turn >= rule.turn_done and silence >= rule.turn_quiet and finished >= rule.finished_turn:
            return at, decision
        if turn is not None and turn >= rule.turn_done and silence >= rule.turn_late and finished >= rule.finished_turn_late:
            return at, decision
        if turn is not None and turn < rule.turn_hold and silence < rule.late:
            continue
        level = rule.finished_late if silence >= rule.late else rule.finished
        if silence >= rule.quiet and finished >= level and quiet >= 0:
            return at, decision
    return None


def evaluate(rows: list[dict], rule: Rule, grids: dict, timelines: dict) -> dict:
    """Return cut-offs, waits, room talk acted on and right answers for `rule`."""
    result = {"cuts": [], "compound": [], "dictation": [], "short": [], "room": [], "right": 0, "judged": 0}
    for row in rows:
        name, group, end = row["name"], row["name"][0], float(row["end"])
        acted = first_act(row, rule, grids, timelines[name]["voices"])
        if acted is not None and acted[0] < end:
            (result["cuts"] if group in "de" else result["compound"] if group == "c" else result["room"]).append(name)
            continue
        wait = float("inf") if acted is None else acted[0] - end
        if group in "de":
            result["dictation"].append(wait)
        if group in "rs" and name not in UNSURE:
            result["short"].append(wait)
        if acted is None:
            continue
        said = outcome(acted[1], OLD)
        if group == "x" and said != "ignore":
            result["room"].append(name)
        if name in EXPECTED:
            result["judged"] += 1
            result["right"] += right(row, said)
    return result


def spread(waits: list[float]) -> str:
    done = [w for w in waits if w != float("inf")]
    never = len(waits) - len(done)
    text = f"{statistics.median(done):5.2f}/{max(done):5.2f}" if done else "  -  /  -  "
    return text + (f" ({never} never)" if never else "         ")


def line(result: dict) -> str:
    return (
        f"cut {len(result['cuts'])} {' '.join(result['cuts'])[:14]:14} dictation {spread(result['dictation'])} "
        f"short {spread(result['short'])} room {len(result['room'])} right {result['right']}/{result['judged']} "
        f"c at pause {len(result['compound'])}"
    )


def key(result: dict, rule: Rule) -> tuple:
    """Order results by the rule in the docstring: safe first, then fast for short requests, then for dictation."""
    done = lambda waits: [w for w in waits if w != float("inf")] or [99.0]
    safe = len(result["cuts"]) + len(result["room"])
    short, dictation = result["short"], result["dictation"]
    never = sum(w == float("inf") for w in short + dictation)
    return (
        safe, never, round(statistics.median(done(short)), 2), round(max(done(short)), 2),
        round(statistics.median(done(dictation)), 2), -rule.turn_done, -rule.finished_turn, -rule.turn_hold,
        -rule.turn_quiet, -rule.turn_late, -rule.finished_turn_late,
    )


def main() -> None:
    replay = json.loads(Path(sys.argv[1]).read_text())
    timelines = {row["name"]: row for row in json.loads(Path(sys.argv[2]).read_text())}
    audio = Path(sys.argv[3]) if len(sys.argv) > 3 else ROOT / "tmp/utterances"
    rows = [row for row in replay if row["name"] in timelines and row["name"] != "idle"]
    ROWS.update({row["name"]: row for row in rows})
    decisions = {row["name"]: current_decisions(row) for row in rows}
    for row in rows:
        row["_current"] = decisions[row["name"]]
    grids = grid(rows, audio)
    print("Smart Turn on its own, by group: highest inside the speech in a pause of 0.2 s or more; at 0.2/0.4/0.8 s after")
    for group in ("de", "c", "rs", "x"):
        inside, after = [], {0.2: [], 0.4: [], 0.8: []}
        for row in (r for r in rows if r["name"][0] in group):
            name, end, voices = row["name"], float(row["end"]), timelines[row["name"]]["voices"]
            for index, p in enumerate(grids[name], start=1):
                t = index * STEP
                if t < end - 0.05 and silence_at(voices, t) >= 0.2:
                    inside.append((p, name, round(t, 1)))
            for delay, answers in after.items():
                answers.append(grids[name][min(len(grids[name]), int((end + delay) / STEP)) - 1])
        top = sorted(inside, reverse=True)[:3]
        print(f"  {group:3} inside: {top}  after: " + "  ".join(
            f"{d} s median {statistics.median(v):.2f} min {min(v):.2f}" for d, v in after.items()))
    train = [r for r in rows if not held_out(r["name"])]
    test = [r for r in rows if held_out(r["name"])]
    print("\nbefore (Gemini alone, acting on drafts):")
    print(f"  train {line(evaluate(train, BEFORE, grids, timelines))}")
    print(f"  all   {line(evaluate(rows, BEFORE, grids, timelines))}")
    print(f"  only committed words: {line(evaluate(rows, Rule(), grids, timelines))}")
    rules = [
        Rule(turn_quiet=q, turn_done=d, finished_turn=f, turn_hold=h, turn_late=tl, finished_turn_late=fl)
        for q, d, f, h, tl, fl in itertools.product(
            (0.2, 0.4), (0.5, 0.6, 0.7, 0.8, 0.9), (0.8, 0.85, 0.9, 0.93), (0.0, 0.1, 0.3), (1.0, 1.5, 2.0, 2.5, 9.0),
            (0.6, 0.7, 0.75, 0.8),
        )
    ]
    scored = sorted(((key(evaluate(train, r, grids, timelines), r), r) for r in rules), key=lambda pair: pair[0])
    print("\nafter, the best ten on the training recordings (turn_quiet, turn_done, finished_turn, turn_hold, turn_late, "
          "finished_turn_late):")
    for _, rule in scored[:10]:
        levels = f"{rule.turn_quiet} {rule.turn_done} {rule.finished_turn} {rule.turn_hold} {rule.turn_late} {rule.finished_turn_late}"
        print(f"  {levels}: {line(evaluate(train, rule, grids, timelines))}")
    print("\neach level alone, the others as chosen (training recordings):")
    best = scored[0][1]
    for field, values in (("turn_quiet", (0.2, 0.3, 0.4)), ("turn_done", (0.5, 0.6, 0.7, 0.8, 0.9)),
                          ("finished_turn", (0.6, 0.7, 0.8, 0.85, 0.9, 0.93)), ("turn_hold", (0.0, 0.05, 0.1, 0.2, 0.3)),
                          ("turn_late", (1.0, 1.5, 2.0, 2.5, 9.0)), ("finished_turn_late", (0.5, 0.6, 0.7, 0.75, 0.8))):
        for value in values:
            rule = Rule(**{**best.__dict__, field: value})
            print(f"  {field} {value}: {line(evaluate(train, rule, grids, timelines))}")
    print(f"\nchosen: {best}")
    print(f"  held out {line(evaluate(test, best, grids, timelines))}")
    print(f"  all      {line(evaluate(rows, best, grids, timelines))}")
    print("\neach recording, wait from the end of speech before -> after (- never acted):")
    shown = []
    for row in rows:
        waits = []
        for rule in (BEFORE, best):
            acted = first_act(row, rule, grids, timelines[row["name"]]["voices"])
            waits.append("-" if acted is None else f"{acted[0] - float(row['end']):+.2f}")
        shown.append(f"{row['name']} {waits[0]}->{waits[1]}")
    for start in range(0, len(shown), 6):
        print("  " + "  ".join(f"{item:20}" for item in shown[start : start + 6]))


if __name__ == "__main__":
    main()
