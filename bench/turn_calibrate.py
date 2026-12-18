"""Calibrate when `wingsuit live` acts from your own sessions: the records, and the audio kept beside them.

`uv run python bench/turn_calibrate.py RECORD.jsonl [RECORD.jsonl ...]` reads each session's requests: every answer
of Gemini Decision 2 with the silence it was asked in, and Smart Turn's answer then. A record from before Smart Turn
ran gets its answers from the audio kept beside it (RECORD.wav), with the silence between the kept stretches put back
as zeros. A pause inside a request is a silence after which his voice came back within the same request; acting in
it would have cut him off. The last silence of a request that acted is where he really stopped.

For each level of `finished_turn` (Gemini's level once he is quiet and the sound agrees) and of `turn_done`, and then
of `turn_hold`, it prints how many pauses inside requests would have been cut, and how much sooner the requests would
have acted than they did.
A level that acts later than the session did cannot be judged from it and shows as `later`. Choose the lowest
`finished_turn` that cuts nothing, as `bench/turn_tune.py` chose on the bench, and put it in `Thresholds`.
"""

import json
import statistics
import sys
import wave
from dataclasses import replace
from pathlib import Path

import numpy as np

from wingsuit.intent import THRESHOLDS, has_finished
from wingsuit.turn import RATE, SmartTurn

LEVELS = (0.75, 0.8, 0.85, 0.9, 0.93)
TURN_LEVELS = (0.5, 0.6, 0.7, 0.8, 0.9)
HOLD_LEVELS = (0.0, 0.05, 0.1, 0.2, 0.3)


def requests(events: list[dict]) -> dict[int, list[dict]]:
    """Return each request's answers: the moment, the silence it was asked in, Gemini's finished, Smart Turn, plan."""
    asked: dict[int, float] = {}
    found: dict[int, list[dict]] = {}
    for event in events:
        if event["event"] == "ask" and "request" in event:
            asked[event["request"]] = event["silence"]
        if event["event"] == "decided" and "request" in event and "finished" in event.get("answers", {}):
            number = event["request"]
            finished = event["answers"]["finished"]["p"].get("yes", 0.0)
            found.setdefault(number, []).append(
                {"t": event["t"], "silence": asked.get(number, 0.0), "finished": finished, "turn": event.get("turn"),
                 "plan": event.get("plan")}
            )
    return found


def kept_audio(record: Path, events: list[dict]) -> np.ndarray | None:
    """Return the session's audio on its own clock, zeros where nothing was kept, or None without a WAV."""
    path = record.with_suffix(".wav")
    if not path.exists():
        return None
    with wave.open(str(path)) as kept:
        pcm = np.frombuffer(kept.readframes(kept.getnframes()), "<i2").astype(np.float32) / 32768
    stretches = [e for e in events if e["event"] == "audio"]
    if not stretches:
        return None
    timeline = np.zeros(int((max(e["at"] + e["seconds"] for e in stretches) + 5) * RATE), dtype=np.float32)
    for stretch in stretches:
        start, offset, length = (int(stretch[key] * RATE) for key in ("at", "offset", "seconds"))
        timeline[start : start + length] = pcm[offset : offset + length]
    return timeline


def fill_turns(found: dict[int, list[dict]], audio: np.ndarray, events: list[dict]) -> None:
    """Give answers without Smart Turn's its answer on the request's audio, from 1 s before its first words."""
    model = SmartTurn()
    first = {}
    for event in events:
        if event["event"] == "ask" and "request" in event:
            first.setdefault(event["request"], event["t"])
    for number, answers in found.items():
        start = max(0, int((first.get(number, answers[0]["t"]) - 1.0) * RATE))
        for answer in answers:
            if answer["turn"] is None and answer["silence"] > 0:
                answer["turn"] = model.probability(audio[start : int(answer["t"] * RATE)])


def judge(found: dict[int, list[dict]], thresholds: object) -> tuple[int, list[float]]:
    """Return the pauses inside requests that would have been cut, and how much sooner each request would have acted."""
    cuts, sooner = 0, []
    for answers in found.values():
        acted = next((a for a in answers if a["plan"] not in ("wait", "prepare")), None)
        silences: list[list[dict]] = []
        for answer in answers:
            if answer["silence"] < thresholds.quiet:
                if silences and silences[-1]:
                    silences.append([])
                continue
            if not silences:
                silences.append([])
            silences[-1].append(answer)
        would = [
            next((a for a in pause if has_finished(a["finished"], a["silence"], a["turn"], thresholds)), None)
            for pause in silences
        ]
        inside = would[:-1] if acted is not None else would
        cuts += sum(a is not None for a in inside)
        if acted is not None and would and would[-1] is not None:
            sooner.append(acted["t"] - would[-1]["t"])
    return cuts, sooner


def main() -> None:
    found_all: dict[str, dict[int, list[dict]]] = {}
    for name in sys.argv[1:]:
        record = Path(name)
        events = [json.loads(line) for line in record.read_text().splitlines() if line.strip()]
        found = requests(events)
        if any(a["turn"] is None and a["silence"] > 0 for answers in found.values() for a in answers):
            audio = kept_audio(record, events)
            if audio is not None:
                fill_turns(found, audio, events)
        found_all.update({f"{record.stem}#{number}": answers for number, answers in found.items()})
    with_sound = sum(any(a["turn"] is not None for a in answers) for answers in found_all.values())
    print(f"{len(found_all)} requests, {with_sound} with Smart Turn's answers")
    print("turn_done finished_turn: pauses cut, requests sooner (median s), later than the session")
    for turn_done in TURN_LEVELS:
        for level in LEVELS:
            thresholds = replace(THRESHOLDS, turn_done=turn_done, finished_turn=level)
            cuts, sooner = judge(found_all, thresholds)
            earlier = [s for s in sooner if s > 0]
            later = sum(s < 0 for s in sooner)
            median = f"{statistics.median(earlier):.2f}" if earlier else "-"
            print(f"  {turn_done} {level}: cut {cuts}, sooner {len(earlier)} by {median} s, later {later}")
    print("turn_hold: pauses cut, requests sooner (median s), later than the session")
    for hold in HOLD_LEVELS:
        cuts, sooner = judge(found_all, replace(THRESHOLDS, turn_hold=hold))
        earlier = [s for s in sooner if s > 0]
        median = f"{statistics.median(earlier):.2f}" if earlier else "-"
        print(f"  {hold}: cut {cuts}, sooner {len(earlier)} by {median} s, later {sum(s < 0 for s in sooner)}")


if __name__ == "__main__":
    main()
