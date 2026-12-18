"""Compare speech providers on the same recordings, from the files `speech_timelines.py` wrote.

`uv run python bench/speech_compare.py scribe.json mai.json [more.json ...]` prints, for each file, over the recordings
of the bench (`tmp/utterances`): the seconds from the start of speech to the first words, from the end of speech to the
last words and to the last commit (when `wingsuit live` may act), the share of words wrong against what was said, and
how the known misheard requests came out. Every file is one column. Times are medians over the recordings, with the
slowest tenth beside them; word errors are over all words of the group.
"""

import json
import re
import statistics
import sys
import wave
from array import array
from math import sqrt
from pathlib import Path

from live_utterances import UTTERANCES

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "tmp/utterances"
FILLERS = {"um", "uh", "uhm", "hmm", "mm", "mhm", "er", "erm", "ah", "oh"}
SPELLED = {"d08", "d09"}
"""Recordings that spell an address letter by letter; no written form of it is the one right answer."""
KNOWN = ("d01", "e01", "c01", "c02", "r08", "r11", "s03", "r13", "r02", "r05")
"""The requests that Scribe or MAI heard wrongly in earlier sessions, or that depend on a small word."""
GROUPS = {"commands": "rcs", "dictation": "de", "room": "x"}
REFERENCE = {name: re.sub(r"\[\[slnc \d+\]\]", " ", words) for name, _, words in UTTERANCES}
PRICE_PER_HOUR = {"mai": 0.54, "scribe": 0.39}
"""Dollars per hour of audio sent, from Mluva's price list (microsoft.ai for MAI-Transcribe-2-Streaming, elevenlabs.io
for Scribe v2 Realtime, which has no v3 live line there)."""
LEVEL = 0.012


def speech_start(path: Path) -> float:
    """Return the seconds from the start of a recording to its first 10 ms with a voice."""
    with wave.open(str(path)) as recording:
        samples = array("h", recording.readframes(recording.getnframes()))
    window = 160
    for start in range(0, len(samples), window):
        piece = samples[start : start + window]
        if sqrt(sum(sample * sample for sample in piece) / max(1, len(piece))) / 32768 >= LEVEL:
            return start / 16000
    return 0.0


def words_of(text: str) -> list[str]:
    """Return the lower-case words of `text` without punctuation and fillers."""
    tokens = re.findall(r"[a-z0-9']+", text.lower().replace("-", " "))
    return [token for token in tokens if token not in FILLERS]


def distance(reference: list[str], hypothesis: list[str]) -> int:
    """Return the word-level edit distance between two lists of words."""
    row = list(range(len(hypothesis) + 1))
    for i, ref in enumerate(reference, 1):
        previous, row[0] = row[0], i
        for j, hyp in enumerate(hypothesis, 1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ref != hyp))
    return row[-1]


def hypothesis_of(row: dict) -> tuple[str, bool]:
    """Return what the recording was heard to say, by each stretch's last transcript, and whether all were committed."""
    last: dict[int, dict] = {}
    for event in row["heard"]:
        last[event["segment"]] = event
    text = " ".join(last[segment]["text"] for segment in sorted(last) if last[segment]["text"])
    return text, all(event["final"] for event in last.values())


def timing(row: dict, start: float) -> dict[str, float | None]:
    """Return the seconds to the first words from `start`, and to the last words and the last commit from the end."""
    heard = [event for event in row["heard"] if event["text"]]
    if not heard:
        return {"first": None, "complete": None, "commit": None}
    finals = [event for event in heard if event["final"]]
    texts = {event["segment"]: event["text"] for event in finals}
    complete = next(
        (event["t"] for event in heard if all(
            any(e["segment"] == s and e["t"] <= event["t"] and e["text"] == text for e in heard) for s, text in texts.items()
        )),
        heard[-1]["t"],
    )
    return {
        "first": heard[0]["t"] - start,
        "complete": complete - row["end"],
        "commit": (finals[-1]["t"] - row["end"]) if finals else None,
    }


def summarise(rows: list[dict]) -> dict:
    """Return the medians, slowest tenths and word errors of one provider's rows."""
    by_name = {row["name"]: row for row in rows}
    numbers: dict[str, list[float]] = {"first": [], "complete": [], "commit": []}
    errors = {group: [0, 0] for group in GROUPS}
    uncommitted, lost, notes = [], [], 0
    for name, row in by_name.items():
        notes += len(row.get("notes", []))
        if name[0] == "x":
            continue
        times = timing(row, speech_start(AUDIO / f"{name}.wav"))
        for key, value in times.items():
            if value is not None:
                numbers[key].append(value)
        if times["first"] is None:
            lost.append(name)
        text, committed = hypothesis_of(row)
        if not committed:
            uncommitted.append(name)
    for name, row in by_name.items():
        if name in SPELLED:
            continue
        reference, hypothesis = words_of(REFERENCE[name]), words_of(hypothesis_of(row)[0])
        for group, letters in GROUPS.items():
            if name[0] in letters:
                errors[group][0] += distance(reference, hypothesis)
                errors[group][1] += len(reference)
    sent = sum(row["sent_s"] for row in rows)
    return {
        "recordings": len(rows),
        "median": {key: statistics.median(values) for key, values in numbers.items() if values},
        "slowest": {key: sorted(values)[int(len(values) * 0.9)] for key, values in numbers.items() if values},
        "wer": {group: 100 * wrong / max(1, total) for group, (wrong, total) in errors.items()},
        "uncommitted": uncommitted,
        "heard_nothing": lost,
        "notes": notes,
        "sent_s": sent,
        "opened_ms": next((row["opened_ms"] for row in rows if "opened_ms" in row), []),
    }


def main() -> None:
    files = [Path(argument) for argument in sys.argv[1:]]
    tables = {f"{path.parent.name}/{path.stem}": {row["name"]: row for row in json.loads(path.read_text())} for path in files}
    common = sorted(set.intersection(*(set(table) for table in tables.values())))
    summaries = {label: summarise([table[name] for name in common]) for label, table in tables.items()}
    labels = list(summaries)
    print(f"{len(common)} recordings in common\n")
    print("| | " + " | ".join(labels) + " |")
    print("|---|" + "---|" * len(labels))
    lines = (
        ("first words after speech starts, median s", lambda s: f"{s['median']['first']:.2f}"),
        ("first words, slowest tenth s", lambda s: f"{s['slowest']['first']:.2f}"),
        ("last words after speech ends, median s", lambda s: f"{s['median']['complete']:.2f}"),
        ("last commit after speech ends, median s", lambda s: f"{s['median']['commit']:.2f}"),
        ("last commit, slowest tenth s", lambda s: f"{s['slowest']['commit']:.2f}"),
        ("word errors, commands %", lambda s: f"{s['wer']['commands']:.1f}"),
        ("word errors, dictation %", lambda s: f"{s['wer']['dictation']:.1f}"),
        ("word errors, room talk %", lambda s: f"{s['wer']['room']:.1f}"),
        ("recordings left uncommitted", lambda s: str(len(s["uncommitted"]))),
        ("recordings heard as nothing", lambda s: str(len(s["heard_nothing"]))),
        ("session open, ms", lambda s: ", ".join(map(str, s["opened_ms"])) or "-"),
    )
    for title, show in lines:
        print(f"| {title} | " + " | ".join(show(summaries[label]) for label in labels) + " |")
    print()
    for name in KNOWN:
        if name not in common:
            continue
        print(f"{name}  said: {' '.join(REFERENCE[name].split())}")
        for label in labels:
            print(f"      {label}: {hypothesis_of(tables[label][name])[0]}")
    print()
    for name in sorted(SPELLED & set(common)):
        print(f"{name}  said: {' '.join(REFERENCE[name].split())}")
        for label in labels:
            print(f"      {label}: {hypothesis_of(tables[label][name])[0]}")
    print()
    for label in labels:
        minutes = summaries[label]["sent_s"] / 60
        provider = "mai" if "mai" in label else "scribe"
        print(f"{label}: {minutes:.1f} min of audio sent, ${minutes * PRICE_PER_HOUR[provider] / 60:.3f}")


if __name__ == "__main__":
    main()
