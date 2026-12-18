"""Measure how long it takes from the end of his speech to the first thing Wingsuit visibly does.

`wingsuit latency` reads the session records that `wingsuit live` keeps, and the terminal view of `wingsuit live` runs
the same `Tracker` on the events as they happen, so both mean the same by the number. The end of speech is the last moment the
voice gate heard his voice, which every question to the decision model carries as the silence so far; when the session
kept its audio, the end is read again from the audio itself. The first visible action is what the request first did: a
program started, a window focused, an address opened or a key typed straight through Hyprland, or the planner's first
step on the screen.
"""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from wingsuit.record import record_folder

__all__ = ["Sample", "Tracker", "main", "measure", "refine", "summarize"]

SCREEN = "screen"
"""The kind of request that goes to the planner: its first step on the screen is the first visible action."""
PLANNER_START = "planner start"
"""The kind of a request to the planner in a record that holds no steps, such as one from before they were kept."""
SKIPPED = ("answer", "steer")
"""Acts that are not the answer to a request's words, which never start a request."""
FRAME = 0.02
"""Seconds of audio in one frame that is measured for loudness."""
ROOM_SHARE, FLOOR = 2.5, 0.003
"""How many times louder than the quiet part of a stretch a frame must be to count as voice, and the least level, as a
share of full scale; the voice gate counts sound the same way."""
LOOK_BEFORE, LOOK_AFTER = 1.0, 0.5
"""Seconds of audio looked at before and after the gate's end of speech when the end is read again."""
FEW = 20
"""Fewer requests than this make no 95th percentile worth the name; the worst one is what the number then is."""


@dataclass(frozen=True)
class Sample:
    """One request's wait: when his speech ended, when Wingsuit first acted, and the kind of request, in session seconds."""

    request: int
    kind: str
    ended: float
    acted: float

    @property
    def seconds(self) -> float:
        return self.acted - self.ended


class Tracker:
    """Follow a session's events and report each request's first visible action once, with the wait since he stopped."""

    def __init__(self, *, steps: bool = True) -> None:
        """`steps` says the record holds the planner's steps; without them the planner's start is the nearest to an action."""
        self._steps = steps
        self._ended: dict[int, float] = {}
        self._resolved: int | None = None
        self._planning: int | None = None
        self._done: set[int] = set()

    def feed(self, event: str, t: float, fields: dict) -> Sample | None:
        """Take one event of the session at second `t`; return the sample it completes, if any."""
        if event == "ask":
            silence = float(fields.get("silence") or 0.0)
            if silence > 0:
                self._ended[fields["request"]] = t - silence
        elif event == "decided" and fields.get("plan") not in ("wait", "prepare"):
            self._resolved = fields.get("request")
        elif event == "planner":
            self._planning = self._resolved
            if not self._steps:
                return self._sample(self._planning, PLANNER_START, t)
        elif event == "act":
            detail = str(fields.get("detail", ""))
            kind = detail.partition(" ")[0]
            if kind not in SKIPPED:
                return self._sample(self._resolved, kind, t)
        elif event == "step" and self._planning is not None:
            request, self._planning = self._planning, None
            return self._sample(request, SCREEN, t)
        return None

    def _sample(self, request: int | None, kind: str, at: float) -> Sample | None:
        if request is None or request in self._done or request not in self._ended:
            return None
        self._done.add(request)
        return Sample(request=request, kind=kind, ended=self._ended[request], acted=at)


def measure(path: Path) -> list[Sample]:
    """Return every request's sample from one session record, with the end of speech read again from kept audio."""
    events = list(_read(path))
    tracker, samples, stretches = Tracker(steps=any(event == "step" for event, _, _ in events)), [], []
    for event, t, fields in events:
        if event == "audio":
            stretches.append((float(fields["at"]), float(fields["offset"]), float(fields["seconds"])))
        if sample := tracker.feed(event, t, fields):
            samples.append(sample)
    audio = path.with_suffix(".wav")
    if stretches and audio.exists():
        pcm = np.frombuffer(audio.read_bytes()[44:], dtype="<i2")
        samples = [refine(sample, pcm, stretches) for sample in samples]
    return samples


def refine(sample: Sample, pcm: np.ndarray, stretches: Sequence[tuple[float, float, float]], rate: int = 16_000) -> Sample:
    """Move the end of speech to the last loud frame of the kept audio near it, when a kept stretch covers that moment.

    A stretch is `(at, offset, seconds)`: where it starts in the session, in the audio file and how long it is. A frame
    is voice when it is `ROOM_SHARE` times as loud as the quietest fifth of the stretch, and at least `FLOOR`.
    """
    for at, offset, seconds in stretches:
        if not at <= sample.ended <= at + seconds:
            continue
        first, last = round(offset * rate), round((offset + seconds) * rate)
        frames = _loudness(pcm[first:last], round(FRAME * rate))
        if not len(frames):
            return sample
        voice = frames >= max(ROOM_SHARE * np.percentile(frames, 20), FLOOR * 32768)
        near = np.arange(len(frames)) * FRAME + at
        voiced = voice & (near >= sample.ended - LOOK_BEFORE) & (near <= sample.ended + LOOK_AFTER)
        if voiced.any():
            return replace(sample, ended=float(near[voiced][-1] + FRAME))
        return sample
    return sample


def summarize(samples: Iterable[Sample]) -> dict[str, dict[str, float]]:
    """Return for each kind of request, and for all, how many there were and their median, 95th percentile and worst wait.

    A planner's start is a row of its own and not part of `all`, since the planner has not yet done anything visible.
    """
    by_kind: dict[str, list[float]] = defaultdict(list)
    for sample in samples:
        by_kind[sample.kind].append(sample.seconds)
        if sample.kind != PLANNER_START:
            by_kind["all"].append(sample.seconds)
    return {
        kind: {"n": len(waits), "median": statistics.median(waits), "p95": _nearest_rank(waits, 0.95), "worst": max(waits)}
        for kind, waits in sorted(by_kind.items(), key=lambda item: (item[0] == "all", item[0]))
    }


def main(argv: list[str] | None = None) -> int:
    """Print the table for the records named, or else for every record kept on this computer."""
    parser = argparse.ArgumentParser(prog="wingsuit latency", description="From the end of speech to the first action.")
    parser.add_argument("records", nargs="*", type=Path, help="session records (default: all in the record folder)")
    arguments = parser.parse_args(argv)
    paths = arguments.records or sorted(record_folder().glob("*.jsonl"))
    samples, used = [], []
    for path in paths:
        try:
            found = measure(path)
        except (OSError, ValueError, KeyError) as error:
            print(f"wingsuit: cannot read {path}: {error}", file=sys.stderr)
            continue
        if found:
            samples += found
            used.append(path)
    if not samples:
        print("No request with a first visible action in these records.", file=sys.stderr)
        return 1
    print(render(summarize(samples), used))
    return 0


def render(table: dict[str, dict[str, float]], paths: Sequence[Path]) -> str:
    """Return the table as text, with the records it comes from."""
    total = table.get("all", {"n": 0})["n"]
    lines = [
        f"From the end of his speech to the first visible action, {total:.0f} requests in {len(paths)} session(s):",
        f"  {'kind':10} {'n':>4} {'median':>8} {'p95':>8} {'worst':>8}",
    ]
    for kind, row in table.items():
        mark = "*" if row["n"] < FEW else " "
        lines.append(
            f"  {kind:10} {row['n']:4.0f} {row['median']:7.2f}s {row['p95']:7.2f}s{mark}{row['worst']:7.2f}s"
        )
    if any(row["n"] < FEW for row in table.values()):
        lines.append(f"  * fewer than {FEW} requests: the 95th percentile is only the worst of them")
    if PLANNER_START in table:
        lines.append("  planner start: its record holds no steps, so this runs to the planner's start, not its first step")
    lines.append("  records: " + ", ".join(path.name for path in paths))
    return "\n".join(lines)


def _nearest_rank(waits: Sequence[float], share: float) -> float:
    ordered = sorted(waits)
    return ordered[max(0, math.ceil(share * len(ordered)) - 1)]


def _read(path: Path) -> Iterable[tuple[str, float, dict]]:
    """Yield each event of a record as its name, second and other fields; a line cut off by a crash is skipped."""
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            fields = json.loads(line)
            yield fields.pop("event"), float(fields.pop("t")), fields
        except (ValueError, KeyError):
            continue


def _loudness(pcm: np.ndarray, size: int) -> np.ndarray:
    """Return the root-mean-square level of each whole frame of `size` samples."""
    count = len(pcm) // size
    if not count:
        return np.zeros(0)
    frames = pcm[: count * size].astype(np.float64).reshape(count, size)
    return np.sqrt((frames**2).mean(axis=1))
