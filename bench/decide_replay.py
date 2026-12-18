"""Replay the bench's Scribe timelines through the real conductor and Gemini Decision 2, and keep every decision.

`uv run python bench/decide_replay.py TIMELINES.json OUT.json [--audio S] [--act] [--workers N] [NAME ...]`

Each recording's transcripts and voice reach the conductor at the moments they came from Scribe and the gate, in real
time, on a fake desktop. By default nothing may act (every threshold is out of reach), so the model is asked as the
conductor asks it until three seconds after the speech really ended, and every answer is kept with what the words
would have led to had they counted as finished. `bench/decide_tune.py` then sets the thresholds from these answers.
`--act` uses the thresholds in `wingsuit.intent` instead and keeps what ran. `--audio S` sends the last S seconds of
the recording with the words.
"""

import argparse
import json
import os
import sys
import threading
import time
import wave
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))

from fakes_live import FakeDesktop, FakePanel, FakeScreenWork, make_window

from wingsuit.catalogue import FileIndex, load_apps
from wingsuit.decisions import GeminiDecisions
from wingsuit.intent import THRESHOLDS, World, decide
from wingsuit.live import Live
from wingsuit.speech import Heard

AUDIO = ROOT / "tmp/utterances"
AFTER_END = 5.0
"""Seconds after the speech really ended during which the model is still asked, as the timelines' silence allows."""
OBSERVE = replace(THRESHOLDS, quiet=0.2, finished=1.01, finished_late=1.01, prepare=1.01, stop=1.01)
"""Nothing acts; asks while he speaks are spaced as with the lowest `quiet` the tuner tries."""
AS_IF_FINISHED = replace(THRESHOLDS, quiet=0.0, finished=0.0, finished_late=0.0, prepare=1.01, stop=1.01)
RAW = replace(AS_IF_FINISHED, addressed=0.0, kind=0.0, target=0.0, span=0.0, verbatim=0.0)
"""What the model's own first choices lead to, with no level in the way."""
SWEEP = tuple(round(level / 20, 2) for level in range(1, 21))


def world_for_bench(files: Path) -> World:
    """Return the bench's desktop: this system's programs, a browser and a terminal open, one file to open."""
    apps = load_apps(data_dirs=["/usr/share"], config_dirs=[str(files)], terminal="foot -e")
    apps.defaults |= {"x-scheme-handler/https": "chromium", "x-terminal": "foot"}
    windows = [make_window("0xa", "chromium", "Hyprland - Wikipedia", 0), make_window("0xb", "foot", "~/code", 1)]
    index = FileIndex(roots=[files])
    index.start()
    index.ready.wait(5)
    return World(apps=apps, windows=lambda: windows, files=index)


class Collector:
    """The recorder: keeps each event with the replay's time."""

    def __init__(self, started: float) -> None:
        self.started, self.events = started, []
        self._lock = threading.Lock()

    def write(self, event: str, **fields: object) -> None:
        with self._lock:
            self.events.append({"t": round(time.monotonic() - self.started, 3), "event": event, **fields})


def replay(row: dict, *, model: GeminiDecisions, world: World, audio_seconds: float, act: bool) -> dict:
    """Replay one timeline in real time and return every decision and action."""
    pcm = b""
    if audio_seconds:
        with wave.open(str(AUDIO / f"{row['name']}.wav")) as recording:
            pcm = recording.readframes(recording.getnframes())
    started = time.monotonic()
    voices = row["voices"]
    voice_at = lambda: next((started + v for t, v in reversed(voices) if t <= time.monotonic() - started), None)

    def audio() -> bytes:
        now = round((time.monotonic() - started) * 16_000) * 2
        return pcm[max(0, now - int(audio_seconds * 32_000)) : now]

    collector = Collector(started)
    desktop, screen = FakeDesktop(world.windows()), FakeScreenWork()
    decided_plans: list[dict] = []
    live = Live(
        world=world, desktop=desktop, screen=screen, panel=FakePanel(), decisions=Recording(model, world, decided_plans, started),
        recorder=collector, thresholds=THRESHOLDS if act else OBSERVE, voice_at=voice_at,
        audio=audio if audio_seconds else None, log=lambda text: None,
    )
    live.start()
    events = _with_empty_commits(row["heard"])
    for event in events:
        time.sleep(max(0.0, started + event["t"] - time.monotonic()))
        live.hear(Heard(text=event["text"], final=event["final"], at=time.monotonic(), segment=event["segment"]))
    time.sleep(max(0.0, started + row["end"] + AFTER_END - time.monotonic()))
    live.close()
    return {
        "name": row["name"], "end": row["end"], "events": collector.events, "decisions": decided_plans,
        "desktop": desktop.calls, "screen": screen.calls, "asked": live.asked, "tokens": live.tokens,
    }


class Recording:
    """The decision model, keeping each answer with when it was asked and what it would lead to if finished."""

    name = "Gemini Decision 2"

    def __init__(self, model: GeminiDecisions, world: World, kept: list[dict], started: float) -> None:
        self._model, self._world, self._kept, self._started = model, world, kept, started

    def decide(self, content, questions):
        from wingsuit.intent import Question

        sent = time.monotonic() - self._started
        decided = self._model.decide(content, questions)
        a = decided.answers
        text = content[0]["text"]
        words = text.split("“", 1)[1].split("”", 1)[0]
        silence = float(text.split("silent for ", 1)[1].split(" s", 1)[0]) if "silent for" in text else 0.0
        entry = {
            "sent": round(sent, 3), "back": round(time.monotonic() - self._started, 3), "ms": round(decided.ms),
            "tokens": decided.tokens, "audio_tokens": decided.audio_tokens, "words": words, "silence": silence,
            "finished": round(a["finished"].yes, 4), "addressed": round(a["addressed"].yes, 4),
            "stop": round(a["stop"].yes, 4), "kind": a["kind"].value, "kind_confidence": round(a["kind"].confidence, 4),
            "correction": round(a["correction"].yes, 4) if "correction" in a else None,
        }
        question = _LAST_QUESTION.pop(id(questions), None)
        if isinstance(question, Question):
            entry["would"] = _plan(decide(question, decided, self._world, AS_IF_FINISHED))
            entry["raw"] = _plan(decide(question, decided, self._world, RAW))
            entry["target_sure"] = self._highest(question, decided, "target", "unsure which")
            entry["span_sure"] = self._highest(question, decided, "span", "unsure where the value is")
            entry["verbatim"] = round(a["verbatim"].yes, 4) if "verbatim" in a else None
            entry["any_window"] = round(a["any_window"].yes, 4) if "any_window" in a else None
        self._kept.append(entry)
        return decided

    def _highest(self, question, decided, field: str, unsure: str) -> float:
        """Return the highest level of `field` at which the plan is not given up as `unsure`, 0 if none is."""
        kept = [level for level in SWEEP if unsure not in decide(question, decided, self._world, replace(RAW, **{field: level})).why]
        return max(kept, default=0.0)


def _plan(plan) -> dict:
    """Keep what a plan does: its step, its action's label or its task, why, and the kind of value to write."""
    return {"step": plan.step, "label": plan.action.label if plan.action else plan.task, "why": plan.why, "kind": plan.kind}


_LAST_QUESTION: dict[int, object] = {}


def _remember_questions() -> None:
    """Let the recording model see the Question object each request was made from, to say what it would lead to."""
    import wingsuit.live as live_module

    original = live_module.ask

    def ask(*args, **kwargs):
        question = original(*args, **kwargs)
        _LAST_QUESTION[id(question.questions)] = question
        return question

    live_module.ask = ask


def _with_empty_commits(heard: list[dict]) -> list[dict]:
    """Add the empty commit Scribe sends for a stretch whose partial words it took back, as the client now passes on."""
    events, committed = [], {e["segment"] for e in heard if e["final"]}
    seen: set[int] = set()
    for event in heard:
        for segment in sorted(seen - committed):
            if segment < event["segment"]:
                events.append({"t": event["t"], "text": "", "final": True, "segment": segment})
                committed.add(segment)
        seen.add(event["segment"])
        events.append(event)
    return events


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("timelines", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--audio", type=float, default=0.0)
    parser.add_argument("--act", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    _remember_questions()
    rows = [row for row in json.loads(arguments.timelines.read_text()) if not arguments.names or row["name"] in arguments.names]
    files = ROOT / "tmp/runs/decide/files"
    files.mkdir(parents=True, exist_ok=True)
    (files / "invoice.pdf").write_bytes(b"%PDF-1.4\n")
    world = world_for_bench(files)
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("set GEMINI_API_KEY; the bench never asks 1Password, which would prompt on the desktop")
    results: list[dict] = []
    pending = list(rows)
    lock = threading.Lock()

    def worker() -> None:
        model = GeminiDecisions(key)
        while True:
            with lock:
                if not pending:
                    break
                row = pending.pop(0)
            result = replay(row, model=model, world=world, audio_seconds=arguments.audio, act=arguments.act)
            with lock:
                results.append(result)
            print(f"{row['name']}: {result['asked']} asks, {result['tokens']} tokens", flush=True)
        model.close()

    threads = [threading.Thread(target=worker) for _ in range(arguments.workers)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    arguments.out.write_text(json.dumps(sorted(results, key=lambda r: r["name"]), ensure_ascii=False, indent=1))
    asked = sum(r["asked"] for r in results)
    tokens = sum(r["tokens"] for r in results)
    print(f"{asked} asks, {tokens:,} tokens, ${tokens * 0.10 / 1e6:.3f}")


if __name__ == "__main__":
    main()
