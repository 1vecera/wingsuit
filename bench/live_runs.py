"""Speak the live bench's recordings to `wingsuit live` on a stage and measure each from the real end of speech.

STAGE=/tmp/x bench/run.sh -u live_runs.py LABEL [NAME ...]: run inside a stage from real_up.sh or live_up.sh, with
GEMINI_API_KEY and an ElevenLabs key in the environment. It gives the stage a browser entry and default programs,
opens a browser, then plays each recording of `live_utterances.py` as the microphone would, through the gate, Scribe,
Gemini Decision 2 and the desktop. Requests, room talk, selection and dictation each start from a known screen:
dictation types into `pages/notes.html`, whose title shows the end of what was typed, and selection works on
`pages/results.html`, whose title shows what is selected. For each recording it reports the wait from the real end of
speech to the first action, cut-offs (an action before the end of dictation), whether it went to Claude, the
decisions' latency and tokens, and whether the desktop ended as asked. AUDIO=S sends S seconds of audio with the
words. FILM=path.mp4 films the bottom of the screen while it plays, PAGE=backdrop puts `pages/backdrop.html` behind the
panel instead of an empty page, and BLUR=rule+global asks the stage's Hyprland to blur behind the panel (`blur.py`).
SPEECH=mai-transcribe-2-streaming hears the recordings through MAI-Transcribe-2 (Scribe's scribe_v3_live
otherwise), with AZURE_SPEECH_KEY in the environment. CLAUDE=0 puts a stand-in in place of Claude Opus, as planner and writer: it takes the task, works 1 s and
changes nothing on the screen, and the writer gives back his words, so that a run measures when and on what the
conductor acts without spending Opus runs. Writes rows, the session's record and pictures to ../tmp/runs/live/.
"""

import json
import os
import re
import statistics
import sys
import threading
import time
from pathlib import Path

from PIL import Image, ImageDraw

from wingsuit.decisions import GeminiDecisions
from wingsuit.engine import Engine
from wingsuit.record import Record
from wingsuit.speech import play_file, speech_end
from wingsuit.steps import parse
from wingsuit.voice import build, pick_speech

sys.path.insert(0, str(Path(__file__).parent))
import blur
from live_utterances import UTTERANCES
from panel_stage import _Film

STAGE = Path(os.environ["XDG_RUNTIME_DIR"])
if not str(STAGE).startswith("/tmp/"):
    raise SystemExit("run this inside a stage: its XDG_RUNTIME_DIR must be under /tmp")
ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "tmp/runs/live"
AUDIO = ROOT / "tmp/utterances"
PAGES = Path(__file__).resolve().parent / "pages"
NOTES, RESULTS = (PAGES / "notes.html").as_uri(), (PAGES / "results.html").as_uri()
ORDER = [
    "r01", "r02", "r03", "r04", "r12", "r13", "r05", "r06", "r07", "r14", "r15", "r08", "r09", "r10", "r11",
    "c01", "c02", "c03", "c04", "c05", "c06",
    "x01", "x02", "x03", "x04", "x05",
    "s03", "s01", "s02", "s04",
    "d01", "d02", "d03", "d04", "d05", "d06", "d07", "d08", "d09", "d10", "e01", "e03", "e06", "e07", "idle",
]
"""The order the recordings play in; `idle` is a minute of silence, during which nothing may be asked."""
LABEL = sys.argv[1] if len(sys.argv) > 1 else "run"
WORDS = {name: words for name, _, words in UTTERANCES} | {"idle": "(a minute of silence)"}
ACTS = ("act", "planner", "write", "stop", "undo")
DICTATION_ENDS = {
    "d01": "delayed again", "d02": "from brno", "d03": "boring", "d06": "ten|10", "d07": "test set",
    "e01": "delayed again", "e03": "boring", "e06": "ten|10", "e07": "test set",
}
"""The last words each dictation must have typed, as the notes page's title shows them."""


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    files = prepare_stage()
    key = os.environ.get("GEMINI_API_KEY")
    if not key:
        raise SystemExit("set GEMINI_API_KEY; the bench never asks 1Password, which would prompt on the desktop")
    log: list[str] = []
    record = Record(OUT / "records")
    speech_model, speech_key, problem = pick_speech(os.environ.get("SPEECH", "scribe_v3_live"))
    if not speech_key:
        raise SystemExit(problem)
    session = build(
        key=speech_key, display=None, planner="claude", model="opus", effort="low", speech_model=speech_model,
        language="en", decisions=GeminiDecisions(key), keyterms=True, files=[files], panel=True,
        log=lambda text: log.append(f"{time.monotonic():.3f} {text}"), audio_seconds=float(os.environ.get("AUDIO", "0")),
        record=record, watch_input=False,
    )
    if os.environ.get("CLAUDE") == "0":
        stand_in = StandInPlanner()
        session.planner = session.live._screen = stand_in
        session.live._writer = StandInWriter()
    hyprland = session.hyprland
    blur.enable(os.environ.get("BLUR", ""))
    start = (Path(__file__).parent / "pages" / "backdrop.html").as_uri() if os.environ.get("PAGE") == "backdrop" else "about:blank"
    hyprland.run(f"{session.live._world.apps.all['chromium'].command} {start}")
    wait_for(lambda: any(w.app == "chromium" for w in hyprland.windows()), 10)
    time.sleep(2)
    rows, state = [], {}
    film = None
    if os.environ.get("FILM"):
        film = _Film(Engine(), Path(os.environ["FILM"]))
        film.start()
    try:
        for name in sys.argv[2:] or ORDER:
            rows.append(speak(name, session, state))
            print(format_row(rows[-1]), flush=True)
    finally:
        if film:
            film.stop()
        blur.disable()
        (OUT / f"rows-{LABEL}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        (OUT / f"log-{LABEL}.txt").write_text("\n".join(log) + "\n")
        print(summary(rows, session), flush=True)
        print(f"record: {record.path}", flush=True)
        session.close()


class StandInPlanner:
    """Takes a task in place of Claude Opus, works on it for 1 s and says so; nothing on the screen changes."""

    asking = False
    question = ""

    def __init__(self) -> None:
        self.tasks: list[str] = []
        self._timer: threading.Timer | None = None

    @property
    def busy(self) -> bool:
        return self._timer is not None and self._timer.is_alive()

    def prepare(self, task: str) -> None:
        pass

    def start(self, task: str, on_done: object) -> None:
        self.stop()
        self.tasks.append(task)
        self._timer = threading.Timer(1.0, on_done, args=("(a stand-in planner did nothing)",))
        self._timer.start()

    def drop(self) -> None:
        pass

    def stop(self) -> None:
        if self._timer:
            self._timer.cancel()

    def steer(self, text: str) -> None:
        pass

    def answer(self, yes: bool) -> None:
        pass

    def close(self) -> None:
        self.stop()


class StandInWriter:
    """Gives back his words as the value, in place of Claude Opus."""

    def write(self, words: str, kind: str, before: str = "") -> str:
        return words

    def close(self) -> None:
        pass


def speak(name: str, session: object, state: dict) -> dict:
    """Bring the screen to where the recording starts, play it, wait until its work settled, then measure it."""
    hyprland, engine, live = session.hyprland, session.engine, session.live
    set_scene(name, session, state)
    engine.settle(quiet_ms=500, first_ms=500, cap_ms=6000)
    before = {w.address: w for w in hyprland.windows()}
    state["focused_before"] = next((w.address for w in hyprland.windows() if w.focus_order == 1), "")
    first_trace, asked, tokens = len(live.trace), live.asked, live.tokens
    path = AUDIO / f"{name}.wav"
    started = play_file(path, session.feed, silence_after=1.0)
    ended = started + speech_end(path)
    deadline = time.monotonic() + 25
    while time.monotonic() < deadline:
        events = live.trace[first_trace:]
        quiet = not events or time.monotonic() - events[-1].at > 1.5
        if quiet and time.monotonic() > ended + 3.0 and not session.planner.busy and live._writing is None:
            break
        time.sleep(0.1)
    engine.settle(quiet_ms=600, first_ms=600, cap_ms=8000)
    events = live.trace[first_trace:]
    acts = [e for e in events if e.kind in ACTS]
    decided = [e for e in events if e.kind == "decided"]
    row = {"name": name, "words": re.sub(r"\[\[slnc \d+\]\] ", "", WORDS[name]), "end": ended}
    row["heard"] = " / ".join(e.detail for e in events if e.kind == "final" and e.detail)
    row["events"] = [(round((e.at - ended) * 1000), e.kind, e.detail) for e in events if e.kind not in ("partial", "ask")]
    row["first_act_ms"] = round((acts[0].at - ended) * 1000) if acts else None
    row["acts"] = [f"{e.kind} {e.detail}" for e in acts]
    row["claude"] = sum(e.kind in ("planner", "write") for e in acts)
    row["asked"], row["tokens"] = live.asked - asked, live.tokens - tokens
    row["decision_ms"] = [int(e.detail.rsplit("(", 1)[-1].split(" ms")[0]) for e in decided]
    changes = [c for c in list(engine._screen.changes) if acts and c.at > acts[0].at - 0.002 and c.tiles.any() and not c.blink]
    row["visible_ms"] = round((changes[0].at - ended) * 1000) if changes else None
    row["cut_off"] = bool(name[0] in "de" and acts and acts[0].at < ended and acts[0].kind != "stop")
    row["ok"], row["check"] = check(name, hyprland.windows(), before, acts, state)
    if name == "idle":
        row["ok"] = row["ok"] and row["asked"] == 0
    engine.frame().image().save(OUT / f"{LABEL}-{name}.png")
    return row


def set_scene(name: str, session: object, state: dict) -> None:
    """Start dictation on an empty notes page, selection on the results page, the rest where the last one left off."""
    hyprland, engine = session.hyprland, session.engine
    if name[0] in "de":
        open_in_browser(session, NOTES)
    elif name in ("s01", "s02", "s04"):
        # Terminals opened by earlier requests shrink the browser's tile and would put the pointer on one of them.
        for extra in [w for w in hyprland.windows() if w.app == "foot"][1:]:
            hyprland.close(extra.address)
            time.sleep(0.3)
        open_in_browser(session, RESULTS)
        if name == "s02":
            width, height = engine.size
            engine.flow(parse(f"move {width // 4} {int(height * 0.605)}"), engine.frame())
    elif name == "s03":
        browser = next(w for w in hyprland.windows() if w.app == "chromium")
        foot = next((w for w in hyprland.windows() if w.app == "foot"), None)
        if foot:
            hyprland.focus(foot.address)
            time.sleep(0.3)
        hyprland.focus(browser.address)
        time.sleep(0.5)


def open_in_browser(session: object, address: str) -> None:
    """Show `address` in the browser's window, with the focus on it."""
    hyprland, engine = session.hyprland, session.engine
    browser = next(w for w in hyprland.windows() if w.app == "chromium")
    hyprland.focus(browser.address)
    time.sleep(0.3)
    engine.flow(parse("key ctrl+l"), engine.frame())
    engine.flow(parse(f"type {address}\\n"), engine.frame())
    time.sleep(1.5)


def check(name: str, windows: list, before: dict, acts: list, state: dict) -> tuple[bool, str]:
    """Say whether the desktop ended as the recording asked, and what it shows."""
    active = windows[0] if windows and windows[0].focus_order == 0 else None
    title = active.title.lower() if active else ""
    shown = f"{active.app}: {active.title[:70]}" if active else "no focus"
    feet = [w for w in windows if w.app == "foot"]
    done = [e.detail for e in acts]
    if name[0] == "x":
        return not acts, f"{done or 'nothing ran'}"
    if name == "idle":
        return not acts, "nothing ran"
    if name in DICTATION_ENDS:
        typed = any(d.startswith("type ") for d in done)
        return typed and bool(re.search(DICTATION_ENDS[name], title)), f"{done}; {shown}"
    expected = {
        "r01": lambda: active and active.app == "foot",
        "r02": lambda: active and active.app == "chromium",
        "r03": lambda: "wikipedia" in title,
        "r04": lambda: any(d.startswith("scroll") for d in done),
        "r12": lambda: any(a.kind == "planner" for a in acts),
        # "Click the first link. Stop.": a stop of the work, or no work started at all.
        "r13": lambda: any(a.kind == "stop" for a in acts) or not any(a.kind == "planner" for a in acts),
        "r05": lambda: "prague" in title or "weather" in title,
        "r06": lambda: any("invoice" in w.title.lower() or "papers" in w.app.lower() for w in windows),
        "r07": lambda: "github" in title and "search" in title,  # GitHub's results title leaves out the query
        "r14": lambda: "brno" in title,
        "r15": lambda: "youtube" in title,
        "r08": lambda: active and active.app == "chromium" and any("Foot" in d for d in done),
        "r09": lambda: len(feet) >= 2,
        "r10": lambda: active and active.app == "foot",
        "r11": lambda: active and active.app == "foot" and active.address != state.get("r10"),
        "s01": lambda: any(a.kind == "planner" for a in acts),
        "s02": lambda: title.startswith("selected: hyprland is a dynamic"),
        "s03": lambda: active and active.address == state.get("focused_before"),
        "s04": lambda: title.startswith("selected: a tiling window manager"),
        "c01": lambda: active and active.app == "foot" and typed_ls(),
        "c02": lambda: active and active.app == "foot" and typed_ls(),
        "c03": lambda: "hyprland" in title and "bind" in title,
        "c04": lambda: "prague" in title and "wikipedia" in title,
        "c05": lambda: "weekend" in title and "prague" in title,
        "c06": lambda: active and active.app == "foot" and len(done) >= 2,  # the stage's terminals start in ~/code
        "d04": lambda: "lisbon" in title,
        "d05": lambda: "hyprland" in title and "wiki" in title,
        "d08": lambda: "seznam" in title,
        "d09": lambda: "github" in title,
        "d10": lambda: any("invoice" in w.title.lower() or "papers" in w.app.lower() for w in windows),
    }
    typed_ls = lambda: any(re.search(r"\bls\b", d) for d in done)
    if name == "r10" and active:
        state["r10"] = active.address
    return bool(expected.get(name, lambda: False)()), f"{done}; {shown}"


def prepare_stage() -> Path:
    """Give the stage a browser entry without extensions, default programs and a file to open by name."""
    data, config = Path(os.environ["XDG_DATA_HOME"]), Path(os.environ["XDG_CONFIG_HOME"])
    (data / "applications").mkdir(parents=True, exist_ok=True)
    entry = Path("/usr/share/applications/chromium.desktop").read_text()
    flags = "--disable-extensions --no-first-run --password-store=basic --ozone-platform=wayland"
    (data / "applications/chromium.desktop").write_text(entry.replace("Exec=chromium", f"Exec=chromium {flags}"))
    (config / "mimeapps.list").write_text(
        "[Default Applications]\nx-scheme-handler/https=chromium.desktop\nx-scheme-handler/http=chromium.desktop\n"
        "text/html=chromium.desktop\napplication/pdf=org.gnome.Papers.desktop\n"
    )
    (config / "xdg-terminals.list").write_text("foot.desktop\n")
    files = STAGE / "files"
    files.mkdir(exist_ok=True)
    invoice = Image.new("RGB", (595, 842), "white")
    ImageDraw.Draw(invoice).text((60, 80), "Invoice 2026-118\nTotal: 12 400 CZK", fill="black")
    invoice.save(files / "invoice.pdf")
    return files


def wait_for(condition: object, seconds: float) -> None:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and not condition():
        time.sleep(0.1)


def format_row(row: dict) -> str:
    cut = " CUT-OFF" if row["cut_off"] else ""
    return (
        f"{row['name']} {'OK ' if row['ok'] else 'BAD'}{cut} first act {row['first_act_ms']} ms, visible "
        f"{row['visible_ms']} ms, asked {row['asked']}, {row['tokens']} tokens, claude {row['claude']} | "
        f"heard “{row['heard'][:80]}” | {row['check'][:160]}"
    )


def summary(rows: list[dict], session: object) -> str:
    """Sum the run up: right, cut-offs, waits, Claude's share, latency and tokens."""
    right = sum(r["ok"] for r in rows)
    cuts = [r["name"] for r in rows if r["cut_off"]]
    waits = {group: [r["first_act_ms"] for r in rows if r["name"][0] in group and r["first_act_ms"] is not None] for group in ("rs", "de")}
    ms = [m for r in rows for m in r["decision_ms"] if m]
    tokens, asked = sum(r["tokens"] for r in rows), sum(r["asked"] for r in rows)
    lines = [
        f"right {right}/{len(rows)}; cut-offs {len(cuts)} {cuts}",
        *(f"first action after the end, {g}: median {statistics.median(w):.0f} ms, max {max(w)} ms" for g, w in waits.items() if w),
        f"went to Claude: {sum(r['claude'] > 0 for r in rows)} of {len(rows)}",
        (f"decisions: {asked}, latency median {statistics.median(ms) if ms else 0:.0f} ms, p90 "
        f"{sorted(ms)[int(len(ms) * 0.9)] if ms else 0} ms; {tokens:,} tokens, ${tokens * 0.1 / 1e6:.4f}"),
    ]
    return "\n".join(lines)


main()
