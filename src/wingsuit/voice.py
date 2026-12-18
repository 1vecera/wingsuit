"""`wingsuit live`: listen to the user and act on his words while he speaks, on this Hyprland desktop.

It needs a Scribe key in ELEVENLABS_API_KEY or ELEVEN_LABS_STT_TOKEN and a Gemini key for Gemini Decision 2, which
decides when he has finished and what he wants. Programs, windows, sites, files and scrolling go straight to
Hyprland; anything else, and anything the decision model is not sure of, goes to the planner, which sees the screen.
Every session keeps a record of what was heard, decided and done on this computer, for tuning.
"""

import argparse
import contextlib
import os
import shutil
import signal
import sys
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from wingsuit import takeover
from wingsuit.anchor import Anchor
from wingsuit.catalogue import FileIndex, load_apps
from wingsuit.codex import NO_CODEX, Codex, find_codex
from wingsuit.console import Console, Story, Tee, planner_name
from wingsuit.controls import Controls
from wingsuit.decisions import PRICE_PER_TOKEN, GeminiDecisions, check_decisions, find_key
from wingsuit.desktop import HyprDesktop
from wingsuit.driver import PROMPT, Brain, Claude, missing_claude
from wingsuit.endpoints import read_endpoint
from wingsuit.engine import Engine, WaylandError
from wingsuit.hyprland import Hyprland, pick_screen
from wingsuit.inkling import Inkling
from wingsuit.intent import World, focused_menu
from wingsuit.live import DecisionModel, Live
from wingsuit.live_panel import LivePanel
from wingsuit.mai import MODEL as MAI_MODEL
from wingsuit.mai import Mai, check_mai, read_azure_key
from wingsuit.memory import Memory
from wingsuit.permissions import COUNTDOWN, MODES, notice, rules
from wingsuit.planning import PlannerWork
from wingsuit.record import AudioRecord, Record, prune_audio
from wingsuit.settings import CLAUDE, ConfigError, add_browser_argument, add_claude_argument, resolve
from wingsuit.speech import CHUNK_MS, Gate, Heard, Microphone, Scribe, Tail, check_scribe, play_file, read_key
from wingsuit.turn import HeardTurn, SmartTurn, TurnAudio
from wingsuit.values import ClaudeWriter
from wingsuit.window import Window

__all__ = ["Session", "build", "main", "parse_arguments"]

LIVE_NOTE = """The task comes from speech recognition, so it may hold small errors: do what the user meant.
The user is watching the screen, not reading replies, so do not use say.
The picture does not show the mouse pointer; the line after the task says where it rests. "This", "that" and "here"
mean what is under the pointer, or else what is selected or in focus. Select text by triple X Y for a paragraph,
double X Y for a word or drag X1 Y1 X2 Y2 for a span.
Work only in the window you were given and on the screen shown: keys that belong to the desktop, such as Super
combinations and Alt+Tab, are refused, so use the mouse and the application's own keys, and say in done what could not
be done in this window.
Write nothing but commands: a line that is not a command is ignored, and nobody reads your notes.
A request with no clear end, such as "make it pretty", is done with two or three clear changes, then done naming them;
never keep polishing. Words such as "it", "the other one" or "like before" refer to the list of what he asked earlier,
below the task, and a note in brackets after the task says which when it is known.
Say in done, in one sentence, what you made or changed and where, such as "Drew a flower on slide 2": later requests
refer to it."""
MEMORY_FOR_PLANNER = 900
"""Characters of the session's memory that go to the planner below each task."""
EXIT_DONE, EXIT_FAILED = 0, 1
NO_BROWSER = (
    "the browser command `{command}` cannot start: there is no `{program}` program on the PATH. Fix --browser-command, "
    "WINGSUIT_BROWSER_COMMAND or browser_command in ~/.config/wingsuit/config.toml"
)
HEAR_AUDIO = 0.0
"""Seconds of his last words' audio sent to the decision model beside the words; see the bench's report for why."""
DEFAULT_SPEECH, FALLBACK_SPEECH = "scribe_v3_live", MAI_MODEL
"""The model that hears him unless he names one, and the one that takes over when there is no ElevenLabs key but there
is an Azure speech key.

On the bench's 44 recordings Scribe v3 Live was first to words (0.71 s after speech starts against MAI-Transcribe-2's
0.83 to 0.93 s), committed as soon (0.56 s after speech ends at a 0.2 s cut, against 0.55 s at MAI's 0.15 s) and made
fewer word errors (9.6 % on the requests against 12.6 %), at $0.22 an hour against $0.54 (README, `speech_compare.py`).
"""
MAI_SILENCE = 0.15
"""Seconds of silence after which MAI-Transcribe-2's phrase is committed: on the bench its commit came 0.55 s after
speech ended at 0.15 s and 0.67 s at 0.3 s, and no request was cut off, since the conductor joins every phrase."""
NO_AZURE_KEY = "set AZURE_SPEECH_KEY to an Azure Speech key (region swedencentral) for MAI-Transcribe-2"
NO_SCRIBE_KEY = "set ELEVENLABS_API_KEY to an ElevenLabs key for Scribe Realtime"
KEYTERMS = ("Hyprland", "Omarchy", "GitHub", "YouTube", "Wikipedia", "Wikipedie", "Chromium", "Firefox", "terminál")
KEYTERM_COUNT, KEYTERM_CHARACTERS = 100, 1000
"""Scribe's limits: at most 100 keyterms of 1,000 characters together."""


@dataclass(kw_only=True)
class Session:
    """Everything one live session runs on, so that the command and the bench assemble it the same way."""

    engine: Engine
    hyprland: Hyprland
    live: Live
    speech: Scribe | Mai
    """What hears him: Scribe or MAI-Transcribe-2, whichever `--speech-model` chose."""
    gate: Gate
    planner: PlannerWork
    panel: LivePanel
    record: Record
    events: Tee
    """Where every event goes: the record, and the terminal view when there is one."""
    feed: Callable[[bytes, float], None]
    """Where each chunk of the microphone goes: the gate, Smart Turn's audio, and the kept audio."""
    writer: ClaudeWriter | None = None
    watch: takeover.Watch | None = None
    """The watch of the user's own mouse and keyboard, when the desktop can tell."""
    screen: str = ""
    """The first line to say: which screen the work and the panel are on, and why."""
    audio: AudioRecord | None = None
    """The kept audio of his speech, beside the record, or None."""

    def close(self) -> None:
        """Stop listening and acting, then let go of the desktop."""
        self.speech.close()
        self.live.close()
        self.planner.close()
        if self.writer:
            self.writer.close()
        self.panel.close()
        if self.watch:
            self.watch.close()
        self.hyprland.close_connection()
        self.engine.close()
        if self.audio:
            self.audio.close()
        self.record.close()


def main(argv: list[str] | None = None) -> int:
    """Run `wingsuit live` until Ctrl-C, or until the recordings given with --play have been heard."""
    arguments = parse_arguments(argv)
    started = time.monotonic()
    try:
        chosen = resolve(claude=arguments.claude_command, browser=arguments.browser_command)
    except ConfigError as error:
        print(f"wingsuit: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(chosen.line(), flush=True)
    claude, browser = chosen.claude.words, chosen.browser.words
    if browser and not shutil.which(browser[0]):
        print(f"wingsuit: {NO_BROWSER.format(command=chosen.browser.text, program=browser[0])}", file=sys.stderr)
        return EXIT_FAILED
    speech_model, key, note = pick_speech(arguments.speech_model)
    if not key:
        print(f"wingsuit: {note}", file=sys.stderr)
        return EXIT_FAILED
    arguments.speech_model = speech_model
    if arguments.planner == "claude" and not shutil.which(claude[0]):
        print(f"wingsuit: {missing_claude(claude)}", file=sys.stderr)
        return EXIT_FAILED
    if arguments.planner == "chatgpt" and not find_codex():
        print(f"wingsuit: {NO_CODEX}", file=sys.stderr)
        return EXIT_FAILED
    gemini_key, missing = find_key()
    if not gemini_key:
        print(f"wingsuit: {missing}", file=sys.stderr)
        return EXIT_FAILED
    decisions = GeminiDecisions(gemini_key)
    problems: list[str] = []
    checks = [
        threading.Thread(target=lambda: problems.append(check_speech(speech_model, key, arguments.language)), daemon=True),
        threading.Thread(target=lambda: problems.append(check_decisions(decisions)), daemon=True),
    ]
    for checking in checks:
        checking.start()
    console = None
    if not arguments.plain and sys.stdout.isatty():
        named = planner_name(arguments.planner, model=arguments.model)
        console = Console(Story(command="live", planner=named, mode=arguments.mode))
    try:
        session = build(
            key=key,
            display=arguments.display,
            planner=arguments.planner,
            model=arguments.model,
            effort=arguments.effort,
            speech_model=arguments.speech_model,
            language=arguments.language,
            decisions=decisions,
            audio_seconds=arguments.hear_audio,
            keyterms=not arguments.no_keyterms,
            files=arguments.files,
            panel=not arguments.no_window,
            log=lambda text: print(f"{time.monotonic() - started:7.2f}  {text}", flush=True),
            voice_level=arguments.voice_level,
            mode=arguments.mode,
            countdown=0.0 if arguments.no_countdown else COUNTDOWN,
            watch_input=not arguments.no_takeover,
            console=console,
            keep_audio=arguments.keep_audio,
            output=arguments.output,
            claude=claude,
            browser=browser,
        )
    except (WaylandError, OSError) as error:
        print(f"wingsuit: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(session.screen, flush=True)
    if note:
        print(f"wingsuit: {note}", flush=True)
    for checking in checks:
        checking.join()
    if problem := next((problem for problem in problems if problem), ""):
        session.close()
        print(f"wingsuit: {problem}", file=sys.stderr)
        return EXIT_FAILED
    named = planner_name(arguments.planner, model=arguments.model)
    counted = 0.0 if arguments.no_countdown else COUNTDOWN
    audio = str(session.audio.path) if session.audio else ""
    session.events.write(
        "session", command="live", planner=named, mode=arguments.mode, record=str(session.record.path), audio=audio,
        notice=notice(arguments.mode, counted),
    )
    _prune_audio(session)
    if console:
        console.start()
    else:
        print(notice(arguments.mode, counted), flush=True)
        print(f"Keeping a record of this session, on this computer only: {session.record.path}", flush=True)
        if audio:
            print(f"Keeping the audio of your speech beside it, on this computer only: {audio}", flush=True)
    try:
        return _listen(session, arguments)
    finally:
        session.close()
        if console:
            console.close()
        _tell_what_it_cost(session)
        _prune_audio(session)


def _listen(session: "Session", arguments: argparse.Namespace) -> int:
    """Hear the recordings given with --play, or the microphone until Ctrl-C or until it stops by itself."""
    if arguments.play:
        print(f"Listening with {arguments.speech_model}; planner {arguments.planner}.", flush=True)
        for path in arguments.play:
            play_file(path, session.feed)
        time.sleep(3)
        _tell_what_was_heard(session.gate)
        return EXIT_DONE
    muted = "the microphone sends only silence: is it muted? Check with `wpctl status`"
    try:
        microphone = Microphone(session.feed, on_muted=lambda: print(f"wingsuit: {muted}", flush=True))
    except OSError as error:
        print(f"wingsuit: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(f"Listening with {arguments.speech_model}; planner {arguments.planner}. Ctrl-C ends it.", flush=True)
    stopped = _wait_for_ctrl_c(microphone.ended)
    microphone.close()
    _tell_what_was_heard(session.gate)
    if not stopped:
        print("wingsuit: the microphone stopped: check that it is still connected, with `wpctl status`", file=sys.stderr)
        return EXIT_FAILED
    return EXIT_DONE



def _tell_what_it_cost(session: Session) -> None:
    """Say how often the decision model was asked, what that cost, and where the session's record is."""
    live = session.live
    dollars = live.tokens * PRICE_PER_TOKEN
    print(
        f"Asked Gemini Decision 2 {live.asked} times, {live.tokens:,} tokens, ${dollars:.4f}. "
        f"The session's record: {session.record.path}"
        + (f"; the audio of your speech: {session.audio.path}" if session.audio else ""),
        flush=True,
    )


def _prune_audio(session: Session) -> None:
    """Keep only the newest 2 GB of kept audio in the records' folder, and say so when older audio goes."""
    if session.audio is None:
        return
    removed, freed = prune_audio(session.record.path.parent, current=session.audio.path)
    if removed:
        print(
            f"wingsuit: deleted the {removed} oldest audio file{'s' * (removed > 1)} ({freed / 1e6:.0f} MB) to keep "
            "the newest 2 GB of audio; the text records stay.",
            flush=True,
        )


def _tell_what_was_heard(gate: Gate) -> None:
    """Say how loud the room was, from what level sound counted as voice, and how much audio went to Scribe."""
    print(
        f"Heard the room at {gate.room:.4f}; a voice counted from {gate.threshold:.4f}. "
        f"{gate.sent * CHUNK_MS / 1000:.1f} s of audio went to speech recognition in {gate.openings} stretches.",
        flush=True,
    )


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the options from `argv`, or else from the command line."""
    parser = argparse.ArgumentParser(prog="wingsuit", description="Work on this Linux desktop by speaking.")
    commands = parser.add_subparsers(dest="command", required=True)
    live = commands.add_parser("live", help="listen and act while you speak")
    live.add_argument(
        "--planner",
        choices=("claude", "inkling", "chatgpt", "openai"),
        default="claude",
        help="who plans screen work; chatgpt is GPT-6 Luna on your ChatGPT plan through a signed-in Codex; openai is "
        "the endpoint WINGSUIT_OPENAI_BASE_URL, _MODEL and _API_KEY name",
    )
    live.add_argument("--model", default="opus", help="the Claude model that plans screen work (default: opus)")
    live.add_argument("--effort", default="low", help="Claude's effort (default: low)")
    add_claude_argument(live)
    add_browser_argument(live)
    live.add_argument(
        "--mode",
        choices=MODES,
        default="auto",
        help="auto asks before anything that sends, buys, publishes or deletes; bypass never asks (default: auto)",
    )
    live.add_argument(
        "--no-countdown",
        action="store_true",
        help=f"in bypass mode, do not wait {COUNTDOWN:g} s, with Stop, before it sends, buys, publishes or deletes",
    )
    live.add_argument(
        "--no-takeover",
        action="store_true",
        help="keep working when you use the mouse or keyboard, instead of pausing until you are still",
    )
    live.add_argument(
        "--speech-model",
        help=f"who hears you: {DEFAULT_SPEECH}, or another Scribe Realtime model (ElevenLabs, the default), or "
        f"{MAI_MODEL} (Microsoft, which also takes over when only its key is set)",
    )
    live.add_argument(
        "--language", default="en", help="the main language and others it may hear, such as cs,en (default: en)"
    )
    live.add_argument(
        "--hear-audio",
        type=float,
        default=HEAR_AUDIO,
        help="seconds of your last words' audio the decision model hears beside the words (default: %(default)s)",
    )
    live.add_argument("--no-keyterms", action="store_true", help="do not bias Scribe towards the names of programs")
    live.add_argument("--display", help="the Wayland desktop to work on (default: this session)")
    live.add_argument(
        "--output",
        help="the screen to work on and show the panel on, by name such as DP-1 (default: the one with the focus)",
    )
    live.add_argument("--files", type=Path, action="append", help="folders whose files can be opened by name")
    live.add_argument("--no-window", action="store_true", help="show nothing on the screen, only in the terminal")
    live.add_argument("--plain", action="store_true", help="print one line per event, as a log, instead of the live view")
    live.add_argument("--play", type=Path, nargs="+", help="hear these 16 kHz WAV recordings instead of the microphone")
    live.add_argument(
        "--no-keep-audio",
        dest="keep_audio",
        action="store_false",
        help="keep no audio of your speech beside the session's record (kept by default, on this computer only)",
    )
    live.add_argument(
        "--voice-level",
        type=float,
        help="the level, as a share of full scale, from which sound counts as voice (default: learnt from the room)",
    )
    return parser.parse_args(argv)


def build(
    *,
    key: str,
    display: str | None,
    planner: str,
    model: str,
    effort: str,
    speech_model: str,
    language: str,
    decisions: DecisionModel,
    keyterms: bool,
    files: list[Path] | None,
    panel: bool,
    log: Callable[[str], None],
    voice_level: float | None = None,
    audio_seconds: float = 0.0,
    record: Record | None = None,
    mode: str = "auto",
    countdown: float = 0.0,
    watch_input: bool = True,
    console: Console | None = None,
    keep_audio: bool = False,
    output: str | None = None,
    claude: Sequence[str] = CLAUDE,
    browser: Sequence[str] = (),
) -> Session:
    """Connect to the desktop and Hyprland, read the programs and files, open the panel and start listening.

    It works on the screen `output` names, such as `DP-1`, or else the one with the focus now, and shows the panel there.

    `decisions` decides what the words mean, and Smart Turn hears in each silence whether he has finished;
    `audio_seconds` of his last words go to the decision model beside them. `keep_audio` keeps his speech beside the
    session's record. `claude` starts every Claude process and `browser`, when given, opens every web address.
    `mode` is `auto`, which asks before anything that sends, buys, publishes or deletes, or `bypass`, which never
    asks. `console`, when given, shows every event in the terminal; `log` then stays quiet.
    """
    pause = _start_watch(display, enabled=watch_input and display != "agentdesk")
    screen, why = pick_screen(output, display)
    try:
        engine = Engine(display, takeover=pause.takeover if pause else None, output=screen)
        hyprland = Hyprland()
    except BaseException:
        if pause:
            pause.close()
        raise
    apps = load_apps(data_dirs=_data_dirs(), config_dirs=_config_dirs(), terminal=_terminal())
    index = FileIndex(roots=files or [Path.home()])
    index.start()
    world = World(apps=apps, windows=hyprland.windows, files=index)
    record = record or Record()
    events = Tee(record, console)
    if console:
        log = lambda text: None
    controls = Controls(
        out=None if console else _LogStream(log),
        answers=None,
        timeout=30.0,
        mode=mode,
        countdown=countdown,
        watch=events.write,
    )
    stops: list[Callable[[], None]] = []
    on_press = lambda button: stops[0]() if button == "stop" and stops else controls.press(button)
    bypass = mode == "bypass"
    gates: list[Gate] = []
    window = (
        _open_panel(
            engine,
            on_press=on_press,
            bypass=bypass,
            level=lambda: gates[0].loudness if gates else 0.0,
            output=engine.screen_name if display in (None, os.environ.get("WAYLAND_DISPLAY")) else pick_screen(None, None)[0],
        )
        if panel
        else None
    )
    live_panel = LivePanel(window)
    controls.window = live_panel
    desktop = HyprDesktop(hyprland, apps=apps, hands=engine, browser=browser, output=engine.screen_name or screen)
    memory = Memory()
    watching = engine.takeover
    work = PlannerWork(
        screen=engine,
        make_brain=lambda: _make_brain(
            planner, size=engine.size, model=model, effort=effort, rules=rules(mode, countdown), claude=claude
        ),
        controls=controls,
        on_step=controls.show,
        context=lambda: _context_note(desktop, memory, engine.screen_name, world),
        watch=events.write,
        anchor=lambda: Anchor(desktop, user_since=watching.user_since, clock=watching.now) if watching else None,
    )
    writer = ClaudeWriter(command=claude) if shutil.which(claude[0]) else None
    tail = Tail(audio_seconds)
    turn_audio = TurnAudio()
    end_of_turn = _load_end_of_turn(turn_audio)
    live = Live(
        world=world,
        desktop=desktop,
        screen=work,
        panel=live_panel,
        decisions=decisions,
        writer=writer,
        recorder=events,
        voice_at=lambda: gates[0].voice_at if gates else None,
        audio=tail.audio if audio_seconds > 0 else None,
        turn=end_of_turn,
        log=log,
        memory=memory,
    )
    stops.append(lambda: (work.stop(), live.stop()))
    if pause:
        _hook_watch(pause, controls=controls, stop=stops[0], working=lambda: work.busy)
    terms = _make_keyterms([app.name for app in apps.all.values()]) if keyterms else ()
    speech = make_speech(speech_model, key, on_heard=live.hear, language=language, keyterms=terms)
    gates.append(Gate(lambda pcm: (tail.add(pcm), speech.send(pcm)), level=voice_level))
    kept = AudioRecord(record.path.with_suffix(".wav"), record) if keep_audio else None

    def feed(pcm: bytes, at: float) -> None:
        gates[0].feed(pcm, at)
        voiced = gates[0].voice_at == at
        turn_audio.add(pcm, at, voiced)
        if kept:
            kept.add(pcm, at, voiced)

    live.start()
    return Session(
        engine=engine,
        hyprland=hyprland,
        live=live,
        speech=speech,
        gate=gates[0],
        planner=work,
        panel=live_panel,
        record=record,
        events=events,
        feed=feed,
        writer=writer,
        audio=kept,
        watch=pause,
        screen=f"Screen: {engine.describe_screen()} ({why}).",
    )


def pick_speech(chosen: str | None) -> tuple[str, str, str]:
    """Return the speech model to use, its key, and a line to say; the key is empty when there is none to use.

    `chosen` is what `--speech-model` named, or None for the default, Scribe Realtime when an ElevenLabs key is set
    and else MAI-Transcribe-2 when an Azure speech key is, which the line then says.
    """
    if chosen:
        if chosen.startswith("scribe"):
            return chosen, read_key(), "" if read_key() else NO_SCRIBE_KEY
        return chosen, read_azure_key(), "" if read_azure_key() else NO_AZURE_KEY
    if read_key():
        return DEFAULT_SPEECH, read_key(), ""
    if read_azure_key():
        return FALLBACK_SPEECH, read_azure_key(), f"no ElevenLabs key, so MAI-Transcribe-2 ({FALLBACK_SPEECH}) hears you"
    return DEFAULT_SPEECH, "", f"{NO_SCRIBE_KEY}; or {NO_AZURE_KEY}"


def check_speech(model: str, key: str, language: str) -> str:
    """Open one session of the speech service and return a line that says what to do, or an empty string."""
    if model.startswith("scribe"):
        return check_scribe(key, model=model, language=language)
    return check_mai(key)


def make_speech(model: str, key: str, *, on_heard: Callable[[Heard], None], language: str, keyterms: tuple[str, ...]):
    """Return the session that hears him: MAI-Transcribe-2, or a Scribe model biased towards `keyterms`."""
    if model.startswith("scribe"):
        return Scribe(key, on_heard=on_heard, model=model, language=language, commit="vad", silence=0.3, keyterms=keyterms)
    return Mai(key, on_heard=on_heard, language=language, silence=MAI_SILENCE)


def _start_watch(display: str | None, *, enabled: bool) -> takeover.Watch | None:
    """Start the watch of the user's own mouse and keyboard on `display`, or return None, saying so when it cannot."""
    if not enabled:
        return None
    try:
        return takeover.start(display, on_pause=lambda: None, on_resume=lambda: None, on_escape=lambda: None)
    except WaylandError as error:
        print(f"Your mouse and keyboard are not watched: {error}.", flush=True)
        return None


def _hook_watch(
    watch: takeover.Watch, *, controls: Controls, stop: Callable[[], None], working: Callable[[], bool]
) -> None:
    """Let the watch pause the work, say so through `controls`, and stop everything on Esc twice."""
    point = watch.takeover
    point.on_pause, point.on_resume = controls.paused, controls.resumed
    point.on_escape = lambda: (controls.print("Esc twice pressed: stopped"), stop())
    point.working = working
    for missing in watch.notes:
        print(missing, flush=True)


def _load_end_of_turn(audio: TurnAudio) -> HeardTurn | None:
    """Load Smart Turn, fetching its weights the first time; without it, say so once and let Gemini decide alone."""
    try:
        return HeardTurn(audio, SmartTurn())
    except (OSError, ImportError, RuntimeError) as error:
        print(f"wingsuit: no end-of-turn model ({error}); Gemini alone decides when you have finished", file=sys.stderr)
        return None


def _context_note(desktop: HyprDesktop, memory: Memory, screen: str, world: World) -> str:
    """Say for the planner where the pointer rests, which screen it works on, the keys of the program in focus, and what
    he asked earlier in the session."""
    lines = [_pointer_note(desktop), f"The screen in use is {screen}; stay on it." if screen else "", _keys_note(desktop, world)]
    if earlier := memory.render(MEMORY_FOR_PLANNER):
        lines.append(f"What he asked earlier in this session, newest first:\n{earlier}")
    return "\n".join(line for line in lines if line)


def _keys_note(desktop: HyprDesktop, world: World) -> str:
    """Say for the planner which keys the program in focus has, so that it presses them instead of clicking."""
    try:
        menu = focused_menu(world, desktop.windows(), elsewhere=False)
    except (OSError, ValueError, KeyError):
        return ""
    return menu.hint() if menu else ""


def _pointer_note(desktop: HyprDesktop) -> str:
    """Say where the mouse pointer rests, for the planner, whose picture leaves it out."""
    try:
        point = desktop.pointer()
    except (OSError, ValueError, KeyError):
        return ""
    return f"The mouse pointer rests at {point[0]} {point[1]}." if point else ""


class _LogStream:
    """A text stream for the controls' printing that passes each line to the log."""

    def __init__(self, log: Callable[[str], None]) -> None:
        self._log = log

    def write(self, text: str) -> int:
        for line in text.strip().splitlines():
            self._log(line.split("  ", 1)[-1])
        return len(text)

    def flush(self) -> None:
        pass


def _make_keyterms(names: list[str]) -> tuple[str, ...]:
    """Return the words Scribe should expect: a few fixed names, then short program names, within Scribe's limits."""
    terms = list(KEYTERMS)
    for name in sorted(set(names), key=len):
        if len(terms) >= KEYTERM_COUNT or sum(map(len, terms)) + len(name) > KEYTERM_CHARACTERS:
            break
        if len(name) <= 24 and name not in terms:
            terms.append(name)
    return tuple(terms)


def _make_brain(
    planner: str, *, size: tuple[int, int], model: str, effort: str, rules: str = "", claude: Sequence[str] = CLAUDE
) -> Brain:
    """Start a planner with `rules` below its prompt: Inkling on Cerebras, Luna through Codex, the endpoint the
    environment names, or Claude."""
    if planner == "inkling":
        return Inkling(size, rules=rules)
    prompt = "\n".join(part for part in (PROMPT.format(width=size[0], height=size[1]), LIVE_NOTE, rules) if part)
    if planner == "chatgpt":
        return Codex(prompt)
    if planner == "openai":
        endpoint = read_endpoint()
        if endpoint is None:
            raise OSError("--planner openai needs WINGSUIT_OPENAI_BASE_URL and WINGSUIT_OPENAI_MODEL")
        return Inkling(size, endpoint=endpoint, rules=rules)
    return Claude(prompt, model=model, effort=effort, command=claude)


def _open_panel(
    engine: Engine, *, on_press: Callable[[str], None], bypass: bool, level: Callable[[], float], output: str | None
) -> Window | None:
    """Open the panel on this session, on the screen `output` names, without reserving space, and keep the engine out.

    `level` says how loud his voice is, for the panel's light.
    """
    try:
        window = Window(
            os.environ.get("WAYLAND_DISPLAY"),
            on_press=on_press,
            reserve=False,
            bypass=bypass,
            level=level,
            output=output or None,
        )
    except WaylandError as error:
        print(f"No panel: {error}.", flush=True)
        return None
    engine.keep_out(window.box)
    return window


def _data_dirs() -> list[str]:
    home = os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share")
    return [home, *(os.environ.get("XDG_DATA_DIRS") or "/usr/local/share:/usr/share").split(":")]


def _config_dirs() -> list[str]:
    home = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    return [home, *(os.environ.get("XDG_CONFIG_DIRS") or "/etc/xdg").split(":")]


def _terminal() -> str:
    return "xdg-terminal-exec" if shutil.which("xdg-terminal-exec") else "foot -e"


def _wait_for_ctrl_c(ended: threading.Event) -> bool:
    """Wait for Ctrl-C and return True, or return False once `ended` is set."""
    stopped = threading.Event()
    signal.signal(signal.SIGINT, lambda number, frame: stopped.set())
    with contextlib.suppress(KeyboardInterrupt):
        while not stopped.wait(0.2) and not ended.is_set():
            pass
    return stopped.is_set()


if __name__ == "__main__":
    raise SystemExit(main())
