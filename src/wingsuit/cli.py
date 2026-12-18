"""Give wingsuit one task from the command line, such as `wingsuit "book the 14:00 slot for Jana"`."""

import argparse
import contextlib
import dataclasses
import json
import os
import signal
import sys
import threading
from collections.abc import Sequence
from pathlib import Path

from wingsuit import agentdesk, check, codex, ranking, takeover
from wingsuit.codex import CHATGPT_HOST, Codex, Turn
from wingsuit.console import Console, Story
from wingsuit.controls import Controls, Hands
from wingsuit.driver import (
    CHECKED,
    OFFLINE,
    PROMPT,
    Brain,
    Claude,
    Driver,
    PlannerMissing,
    Report,
    can_reach,
    can_reach_claude,
)
from wingsuit.engine import Engine, WaylandError
from wingsuit.hyprland import pick_screen
from wingsuit.inkling import Inkling
from wingsuit.permissions import COUNTDOWN, MODES, notice, rules
from wingsuit.settings import CLAUDE, ConfigError, add_claude_argument, resolve
from wingsuit.steps import parse
from wingsuit.window import Window

__all__ = ["choose_planner", "is_same_desktop", "main", "parse_arguments", "summarize"]

EXIT_DONE, EXIT_FAILED, EXIT_STOPPED = 0, 1, 130
PLANNERS = {
    "claude": "Claude {model}, {effort} effort",
    "inkling": "Inkling 2 Small on Cerebras",
    "chatgpt": "GPT-6 Luna on your ChatGPT plan, through Codex",
}


def main(argv: list[str] | None = None) -> int:
    """Run one task on the desktop and return the exit code: 0 done, 1 not done, 130 stopped by the user."""
    arguments = parse_arguments(argv)
    try:
        chosen = resolve(claude=arguments.claude_command)
    except ConfigError as error:
        print(f"wingsuit: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(chosen.line(browser=False), flush=True)
    claude = chosen.claude.words
    planner, note = choose_planner(arguments.planner, fast=arguments.fast, key=os.environ.get("CEREBRAS_API_KEY"))
    countdown = 0.0 if arguments.no_countdown else COUNTDOWN
    online: list[bool] = []
    reach = {"claude": lambda: can_reach_claude(), "chatgpt": lambda: can_reach(CHATGPT_HOST)}
    checking = threading.Thread(target=lambda: online.append(reach.get(planner, lambda: True)()), daemon=True)
    checking.start()
    heard: list[Controls] = []
    """The controls, once they exist, which the takeover watch's hooks reach."""
    watch_input = _start_takeover(arguments, heard)
    screen, why = pick_screen(arguments.output, arguments.display)
    try:
        engine = Engine(arguments.display, takeover=watch_input.takeover if watch_input else None, output=screen)
    except WaylandError as error:
        if watch_input:
            watch_input.close()
        print(f"wingsuit: {error}", file=sys.stderr)
        return EXIT_FAILED
    print(f"Screen: {engine.describe_screen()} ({why}).", flush=True)
    checking.join()
    if not online[0]:
        print(f"wingsuit: {codex.OFFLINE if planner == 'chatgpt' else OFFLINE}", file=sys.stderr)
        _close(engine, watch_input)
        return EXIT_FAILED
    try:
        brain = _start_planner(
            planner,
            size=engine.size,
            model=arguments.model,
            effort=arguments.effort,
            checked=not arguments.no_check,
            rules=rules(arguments.mode, countdown),
            claude=claude,
        )
    except PlannerMissing as error:
        print(f"wingsuit: {error}", file=sys.stderr)
        _close(engine, watch_input)
        return EXIT_FAILED
    except OSError as error:
        print(f"wingsuit: the planner did not start: {error}", file=sys.stderr)
        _close(engine, watch_input)
        return EXIT_FAILED
    ways = {"model": arguments.model, "effort": arguments.effort, "claude": claude}
    judge, unchecked = _start_judge(skip=arguments.no_check, **ways)
    lister = _start_lister(arguments.task, judge=judge, **ways)
    named = PLANNERS[planner].format(model=arguments.model.title(), effort=arguments.effort)
    console = None
    if not arguments.plain and sys.stdout.isatty():
        console = Console(Story(command="task", planner=named.split(",")[0], mode=arguments.mode))
    watch = console.write if console else lambda event, **fields: None
    controls = Controls(
        out=None if console else sys.stdout,
        answers=_find_answers(),
        timeout=arguments.confirm_timeout,
        mode=arguments.mode,
        countdown=countdown,
        watch=watch,
    )
    heard.append(controls)
    hands = Hands(engine, task=arguments.task)
    window = (
        None
        if arguments.no_window
        else _open_window(engine, controls=controls, display=arguments.display, bypass=arguments.mode == "bypass")
    )
    if window:
        window.show(arguments.task)
    driver = Driver(
        hands,
        parse,
        brain,
        tell=controls.say,
        max_turns=arguments.max_turns,
        on_step=controls.show,
        ask=controls.ask,
        watch=watch,
    )
    controls.on_stop = lambda: _halt(hands, driver)
    _catch_ctrl_c(controls)
    if console:
        watch(
            "session", command="task", planner=named.split(",")[0], mode=arguments.mode, task=arguments.task,
            notice=notice(arguments.mode, countdown),
        )
        console.start()
    else:
        print(notice(arguments.mode, countdown), flush=True)
    escape = " or Esc twice" if watch_input and watch_input.escape else ""
    print(f"{note}{named} plans; stop {'in the window or ' if window else ''}with Ctrl-C{escape}.{unchecked}", flush=True)
    for missing in watch_input.notes if watch_input else []:
        print(missing, flush=True)
    try:
        code, summary = _work(
            driver, task=arguments.task, controls=controls, hands=hands, judge=judge, lister=lister, trace=arguments.trace,
            turns=brain.turns if isinstance(brain, Codex) else [],
        )
        if console:
            console.close()
        print(summary, flush=True)
    finally:
        if console:
            console.close()
        if window:
            window.close()
        brain.close()
        for helper in (judge, lister):
            if helper:
                helper.close()
        _close(engine, watch_input)
    return code


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the task and the options from `argv`, or else from the command line."""
    parser = argparse.ArgumentParser(prog="wingsuit", description="Do one task on this Linux desktop, fast.")
    parser.add_argument("task", nargs="+", help="what to do, in plain words")
    parser.add_argument(
        "--planner",
        choices=tuple(PLANNERS),
        default="claude",
        help="who plans: Claude on your subscription, Inkling on Cerebras, or GPT-6 Luna on your ChatGPT plan "
        "through a signed-in Codex (default: claude)",
    )
    parser.add_argument("--fast", action="store_true", help="the same as --planner inkling")
    parser.add_argument("--model", default="opus", help="the Claude model that plans (default: opus)")
    parser.add_argument("--effort", default="low", help="Claude's effort (default: low)")
    add_claude_argument(parser)
    parser.add_argument(
        "--display", help="the Wayland desktop to work on, a socket name or `agentdesk` (default: this session)"
    )
    parser.add_argument(
        "--output",
        help="the screen to work on, by name such as DP-1 (default: the one with the focus, else the first)",
    )
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="auto",
        help="auto asks before anything that sends, buys, publishes or deletes; bypass never asks (default: auto)",
    )
    parser.add_argument(
        "--no-countdown",
        action="store_true",
        help=f"in bypass mode, do not wait {COUNTDOWN:g} s, with Stop, before it sends, buys, publishes or deletes",
    )
    parser.add_argument(
        "--no-takeover",
        action="store_true",
        help="keep working when you use the mouse or keyboard, instead of pausing until you are still",
    )
    parser.add_argument("--no-check", action="store_true", help="skip the check of the result against the screen")
    parser.add_argument("--no-window", action="store_true", help="show status, questions and Stop only in the terminal")
    parser.add_argument("--plain", action="store_true", help="print one line per step, as a log, instead of the live view")
    parser.add_argument(
        "--confirm-timeout",
        type=float,
        default=30.0,
        help="seconds a question waits before it counts as No (default: 30)",
    )
    parser.add_argument("--max-turns", type=int, default=40, help="the most looks at the screen (default: 40)")
    parser.add_argument(
        "--trace", type=Path, help="write the run's report, with where each look's time went, to this JSON file"
    )
    arguments = parser.parse_args(argv)
    arguments.task = " ".join(arguments.task)
    return arguments


def choose_planner(planner: str, *, fast: bool, key: str | None) -> tuple[str, str]:
    """Return `planner`, or `inkling` for `fast`, and fall back to `claude` with a note when Inkling has no key."""
    wanted = "inkling" if fast else planner
    if wanted != "inkling" or key:
        return wanted, ""
    return "claude", f"{'--fast' if fast else '--planner inkling'} needs CEREBRAS_API_KEY, so "


def summarize(report: Report, *, finished: bool, stopped_by: str, halt_ms: float | None) -> tuple[int, str]:
    """Return the exit code and the closing line for a run that `finished` when the planner said done."""
    if stopped_by:
        halted = f"; input halted {halt_ms:.0f} ms after the press" if halt_ms is not None else ""
        return EXIT_STOPPED, f"You stopped it with {stopped_by} after {report.steps} steps{halted}."
    if finished and report.verified is False:
        return EXIT_FAILED, f"Finished in {report.seconds:.2f} s, but the check found a problem: {report.check}"
    if finished:
        checked = f"; checked in {report.check_seconds:.2f} s" if report.verified else ""
        return (
            EXIT_DONE,
            f"Done in {report.seconds:.2f} s ({report.steps} steps, {report.turns} looks{checked}): {report.result}",
        )
    return EXIT_FAILED, f"Not done after {report.seconds:.2f} s: {report.result}"


def is_same_desktop(display: str | None, session: str) -> bool:
    """Say whether the desktop to work on, `display` or else the session's, is the session `session` itself."""
    target = agentdesk.find_socket() if display == agentdesk.DISPLAY else display or session
    runtime = os.environ.get("XDG_RUNTIME_DIR", "")
    return os.path.join(runtime, target) == os.path.join(runtime, session)


def _work(
    driver: Driver,
    *,
    task: str,
    controls: Controls,
    hands: Hands,
    judge: Claude | None,
    trace: Path | None,
    turns: list[Turn] | None = None,
    lister: Claude | None = None,
) -> tuple[int, str]:
    """Run the task and return the exit code and the closing line, also when the planner or the desktop fails.

    `trace`, when given, receives the report as JSON, with `turns`, where Codex's time went in each of its turns.
    """
    controls.start()
    try:
        report = driver.run(task, judge=judge, lister=lister)
    except (OSError, RuntimeError, WaylandError) as error:
        return EXIT_FAILED, f"Failed: {error}"
    if trace:
        codex_turns = [dataclasses.asdict(turn) for turn in turns or []]
        record = {"task": task, **dataclasses.asdict(report), "codex_turns": codex_turns}
        trace.write_text(json.dumps(record, ensure_ascii=False, indent=1))
    return summarize(
        report, finished=controls.finished is not None, stopped_by=controls.stopped_by, halt_ms=hands.halt_ms
    )


def _start_takeover(arguments: argparse.Namespace, heard: list[Controls]) -> takeover.Watch | None:
    """Watch for the user's own mouse and keyboard on the desktop the task works on, unless that is a sandbox.

    The hooks reach the controls through `heard`, which holds them once they exist. Return None when the desktop
    cannot tell, after saying so.
    """
    if arguments.no_takeover or arguments.display == agentdesk.DISPLAY:
        return None
    try:
        return takeover.start(
            arguments.display,
            on_pause=lambda: heard and heard[0].paused(),
            on_resume=lambda: heard and heard[0].resumed(),
            on_escape=lambda: heard and heard[0].stop("Esc twice"),
        )
    except WaylandError as error:
        print(f"Your mouse and keyboard are not watched: {error}.", flush=True)
        return None


def _close(engine: Engine, watch_input: takeover.Watch | None) -> None:
    """Close the desktop connection, and the watch of the user's input if there was one."""
    if watch_input:
        watch_input.close()
    engine.close()


def _halt(hands: Hands, driver: Driver) -> None:
    """Refuse input at once, then stop the driver; a planner process that has gone away needs no interrupt."""
    hands.halt()
    with contextlib.suppress(OSError):
        driver.stop()


def _start_planner(
    planner: str,
    *,
    size: tuple[int, int],
    model: str,
    effort: str,
    checked: bool,
    rules: str = "",
    claude: Sequence[str] = CLAUDE,
) -> Brain:
    """Start the planner with `rules` below its prompt; Claude and Luna hear that a check follows done when one will."""
    if planner == "inkling":
        return Inkling(size, rules=rules)
    notes = [note for note in (CHECKED if checked else "", rules) if note]
    prompt = "\n".join([PROMPT.format(width=size[0], height=size[1]), *notes])
    if planner == "chatgpt":
        return Codex(prompt)
    return Claude(prompt, model=model, effort=effort, command=claude)


def _start_judge(*, skip: bool, model: str, effort: str, claude: Sequence[str] = CLAUDE) -> tuple[Claude | None, str]:
    """Start Claude to check the result, unless `skip`; without its program, return a note that nothing checks."""
    if skip:
        return None, ""
    try:
        return Claude(check.PROMPT, model=model, effort=effort, command=claude), ""
    except PlannerMissing:
        return None, f" Nothing checks the result, since there is no `{claude[0]}` program."


def _start_lister(
    task: str, *, judge: Claude | None, model: str, effort: str, claude: Sequence[str] = CLAUDE
) -> Claude | None:
    """Start the model that lists the candidates when the task picks by an order or counts and a check follows."""
    if not judge or not ranking.find_rule(task):
        return None
    try:
        return Claude(ranking.PROMPT, model=model, effort=effort, command=claude)
    except PlannerMissing:
        return None


def _find_answers() -> int | None:
    """Return stdin's file descriptor for typed answers, or None when there is no stdin."""
    try:
        return sys.stdin.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def _open_window(engine: Engine, *, controls: Controls, display: str | None, bypass: bool = False) -> Window | None:
    """Open the panel on this session; when it shares the screen with the work, keep the work and the agent out of it.

    Return None, and say why, when no panel is possible; the terminal then does its work.
    """
    session = os.environ.get("WAYLAND_DISPLAY")
    if not session:
        print("No window: this terminal runs outside a Wayland session.")
        return None
    try:
        same = is_same_desktop(display, session)
        output = engine.screen_name if same else pick_screen(None, session)[0]
        window = Window(session, on_press=controls.press, reserve=same, bypass=bypass, output=output or None)
    except WaylandError as error:
        print(f"No window: {error}.")
        return None
    if same:
        engine.keep_out(window.box)
        engine.settle()
    controls.window = window
    return window


def _catch_ctrl_c(controls: Controls) -> None:
    """Make the first Ctrl-C press Stop and a second one end the process at once.

    The signal only wakes a thread through a pipe, so that no lock is taken inside the signal handler.
    """
    reader, writer = os.pipe()
    os.set_blocking(writer, False)
    signal.signal(signal.SIGINT, lambda number, frame: None)
    signal.set_wakeup_fd(writer)

    def watch() -> None:
        os.read(reader, 1)
        controls.stop("Ctrl-C")
        os.read(reader, 1)
        if sys.__stdout__ and sys.__stdout__.isatty():
            sys.__stdout__.write("\x1b[?25h\n")
            sys.__stdout__.flush()
        os._exit(EXIT_STOPPED)

    threading.Thread(target=watch, name="wingsuit-ctrl-c", daemon=True).start()
