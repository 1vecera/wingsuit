"""Run a longer task through Omarchy's computer use (Claude with the agentdesk MCP) for comparison: long_agentdesk.py TASK [RUNS].

Run inside the private stage through run.sh. The sandbox is prepared exactly as for wingsuit; the truth comes from the
same check. Each run appends one JSON line to ../tmp/runs/long/agentdesk.jsonl.
"""

import contextlib
import json
import os
import subprocess
import sys
import time

from long_runs import DESK, HOME, OUT, PORT, STAGE, _read_log, _save_picture, open_programs
from long_tasks import Context, convert_template, make_tasks

from wingsuit.wire import WaylandError

MODEL = os.environ.get("MODEL", "opus")


def main() -> None:
    """Run the task RUNS times and print one line per run."""
    name, runs = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 1
    first = int(os.environ.get("FIRST_RUN", "1"))
    convert_template(STAGE)
    task = make_tasks(port=PORT, home=HOME)[name]
    for run in range(first, first + runs):
        socket = open_programs(task)
        before = len(_read_log())
        seconds, calls, result = _run_claude(task.text)
        time.sleep(2.0)
        try:
            correct, truth = task.check(Context(home=HOME, events=_read_log()[before:]))
        except (OSError, ValueError, KeyError) as error:
            correct, truth = False, f"could not read the result: {error!r}"
        with contextlib.suppress(WaylandError):  # the agent may stop the desktop when it is done
            _save_picture(socket, OUT / f"agentdesk-{name}-{run}-end.png")
        record = {
            "label": "agentdesk", "task": name, "run": run, "correct": correct, "truth": truth, "seconds": seconds,
            "calls": len(calls), "actions": calls, "result": result, "model": MODEL,
        }
        with (OUT / "agentdesk.jsonl").open("a") as runs_file:
            runs_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"agentdesk {name} {run}: {'CORRECT' if correct else 'WRONG'} ({truth}) | {seconds:.1f} s, {len(calls)} calls", flush=True)


def _run_claude(task: str) -> tuple[float, list[str], str]:
    """Give the task to Claude with only the agentdesk tools; return its seconds from start to result, its actions and its words."""
    keep = ("XDG_", "HYPRLAND", "WAYLAND", "AGENTDESK", "PATH", "DBUS")
    server = {"command": DESK[0], "args": [*DESK[1:], "mcp"], "env": {k: v for k, v in os.environ.items() if k.startswith(keep)}}
    config = STAGE / "mcp.json"
    config.write_text(json.dumps({"mcpServers": {"agentdesk": server}}))
    command = ["claude", "-p", task, "--model", MODEL, "--effort", "low", "--mcp-config", str(config), "--strict-mcp-config"]
    command += ["--tools", "", "--setting-sources", "", "--allowedTools", "mcp__agentdesk", "--output-format", "stream-json"]
    command += ["--verbose"]
    environment = {k: v for k, v in os.environ.items() if k not in {"CLAUDECODE", "CLAUDE_CODE_ENTRYPOINT"}}
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True, env=environment)
    started, calls, result, seconds = None, [], "", 0.0
    for raw in process.stdout:
        event = json.loads(raw)
        if event["type"] == "system" and event.get("subtype") == "init":
            started = time.monotonic()
        if event["type"] == "assistant":
            content = event["message"]["content"]
            calls += [item["input"].get("action", item["name"]) for item in content if item["type"] == "tool_use"]
        if event["type"] == "result":
            seconds, result = time.monotonic() - started, event.get("result") or ""
    process.wait()
    return round(seconds, 2), calls, result


if __name__ == "__main__":
    main()
