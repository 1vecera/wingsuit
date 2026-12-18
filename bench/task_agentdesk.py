"""Time today's agentdesk MCP with Claude on the booking task. Run inside the private stage."""

import json, os, pathlib, subprocess, sys, time, urllib.request

PORT, MODEL = os.environ.get("PORT", "8792"), sys.argv[1] if len(sys.argv) > 1 else "opus"
DESK = ["python3", "-B", os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk")]
TASK = ("In the browser that is already open, book a table for Jana Nováková, 4 guests, on 2026-12-19, on the terrace, "
        "with the kitchen note 'One guest is vegan', and an email reminder. Finish the booking.")
subprocess.run([*DESK, "start"], check=True)
subprocess.run([*DESK, "open", "--cmd", f"chromium --disable-extensions --app=http://127.0.0.1:{PORT}/task"], check=False)
time.sleep(4)
subprocess.run([*DESK, "windows", "maximize"], check=False)
keep = ("XDG_", "HYPRLAND", "WAYLAND", "AGENTDESK", "PATH", "DBUS")
config = {"mcpServers": {"agentdesk": {"command": DESK[0], "args": [*DESK[1:], "mcp"], "env": {k: v for k, v in os.environ.items() if k.startswith(keep)}}}}
path = pathlib.Path(os.environ["XDG_RUNTIME_DIR"]) / "mcp.json"
path.write_text(json.dumps(config))
command = ["claude", "-p", TASK, "--model", MODEL, "--effort", "low", "--mcp-config", str(path), "--strict-mcp-config", "--tools", "", "--setting-sources", "",
           "--allowedTools", "mcp__agentdesk", "--output-format", "stream-json", "--verbose"]
process, started, calls = subprocess.Popen(command, stdout=subprocess.PIPE, stdin=subprocess.DEVNULL, text=True), None, []
for raw in process.stdout:
    event = json.loads(raw)
    if event["type"] == "system" and event.get("subtype") == "init":
        started = time.time()
    if event["type"] == "assistant":
        calls += [c["input"].get("action", c["name"]) for c in event["message"]["content"] if c["type"] == "tool_use"]
    if event["type"] == "result":
        print("seconds", round(time.time() - started, 1), "turns", event.get("num_turns"), "calls", len(calls), calls, event.get("result"))
print([e for e in json.load(urllib.request.urlopen(f"http://127.0.0.1:{PORT}/log")) if e["k"] == "booked"][-1:])
