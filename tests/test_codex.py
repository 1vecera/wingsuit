"""Luna through Codex: lines stream as written, nothing but text gets through, and every failure ends in one line."""

import json
import queue
import threading
import time
from types import SimpleNamespace

import pytest

from wingsuit import cli, codex, voice
from wingsuit.codex import (
    API_KEY,
    HUNG,
    NO_CODEX,
    SIGNED_OUT,
    Codex,
    LockBroken,
    lock_down,
    sandbox,
)
from wingsuit.driver import CHECKED, PlannerMissing

DELTA = "item/agentMessage/delta"


def said(text: str) -> dict:
    return {"method": DELTA, "params": {"delta": text}}


def item(event: str, kind: str) -> dict:
    return {"method": f"item/{event}", "params": {"item": {"type": kind}}}


def ended(status: str = "completed", error: dict | None = None, *, turn: str = "turn-1") -> dict:
    return {"method": "turn/completed", "params": {"turn": {"id": turn, "status": status, "error": error}}}


class FakeCodex:
    """A `codex app-server` that answers the start-up requests and plays `turns`, one list of messages per turn.

    A callable in a turn's list runs before the next message goes out, so a test can wait for the consumer. Every
    message Wingsuit sends is kept in `received`; an interrupt ends the running turn as Codex does.
    """

    def __init__(self, turns: list[list], *, account: dict | None = None) -> None:
        self.received: list[dict] = []
        self._turns, self._account = turns, account if account is not None else {"type": "chatgpt"}
        self._out: queue.Queue[str | None] = queue.Queue()
        self.stdin, self.stdout, self.stderr = self, iter(self._out.get, None), iter(())
        self.returncode = None

    def write(self, text: str) -> None:
        message = json.loads(text)
        self.received.append(message)
        answers = {
            "initialize": {},
            "account/read": {"account": self._account or None},
            "thread/start": {"thread": {"id": "thread"}},
            "turn/start": {"turn": {"id": f"turn-{len(self.sent('turn/start'))}"}},
        }
        if message.get("method") in answers:
            self._put({"id": message["id"], "result": answers[message["method"]]})
        if message.get("method") == "turn/start":
            threading.Thread(target=self._play, args=(self._turns.pop(0),), daemon=True).start()
        if message.get("method") == "turn/interrupt":
            self._put(ended("interrupted", turn=message["params"]["turnId"]))

    def flush(self) -> None:
        pass

    def close(self) -> None:
        pass

    def terminate(self) -> None:
        self._out.put(None)

    def kill(self) -> None:
        self.terminate()

    def wait(self, timeout: float | None = None) -> int:
        return 0

    def sent(self, method: str) -> list[dict]:
        return [message for message in self.received if message.get("method") == method]

    def _play(self, turn: list) -> None:
        for message in turn:
            if callable(message):
                message()
            else:
                self._put(message)

    def _put(self, message: dict) -> None:
        self._out.put(json.dumps(message) + "\n")


def start(
    monkeypatch,
    process: FakeCodex,
    *,
    tools: list[str] | None = None,
    status: str = "Logged in using ChatGPT",
    seeing=None,
) -> Codex:
    monkeypatch.setattr(codex, "find_codex", lambda: "/usr/bin/codex")
    signed_in = SimpleNamespace(returncode=1 if "Not" in status else 0, stdout=status, stderr="")
    monkeypatch.setattr(codex.subprocess, "run", lambda *arguments, **keywords: signed_in)
    monkeypatch.setattr(codex, "lock_down", lambda program, model: ["--disable", "shell_tool"])
    monkeypatch.setattr(codex, "visible_tools", seeing or (lambda program, arguments: tools or []))
    monkeypatch.setattr(codex.subprocess, "Popen", lambda *arguments, **keywords: process)
    return Codex("plan")


def test_each_line_comes_out_as_soon_as_it_is_written(monkeypatch):
    first_taken = threading.Event()
    turn = [said("click 10 "), said("20\ntype Ja"), lambda: first_taken.wait(2), said("na\n")]
    turn += [item("completed", "agentMessage"), item("started", "agentMessage"), said("done Booked")]
    turn += [item("completed", "agentMessage"), ended()]
    lines = start(monkeypatch, FakeCodex([turn])).lines("Task: book", b"jpeg")
    asked = time.monotonic()
    assert next(lines) == "click 10 20"
    assert time.monotonic() - asked < 1, "the first line came while Codex was still writing the second"
    first_taken.set()
    assert list(lines) == ["type Jana", "done Booked"], "a second message starts a new line, though no newline came"


def test_the_thread_has_no_environment_runs_read_only_and_is_never_saved(monkeypatch):
    process = FakeCodex([[said("look\n"), ended()]])
    list(start(monkeypatch, process).lines("Task: x", b"jpeg"))
    thread = process.sent("thread/start")[0]["params"]
    assert (thread["environments"], thread["sandbox"], thread["approvalPolicy"], thread["ephemeral"]) == (
        [], "read-only", "never", True,
    )
    turn = process.sent("turn/start")[0]["params"]
    assert turn["input"][0] == {"type": "image", "url": "data:image/jpeg;base64,anBlZw=="}
    assert turn["effort"] == "none"


def test_a_request_to_run_a_command_is_refused_and_stops_the_turn(monkeypatch):
    approval = {"id": 90, "method": "item/commandExecution/requestApproval", "params": {"command": "rm -rf ~"}}
    process = FakeCodex([[said("click 1 2\n"), approval]])
    with pytest.raises(LockBroken, match="asked Codex for a command"):
        list(start(monkeypatch, process).lines("Task: x"))
    assert {"id": 90, "result": {"decision": "cancel"}} in process.received
    assert process.sent("turn/interrupt")


def test_any_step_beyond_text_stops_the_turn(monkeypatch):
    process = FakeCodex([[item("started", "reasoning"), item("started", "commandExecution")]])
    with pytest.raises(LockBroken, match="a commandExecution step"):
        list(start(monkeypatch, process).lines("Task: x"))
    assert process.sent("turn/interrupt")


def test_a_codex_that_would_offer_any_tool_is_not_used(monkeypatch):
    planner = start(monkeypatch, FakeCodex([]), tools=["exec"])
    with pytest.raises(RuntimeError, match=r"still offers the model tools \(exec\)"):
        list(planner.lines("Task: x"))


def test_a_codex_whose_tools_cannot_be_seen_is_not_used(monkeypatch):
    def unreadable(program, arguments):
        raise ValueError("Expecting value: line 1 column 1")

    planner = start(monkeypatch, FakeCodex([]), seeing=unreadable)
    with pytest.raises(RuntimeError, match="could not see which tools this Codex offers"):
        list(planner.lines("Task: x"))


def test_a_hung_turn_is_cut_off_with_one_line_though_codex_keeps_retrying(monkeypatch):
    monkeypatch.setattr(codex, "SILENCE", 0.2)
    retry = {"method": "error", "params": {"error": {"message": "stream disconnected"}, "willRetry": True}}
    retrying = [step for _ in range(20) for step in (lambda: time.sleep(0.05), retry)]
    process = FakeCodex([[said("click 1 2\n"), *retrying]])
    asked = time.monotonic()
    with pytest.raises(RuntimeError, match="did not answer for 0 s, so the turn was cut off") as raised:
        list(start(monkeypatch, process).lines("Task: x"))
    assert time.monotonic() - asked < 0.6, "cut off while Codex was still retrying, a second before it would stop"
    assert "\n" not in str(raised.value) and process.sent("turn/interrupt")
    assert HUNG.startswith("Luna did not answer")


@pytest.mark.parametrize(
    ("status", "account", "told"),
    [
        ("Not logged in", {"type": "chatgpt"}, SIGNED_OUT),
        ("Logged in using an API key - sk-...", {"type": "chatgpt"}, API_KEY),
        ("Logged in using ChatGPT", {}, SIGNED_OUT),
        ("Logged in using ChatGPT", {"type": "apiKey"}, API_KEY),
    ],
)
def test_a_codex_without_a_chatgpt_sign_in_says_how_to_sign_in(monkeypatch, status, account, told):
    with pytest.raises(RuntimeError) as raised:
        list(start(monkeypatch, FakeCodex([], account=account), status=status).lines("Task: x"))
    assert str(raised.value) == told and "codex login" in told


def test_a_used_up_plan_says_until_when_and_what_else_plans(monkeypatch):
    limits = {"method": "account/rateLimits/updated", "params": {"rateLimits": {"primary": {"resetsAt": 1799077069}}}}
    error = {"message": "You've hit your usage limit", "codexErrorInfo": "usageLimitExceeded"}
    failed = {"method": "error", "params": {"error": error, "willRetry": False}}
    process = FakeCodex([[limits, failed, ended("failed")]])
    with pytest.raises(RuntimeError, match=r"Codex limit is used up until 04 January .*: plan with Claude"):
        list(start(monkeypatch, process).lines("Task: x"))


def test_a_missing_codex_is_named_with_what_to_install(monkeypatch):
    monkeypatch.setattr(codex, "find_codex", lambda: None)
    with pytest.raises(PlannerMissing) as raised:
        Codex("plan")
    assert str(raised.value) == NO_CODEX


CATALOGUE = {"models": [{"slug": "gpt-6-luna", "tool_mode": "code_mode_only", "multi_agent_version": "v2",
                         "apply_patch_tool_type": "freeform", "supports_search_tool": True, "priority": 2}]}


def fake_run(features: str, servers: list[str]):
    def run(command: list[str]) -> str:
        if command[1:3] == ["features", "list"]:
            return features
        if "mcp" in command:
            return json.dumps([{"name": name} for name in servers])
        return json.dumps(CATALOGUE)

    return run


def test_lock_down_turns_off_the_tools_this_codex_has_every_mcp_server_and_code_mode(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    features = "shell_tool stable true\nunified_exec stable true\nhooks stable true\nnew_thing beta false\n"
    monkeypatch.setattr(codex, "_run", fake_run(features, ["linear", "agentdesk"]))
    arguments = lock_down("/usr/bin/codex", model="gpt-6-luna")
    assert arguments[:6] == ["--disable", "shell_tool", "--disable", "unified_exec", "--disable", "hooks"]
    assert "--disable" not in arguments[6:], "only features this Codex knows, or it refuses to start"
    assert {"mcp_servers.linear.enabled=false", "mcp_servers.agentdesk.enabled=false"} <= set(arguments)
    assert "tools.experimental_request_user_input.enabled=false" in arguments
    entry = json.loads((tmp_path / "wingsuit/codex-gpt-6-luna.json").read_text())["models"][0]
    kept = {"slug": "gpt-6-luna", "supports_search_tool": False, "priority": 2, "experimental_supported_tools": []}
    assert entry == kept


@pytest.mark.parametrize(
    ("features", "servers", "said"),
    [("hooks stable true\n", [], "shell_tool, unified_exec"), ("shell_tool x\nunified_exec x\n", ["a.b"], "'a.b'")],
)
def test_a_codex_that_cannot_be_locked_down_is_refused(monkeypatch, features, servers, said):
    monkeypatch.setattr(codex, "_run", fake_run(features, servers))
    with pytest.raises(LockBroken, match=f"cannot turn off .*{said}"):
        lock_down("/usr/bin/codex", model="gpt-6-luna")


def test_the_sandbox_keeps_the_system_read_only_and_hides_agents_md(monkeypatch, tmp_path):
    (tmp_path / "AGENTS.md").write_text("Personal defaults")
    monkeypatch.setenv("CODEX_HOME", str(tmp_path))
    monkeypatch.setattr(codex.shutil, "which", lambda name: "/usr/bin/bwrap")
    command = " ".join(sandbox("/usr/bin/codex"))
    assert command.startswith("/usr/bin/bwrap --ro-bind / / ") and command.endswith(" /usr/bin/codex")
    assert f"--bind {tmp_path} {tmp_path}" in command and "--tmpfs /tmp" in command
    assert f"--ro-bind /dev/null {tmp_path}/AGENTS.md" in command
    monkeypatch.setattr(codex.shutil, "which", lambda name: None)
    assert sandbox("/usr/bin/codex") == ["/usr/bin/codex"]


def test_codex_gets_no_api_keys(monkeypatch):
    kept = codex._trim_environment({"HOME": "/h", "PATH": "/b", "OPENAI_API_KEY": "k", "CEREBRAS_API_KEY": "k"})
    assert kept == {"HOME": "/h", "PATH": "/b"}


def test_the_task_command_plans_with_luna_and_tells_it_a_check_follows(monkeypatch):
    assert cli.parse_arguments(["--planner", "chatgpt", "book"]).planner == "chatgpt"
    started = []
    monkeypatch.setattr(cli, "Codex", lambda prompt: started.append(prompt) or SimpleNamespace())
    cli._start_planner("chatgpt", size=(1920, 1200), model="opus", effort="low", checked=True)
    assert "1920x1200 pixels" in started[0] and started[0].endswith(CHECKED)


def test_tokens_reported_after_a_turn_ended_count_for_that_turn(monkeypatch):
    usage = {"inputTokens": 4155, "cachedInputTokens": 0, "outputTokens": 43, "reasoningOutputTokens": 0}
    late = {"method": "thread/tokenUsage/updated", "params": {"turnId": "turn-1", "tokenUsage": {"last": usage}}}
    planner = start(monkeypatch, FakeCodex([[said("done x\n"), ended(), late]]))
    list(planner.lines("Task: x"))
    for _ in range(100):
        if planner.turns[0].input_tokens:
            break
        time.sleep(0.01)
    assert (planner.turns[0].input_tokens, planner.turns[0].output_tokens) == (4155, 43)


def test_live_plans_screen_work_with_luna_when_asked(monkeypatch):
    assert voice.parse_arguments(["live", "--planner", "chatgpt"]).planner == "chatgpt"
    started = []
    monkeypatch.setattr(voice, "Codex", lambda prompt: started.append(prompt) or SimpleNamespace())
    voice._make_brain("chatgpt", size=(1920, 1200), model="opus", effort="low")
    assert "1920x1200 pixels" in started[0] and started[0].endswith(voice.LIVE_NOTE)


def test_an_offline_luna_task_stops_before_the_planner_with_one_line(monkeypatch, capsys):
    monkeypatch.setattr(cli, "can_reach", lambda host: host != "chatgpt.com")
    monkeypatch.setattr(cli, "Engine", lambda display, **keywords: SimpleNamespace(close=lambda: None, describe_screen=lambda: "DP-1"))
    assert cli.main(["--planner", "chatgpt", "book", "a", "table"]) == cli.EXIT_FAILED
    assert capsys.readouterr().err.strip() == "wingsuit: cannot reach chatgpt.com, where Luna plans: check the network"


def test_a_turn_cut_off_late_does_not_end_the_next_one(monkeypatch):
    monkeypatch.setattr(codex, "SILENCE", 0.1)
    planner = start(monkeypatch, FakeCodex([[said("click 1 2\n")], [said("done Booked\n"), ended(turn="turn-2")]]))
    with pytest.raises(RuntimeError, match="cut off"):
        list(planner.lines("Task: x"))
    time.sleep(0.05)
    assert list(planner.lines("What ran: nothing")) == ["done Booked"]
