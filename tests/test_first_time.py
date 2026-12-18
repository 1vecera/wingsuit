"""Whatever a first-time user lacks, wingsuit ends with one plain line that says what to do, never a traceback."""

import io
import json
import socket
import threading
from types import SimpleNamespace

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import InvalidStatus
from websockets.http11 import Response

from wingsuit import cli, driver, speech
from wingsuit.driver import NO_CLAUDE, OFFLINE, Claude, PlannerMissing
from wingsuit.engine import _check_protocols
from wingsuit.hyprland import NOT_HYPRLAND, find_socket_directory
from wingsuit.speech import Microphone, check_scribe
from wingsuit.wire import NO_SESSION, WaylandError, find_display


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    """Give an XDG_RUNTIME_DIR without WAYLAND_DISPLAY or HYPRLAND_INSTANCE_SIGNATURE."""
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    return tmp_path


def make_socket(path) -> socket.socket:
    listening = socket.socket(socket.AF_UNIX)
    listening.bind(str(path))
    return listening


def test_a_terminal_that_lost_wayland_display_finds_the_only_desktop(runtime):
    with make_socket(runtime / "wayland-1"):
        (runtime / "wayland-1.lock").touch()
        assert find_display() == "wayland-1"
        (runtime / "hypr/abc").mkdir(parents=True)
        (runtime / "hypr/abc/hyprland.lock").write_text("3323\nwayland-1\n")
        assert find_socket_directory() == str(runtime / "hypr/abc")


@pytest.mark.parametrize("sockets", [[], ["wayland-1", "wayland-2"]])
def test_no_desktop_or_a_choice_of_two_says_where_to_start_wingsuit(runtime, sockets):
    made = [make_socket(runtime / name) for name in sockets]
    with pytest.raises(WaylandError, match="start wingsuit from a terminal on your desktop"):
        find_display()
    for listening in made:
        listening.close()
    assert "WAYLAND_DISPLAY" in NO_SESSION


def test_live_on_another_desktop_says_it_needs_hyprland_and_what_still_works(runtime, monkeypatch):
    monkeypatch.setenv("WAYLAND_DISPLAY", "wayland-1")
    (runtime / "hypr/abc").mkdir(parents=True)
    (runtime / "hypr/abc/hyprland.lock").write_text("3323\nwayland-2\n")
    with pytest.raises(WaylandError) as raised:
        find_socket_directory()
    assert str(raised.value) == NOT_HYPRLAND and 'wingsuit "task"' in NOT_HYPRLAND


def test_a_desktop_without_wlroots_protocols_is_named_with_what_it_lacks():
    gnome = SimpleNamespace(version=lambda name: 1 if name == "zwp_virtual_keyboard_manager_v1" else 0)
    with pytest.raises(WaylandError) as raised:
        _check_protocols(gnome)
    assert "see the screen, use a virtual pointer" in str(raised.value) and "not on GNOME" in str(raised.value)
    _check_protocols(SimpleNamespace(version=lambda name: 1))


class FakeClaude:
    """A `claude -p` process that answers with `lines` of JSON, or with nothing at all while `silent`."""

    def __init__(self, lines: list[dict], *, silent: bool = False, said: str = "") -> None:
        self.stdin = io.StringIO()
        self._lines, self._silent, self._closed = lines, silent, threading.Event()
        self.stdout = self
        self.stderr = io.StringIO(said)

    def __iter__(self):
        if self._silent:
            self._closed.wait()
        yield from (json.dumps(line) + "\n" for line in self._lines)

    def terminate(self) -> None:
        self._closed.set()

    def wait(self) -> None:
        pass


def start_claude(monkeypatch, process: FakeClaude) -> Claude:
    monkeypatch.setattr(driver.shutil, "which", lambda name: "/usr/bin/claude")
    monkeypatch.setattr(driver.subprocess, "Popen", lambda *arguments, **keywords: process)
    return Claude("plan")


def test_a_missing_claude_is_named_with_what_to_install(monkeypatch):
    monkeypatch.setattr(driver.shutil, "which", lambda name: None)
    with pytest.raises(PlannerMissing, match="install it and sign in"):
        Claude("plan")
    assert "--fast" in NO_CLAUDE


def test_a_signed_out_claude_says_to_sign_in(monkeypatch):
    said = {"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"}
    claude = start_claude(monkeypatch, FakeClaude([said]))
    with pytest.raises(RuntimeError, match="run `claude` once and sign in"):
        list(claude.lines("Task: x"))


def test_a_claude_that_never_answers_ends_the_turn_with_a_line_about_the_network(monkeypatch):
    monkeypatch.setattr(driver, "ANSWER_TIMEOUT", 0.1)
    process = FakeClaude([], silent=True)
    claude = start_claude(monkeypatch, process)
    with pytest.raises(RuntimeError, match="check the network"):
        list(claude.lines("Task: x"))
    process.terminate()


def test_an_offline_task_stops_before_the_planner_with_one_line(monkeypatch, capsys):
    monkeypatch.setattr(cli, "can_reach_claude", lambda: False)
    closed = []
    monkeypatch.setattr(
        cli, "Engine", lambda display, **keywords: SimpleNamespace(close=lambda: closed.append(True), describe_screen=lambda: "DP-1")
    )
    assert cli.main(["book", "a", "table"]) == cli.EXIT_FAILED
    assert capsys.readouterr().err.strip() == f"wingsuit: {OFFLINE}" and closed


def refuse(status: int):
    def connect(*arguments, **keywords):
        raise InvalidStatus(Response(status, "", Headers()))

    return connect


class Session:
    """A Scribe session that opens and says `first`."""

    def __init__(self, first: dict) -> None:
        self._first = first

    def __enter__(self):
        return self

    def __exit__(self, *exception) -> None:
        pass

    def recv(self, timeout: float) -> str:
        return json.dumps(self._first)


@pytest.mark.parametrize(
    ("connect", "said"),
    [
        (refuse(401), "ElevenLabs refused the key (HTTP 401): check ELEVENLABS_API_KEY"),
        (lambda *a, **k: (_ for _ in ()).throw(OSError("no route")), "check the network"),
        (lambda *a, **k: Session({"message_type": "auth_error", "message": "You must be authenticated"}), "refused the key"),
        (lambda *a, **k: Session({"message_type": "session_started"}), ""),
    ],
)
def test_the_scribe_check_turns_each_failure_into_what_to_do(monkeypatch, connect, said):
    monkeypatch.setattr(speech, "connect", connect)
    answer = check_scribe("key")
    assert said in answer if said else answer == ""


def fake_recorder(tmp_path, monkeypatch, script: str) -> None:
    """Put a pw-record that runs `script` first on PATH."""
    recorder = tmp_path / "bin/pw-record"
    recorder.parent.mkdir()
    recorder.write_text(f"#!/bin/sh\n{script}\n")
    recorder.chmod(0o755)
    monkeypatch.setenv("PATH", f"{recorder.parent}:/usr/bin:/bin")


def test_without_pw_record_live_says_what_to_install(monkeypatch):
    monkeypatch.setattr(speech.shutil, "which", lambda name: None)
    with pytest.raises(OSError, match="install them, or use --play"):
        Microphone(lambda chunk, at: None)


def test_a_microphone_that_sends_nothing_names_pipewires_complaint(tmp_path, monkeypatch):
    fake_recorder(tmp_path, monkeypatch, "echo 'error: pw_context_connect() failed: Host is down' >&2; exit 1")
    with pytest.raises(OSError) as raised:
        Microphone(lambda chunk, at: None)
    assert "Host is down" in str(raised.value) and "wpctl status" in str(raised.value)


def test_a_muted_microphone_is_told_once(tmp_path, monkeypatch):
    fake_recorder(tmp_path, monkeypatch, "head -c 320000 /dev/zero")
    muted = threading.Event()
    microphone = Microphone(lambda chunk, at: None, on_muted=muted.set)
    assert muted.wait(2) and microphone.ended.wait(2)


def test_live_without_a_gemini_key_says_where_it_looks_in_one_line(monkeypatch, capsys):
    from wingsuit import decisions, voice

    monkeypatch.setenv("ELEVENLABS_API_KEY", "scribe")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv(decisions.KEY_REFERENCE, raising=False)
    monkeypatch.setattr(voice.shutil, "which", lambda name: f"/usr/bin/{name}" if name == "claude" else None)
    monkeypatch.setattr(voice, "build", lambda **keywords: pytest.fail("nothing starts without the key"))
    assert voice.main(["live"]) == voice.EXIT_FAILED
    error = capsys.readouterr().err.strip()
    assert error.startswith("wingsuit: Gemini Decision 2 decides what you mean") and "\n" not in error


def test_live_that_cannot_reach_the_decision_model_stops_with_one_line_and_no_rules(monkeypatch, capsys):
    from wingsuit import decisions, voice

    monkeypatch.setenv("ELEVENLABS_API_KEY", "scribe")
    monkeypatch.setenv("GEMINI_API_KEY", "gemini")
    monkeypatch.setattr(voice.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(voice, "check_scribe", lambda key, **keywords: "")

    class Offline:
        def request(self, *arguments):
            raise OSError("Network is unreachable")

        def close(self):
            pass

    monkeypatch.setattr(decisions.http.client, "HTTPSConnection", lambda *a, **k: Offline())
    closed = []
    monkeypatch.setattr(
        voice, "build", lambda **keywords: SimpleNamespace(close=lambda: closed.append(True), screen="Screen: DP-1.")
    )
    assert voice.main(["live"]) == voice.EXIT_FAILED
    error = capsys.readouterr().err.strip()
    assert error.startswith("wingsuit: cannot reach generativelanguage.googleapis.com") and closed


ACCOUNT = ("myclaude", "start", "personal")


def test_a_command_whose_program_is_missing_names_the_command_and_where_to_fix_it(monkeypatch):
    monkeypatch.setattr(driver.shutil, "which", lambda name: None)
    with pytest.raises(PlannerMissing) as raised:
        Claude("plan", command=("myclaude", "start", "personal"))
    said = str(raised.value)
    assert "`myclaude start personal`" in said and "no `myclaude` program" in said
    assert "--claude-command" in said and "WINGSUIT_CLAUDE_COMMAND" in said and "config.toml" in said


def test_a_claude_command_that_ends_at_once_says_what_it_wrote(monkeypatch):
    claude = start_claude(monkeypatch, FakeClaude([], said="Error: profile 'persnal' not found\navailable: work, personal"))
    with pytest.raises(RuntimeError, match=r"the Claude process ended: Error: profile 'persnal' not found; available: work, personal"):
        list(claude.lines("Task: x"))


def test_a_signed_out_account_says_to_run_the_command_that_is_used(monkeypatch):
    monkeypatch.setattr(driver.shutil, "which", lambda name: f"/usr/bin/{name}")
    said = {"type": "result", "subtype": "success", "is_error": True, "result": "Not logged in · Please run /login"}
    monkeypatch.setattr(driver.subprocess, "Popen", lambda *arguments, **keywords: FakeClaude([said]))
    claude = Claude("plan", command=ACCOUNT)
    with pytest.raises(RuntimeError, match="run `myclaude start personal` once and sign in"):
        list(claude.lines("Task: x"))
