"""Plan with GPT-6 Luna on the user's ChatGPT plan, through one warm Codex app-server that can only write text.

`codex app-server` speaks JSON-RPC over stdio, one JSON object per line. Wingsuit starts it with every tool, MCP server,
hook, skill and code host turned off, and with a model catalogue entry for Luna without Code Mode, whose JavaScript
host would otherwise be its only tool. It opens one thread with no environment to act in, read-only and never
approving anything. Where bubblewrap is installed, the process also runs with the system read-only, only its own Codex
folder writable, and the user's global AGENTS.md hidden. Before the first turn, `codex debug prompt-input` with the same
settings must show the model no tool at all, or Wingsuit does not plan with it.

Every line the model writes is a step, passed on as soon as it is complete. A request from Codex to run, read, approve
or ask anything is refused and stops the turn, and so does any item other than text. A turn that stays silent for
`SILENCE` seconds is interrupted. The ChatGPT sign-in stays Codex's own: Wingsuit never reads it.
"""

import base64
import collections
import datetime
import json
import os
import queue
import re
import shutil
import subprocess
import tempfile
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass

from wingsuit.driver import PlannerMissing

__all__ = [
    "CHATGPT_HOST",
    "EFFORT",
    "MODEL",
    "OFFLINE",
    "Codex",
    "LockBroken",
    "Turn",
    "find_codex",
    "lock_down",
    "sandbox",
    "visible_tools",
]

MODEL = "gpt-6-luna"
EFFORT = "none"
"""The lowest reasoning effort the ChatGPT plan takes for Luna; its catalogue entry lists only low and above."""
SILENCE = 15.0
"""Seconds a turn may pass without new text before it counts as hung and is cut off; retries and notices are no text."""
START_TIMEOUT = 30.0
DISABLED_FEATURES = (
    "shell_tool",
    "unified_exec",
    "apps",
    "plugins",
    "browser_use",
    "browser_use_external",
    "computer_use",
    "in_app_browser",
    "image_generation",
    "view_image",
    "multi_agent",
    "multi_agent_v2",
    "memories",
    "hooks",
    "goals",
    "sleep_tool",
    "tool_suggest",
    "web_search_request",
    "web_search_cached",
    "standalone_web_search",
    "skill_mcp_dependency_install",
    "request_permissions_tool",
    "code_mode_host",
    "workspace_dependencies",
    "shell_snapshot",
    "shell_snapshot_v2",
)
"""Codex features that give the model a tool or run programs, such as the login shell a snapshot sources."""
REQUIRED_FEATURES = ("shell_tool", "unified_exec")
"""Features a Codex must be able to turn off before Wingsuit runs it."""
SETTINGS = (
    'web_search="disabled"',
    "features.code_mode=false",
    "features.code_mode_only=false",
    "features.context_management=false",
    "features.current_time_reminder=false",
    "features.deferred_executor=false",
    "features.enable_fanout=false",
    "features.token_budget=false",
    "cloud.skills.enabled=false",
    "skills.include_instructions=false",
    "tools.experimental_request_user_input.enabled=false",
    "tools.update_plan.enabled=false",
    "include_permissions_instructions=false",
    "include_environment_context=false",
    "include_apps_instructions=false",
    "include_collaboration_mode_instructions=false",
)
"""Codex's own settings for a thread without tools, and no instructions about tools, apps or the machine."""
CATALOGUE_DROPS = (
    "tool_mode",
    "multi_agent_version",
    "apply_patch_tool_type",
    "web_search_tool_type",
    "model_messages",
)
"""Fields of the model's catalogue entry that give it Code Mode, sub-agents, file patches, search or a persona."""
TEXT_ITEMS = ("userMessage", "agentMessage", "reasoning")
"""The only items a turn may hold: the message sent, the model's text and its reasoning."""
APPROVALS = {
    "item/commandExecution/requestApproval": {"decision": "cancel"},
    "item/fileChange/requestApproval": {"decision": "cancel"},
    "execCommandApproval": {"decision": "abort"},
    "applyPatchApproval": {"decision": "abort"},
}
"""Answers that refuse each kind of approval request outright."""
KEPT_ENVIRONMENT = ("HOME", "USER", "LOGNAME", "PATH", "LANG", "TZ", "CODEX_HOME", "SSL_CERT_FILE", "SSL_CERT_DIR")
PROXIES = ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "ALL_PROXY")

NO_CODEX = (
    "Codex, which plans with your ChatGPT plan, is not installed (no `codex` command): install it, "
    "run `codex login` and choose Sign in with ChatGPT"
)
SIGNED_OUT = "Codex is not signed in: run `codex login` and choose Sign in with ChatGPT"
API_KEY = (
    "Codex is signed in with an API key, which is paid per use; Wingsuit plans only on a ChatGPT plan: "
    "run `codex login` and choose Sign in with ChatGPT"
)
LIMIT = "your ChatGPT plan's Codex limit is used up{until}: plan with Claude, or with --fast and CEREBRAS_API_KEY"
HUNG = "Luna did not answer for {seconds:.0f} s, so the turn was cut off: check the network, or try again"
CHATGPT_HOST = "chatgpt.com"
OFFLINE = f"cannot reach {CHATGPT_HOST}, where Luna plans: check the network"
CANNOT_LOCK = "this Codex cannot turn off {what}, so Wingsuit will not plan with it: update Codex"
OFFERS_TOOLS = "this Codex still offers the model tools ({tools}), so Wingsuit will not plan with it: update Codex"
UNCHECKED = "Wingsuit could not see which tools this Codex offers the model ({reason}), so it will not plan with it"
REFUSED = "Luna asked Codex for {what}, which Wingsuit never allows, so the turn was stopped"


class LockBroken(RuntimeError):
    """Codex offered or asked for something beyond writing text; the message names it."""


@dataclass
class Turn:
    """Where one turn's seconds went, counted from sending it to Codex, and the tokens its last request used."""

    request: float = 0.0
    """Until Codex had the message in its request to the model."""
    first_text: float = 0.0
    end: float = 0.0
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0


class Codex:
    """A `Brain` over one warm, locked-down `codex app-server` with one thread that keeps the conversation."""

    def __init__(self, system: str, *, model: str = MODEL, effort: str = EFFORT) -> None:
        """Start Codex for `system` in the background; raise PlannerMissing when Codex is not installed."""
        codex = find_codex()
        if codex is None:
            raise PlannerMissing(NO_CODEX)
        self.model, self.effort = model, effort
        self.turns: list[Turn] = []
        """One per message sent, for the trace."""
        self._turn_times: dict[str, Turn] = {}
        self._starting: dict[int, Turn] = {}
        """Turns by the number of their `turn/start` request, until its reply names the turn."""
        self._codex, self._system = codex, system
        self._process: subprocess.Popen[str] | None = None
        self._failure = ""
        self._ready = threading.Event()
        self._sending = threading.Lock()
        self._next_id = 0
        self._replies: dict[int, queue.Queue[dict]] = {}
        self._events: queue.Queue[dict | None] = queue.Queue()
        self._complaints: collections.deque[str] = collections.deque(maxlen=5)
        self._thread_id = ""
        self._turn_id = ""
        self._limits: dict = {}
        threading.Thread(target=self._start, name="codex-start", daemon=True).start()

    def lines(self, text: str, *jpegs: bytes) -> Iterator[str]:
        """Send one message with its pictures and yield each answer line once it is complete, until the turn ends."""
        self._ready.wait()
        if self._failure:
            raise RuntimeError(self._failure)
        urls = [f"data:image/jpeg;base64,{base64.b64encode(jpeg).decode()}" for jpeg in jpegs]
        pictures = [{"type": "image", "url": url} for url in urls]
        message = [*pictures, {"type": "text", "text": text, "text_elements": []}]
        times, sent = Turn(), time.monotonic()
        self.turns.append(times)
        turn = self._request(
            "turn/start", {"threadId": self._thread_id, "input": message, "effort": self.effort}, turn=times
        )
        self._turn_id = current = turn["turn"]["id"]
        pending, failure, heard = "", "", time.monotonic()
        while True:
            try:
                event = self._events.get(timeout=max(0.0, heard + SILENCE - time.monotonic()))
            except queue.Empty:
                self.interrupt()
                raise RuntimeError(HUNG.format(seconds=SILENCE)) from None
            if event is None:
                raise RuntimeError(f"Codex stopped: {' | '.join(self._complaints) or 'no reason given'}")
            method, params = event.get("method"), event.get("params") or {}
            if "id" in event:
                self.interrupt()
                raise LockBroken(REFUSED.format(what=_name_request(event)))
            if (params.get("turnId") or (params.get("turn") or {}).get("id") or current) != current:
                continue  # the end of an earlier turn that was cut off
            if method == "item/agentMessage/delta":
                heard = time.monotonic()
                times.first_text = times.first_text or heard - sent
                pending += params.get("delta", "")
                while "\n" in pending:
                    line, pending = pending.split("\n", 1)
                    if line.strip():
                        yield line.strip()
            elif method == "item/started" and params["item"]["type"] == "userMessage":
                times.request = time.monotonic() - sent
            elif method == "item/started" and params["item"]["type"] not in TEXT_ITEMS:
                self.interrupt()
                raise LockBroken(REFUSED.format(what=f"a {params['item']['type']} step"))
            elif method == "item/completed" and params["item"]["type"] == "agentMessage" and pending.strip():
                yield pending.strip()
                pending = ""
            elif method == "error" and params.get("willRetry"):
                pending = ""
            elif method == "error":
                failure = self._explain(params.get("error") or {})
            elif method == "turn/completed":
                times.end = time.monotonic() - sent
                self._turn_id = ""
                turn = params["turn"]
                if turn["status"] == "failed":
                    raise RuntimeError(failure or self._explain(turn.get("error") or {}))
                if pending.strip():
                    yield pending.strip()
                return

    def interrupt(self) -> None:
        """Stop the current answer; `lines` then ends when Codex reports the turn over."""
        if self._turn_id:
            self._send({"method": "turn/interrupt", "id": self._take_id(), "params": {
                "threadId": self._thread_id, "turnId": self._turn_id,
            }})

    def close(self) -> None:
        """Stop Codex and its sandbox."""
        self._ready.wait(timeout=START_TIMEOUT)
        if self._process is None:
            return
        try:
            self._process.stdin.close()
        except OSError:
            pass
        self._process.terminate()
        try:
            self._process.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def _start(self) -> None:
        """Lock Codex down, start it in its sandbox, check the sign-in and open the thread; keep any failure to tell."""
        try:
            _check_sign_in(self._codex)
            arguments = lock_down(self._codex, model=self.model)
            checking = threading.Thread(target=self._check_tools, args=(arguments,), daemon=True)
            checking.start()
            self._process = subprocess.Popen(
                [*sandbox(self._codex), *arguments, "app-server"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=_trim_environment(os.environ),
                cwd=tempfile.gettempdir(),
            )
            threading.Thread(target=self._read, name="codex-read", daemon=True).start()
            threading.Thread(target=self._drain, name="codex-complaints", daemon=True).start()
            self._request("initialize", {
                "clientInfo": {"name": "wingsuit", "title": "Wingsuit", "version": "0.1.0"},
                "capabilities": {"experimentalApi": True},
            })
            self._send({"method": "initialized"})
            account = self._request("account/read", {}).get("account")
            if not account:
                raise PlannerMissing(SIGNED_OUT)
            if account.get("type") != "chatgpt":
                raise PlannerMissing(API_KEY)
            self._thread_id = self._request("thread/start", {
                "model": self.model,
                "baseInstructions": self._system,
                "environments": [],
                "sandbox": "read-only",
                "approvalPolicy": "never",
                "ephemeral": True,
                "cwd": "/tmp",
                "serviceName": "wingsuit",
            })["thread"]["id"]
            checking.join()
            if self._failure:
                self._process.terminate()
        except (OSError, RuntimeError, KeyError, ValueError) as error:
            self._failure = str(error)
            if self._process:
                self._process.terminate()
        finally:
            self._ready.set()

    def _check_tools(self, arguments: list[str]) -> None:
        """Fail the start when the model would see any tool with these settings, or when that cannot be told."""
        try:
            tools = visible_tools(self._codex, arguments)
        except (RuntimeError, OSError, ValueError, TypeError, KeyError) as error:
            self._failure = UNCHECKED.format(reason=error)
            return
        if tools:
            self._failure = OFFERS_TOOLS.format(tools=", ".join(tools))

    def _request(self, method: str, params: dict | None, *, turn: Turn | None = None) -> dict:
        """Send a request and return its result, raising RuntimeError with Codex's message on an error.

        `turn`, for `turn/start`, is filed under the turn's id as soon as the reply names it.
        """
        number = self._take_id()
        if turn:
            self._starting[number] = turn
        replies: queue.Queue[dict] = queue.Queue()
        self._replies[number] = replies
        self._send({"method": method, "id": number, "params": params})
        try:
            reply = replies.get(timeout=START_TIMEOUT)
        except queue.Empty:
            raise RuntimeError(f"Codex did not answer {method} in {START_TIMEOUT:.0f} s") from None
        finally:
            self._replies.pop(number, None)
        if "error" in reply:
            raise RuntimeError(f"Codex refused {method}: {reply['error'].get('message', 'no reason given')}")
        return reply.get("result") or {}

    def _take_id(self) -> int:
        with self._sending:
            self._next_id += 1
            return self._next_id

    def _send(self, message: dict) -> None:
        if self._process is None:
            return
        with self._sending:
            try:
                self._process.stdin.write(json.dumps(message) + "\n")
                self._process.stdin.flush()
            except (OSError, ValueError):
                pass

    def _read(self) -> None:
        """Route replies to their requests, refuse every request from Codex at once and queue the rest for `lines`."""
        for raw in self._process.stdout:
            try:
                message = json.loads(raw)
            except ValueError:
                continue
            if "method" not in message:
                times = self._starting.pop(message.get("id"), None)
                if times and "result" in message:
                    self._turn_times[message["result"]["turn"]["id"]] = times
                replies = self._replies.get(message.get("id"))
                if replies:
                    replies.put(message)
                continue
            if "id" in message:
                self._refuse(message)
            if message["method"] == "account/rateLimits/updated":
                self._limits = message["params"].get("rateLimits") or {}
            if message["method"] == "thread/tokenUsage/updated":
                self._count_tokens(message["params"])
            self._events.put(message)
        self._events.put(None)
        for replies in list(self._replies.values()):
            replies.put({"error": {"message": "Codex stopped"}})

    def _count_tokens(self, usage: dict) -> None:
        """Keep the tokens of a turn's last request with that turn; Codex often reports them after the turn ended."""
        times, used = self._turn_times.get(usage.get("turnId", "")), usage["tokenUsage"]["last"]
        if times:
            times.input_tokens, times.cached_tokens = used["inputTokens"], used["cachedInputTokens"]
            times.output_tokens, times.reasoning_tokens = used["outputTokens"], used["reasoningOutputTokens"]

    def _refuse(self, request: dict) -> None:
        answer = APPROVALS.get(request["method"])
        if answer is not None:
            self._send({"id": request["id"], "result": answer})
        else:
            self._send({"id": request["id"], "error": {"code": -32601, "message": "Wingsuit allows no tools"}})

    def _drain(self) -> None:
        for line in self._process.stderr:
            if "ERROR" in line or "error" in line:
                self._complaints.append(re.sub(r"\x1b\[[0-9;]*m", "", line).strip()[-200:])

    def _explain(self, error: dict) -> str:
        """Turn a Codex turn error into one line that says what to do."""
        kind = error.get("codexErrorInfo")
        if kind in ("usageLimitExceeded", "rateLimitExceeded"):
            resets = (self._limits.get("primary") or {}).get("resetsAt")
            until = f" until {datetime.datetime.fromtimestamp(resets):%d %B %H:%M}" if resets else ""
            return LIMIT.format(until=until)
        if kind == "unauthorized":
            return SIGNED_OUT
        if isinstance(kind, dict) and {"httpConnectionFailed", "responseStreamConnectionFailed"} & set(kind):
            return OFFLINE
        return f"Codex: {error.get('message', 'the turn failed')}"[:300]


def find_codex() -> str | None:
    """Return the path of the `codex` program on PATH, or None."""
    return shutil.which("codex")


def lock_down(codex: str, *, model: str) -> list[str]:
    """Return the Codex options that leave the model nothing but text.

    The features this Codex has from DISABLED_FEATURES are turned off, and Codex must know REQUIRED_FEATURES. Every MCP
    server in the user's configuration is turned off by name. The catalogue holds `model` without the fields that
    give it Code Mode, sub-agents, file patches or search, written whole to Wingsuit's cache folder. Raise LockBroken
    when any of this cannot be done.
    """
    features = {line.split()[0] for line in _run([codex, "features", "list"]).splitlines() if line.strip()}
    if missing := [name for name in REQUIRED_FEATURES if name not in features]:
        raise LockBroken(CANNOT_LOCK.format(what=", ".join(missing)))
    arguments = [part for name in DISABLED_FEATURES if name in features for part in ("--disable", name)]
    try:
        servers = [server["name"] for server in json.loads(_run([codex, *arguments, "mcp", "list", "--json"]))]
    except (ValueError, TypeError, KeyError) as error:
        raise LockBroken(CANNOT_LOCK.format(what="its MCP servers (their list did not read)")) from error
    if strange := [name for name in servers if not re.fullmatch(r"[A-Za-z0-9_-]+", name)]:
        raise LockBroken(CANNOT_LOCK.format(what=f"the MCP server {strange[0]!r}"))
    arguments += [part for name in servers for part in ("-c", f"mcp_servers.{name}.enabled=false")]
    entries = [entry for entry in json.loads(_run([codex, "debug", "models"]))["models"] if entry["slug"] == model]
    if not entries:
        raise LockBroken(f"Codex does not offer {model} on this plan")
    entry = {key: value for key, value in entries[0].items() if key not in CATALOGUE_DROPS}
    entry.update(supports_search_tool=False, experimental_supported_tools=[])
    catalogue = _write_whole(json.dumps({"models": [entry]}), name=f"codex-{model}.json")
    arguments += [part for setting in (*SETTINGS, f'model_catalog_json="{catalogue}"', f'model="{model}"')
                  for part in ("-c", setting)]
    return arguments


def visible_tools(codex: str, arguments: list[str]) -> list[str]:
    """Return the names of the tools the model would see with `arguments`, from `codex debug prompt-input`."""
    rendered = json.loads(_run([*sandbox(codex), *arguments, "debug", "prompt-input", "ready"]))
    names = []
    for item in rendered:
        if item.get("type") == "additional_tools" or item.get("tools"):
            names += _tool_names(item.get("tools") or [])
    return names


def sandbox(codex: str) -> list[str]:
    """Return the command that runs `codex` in bubblewrap, with the system read-only and AGENTS.md hidden.

    Only the Codex folder, where the sign-in is kept fresh, stays writable, and /tmp is private. Without bubblewrap,
    Codex runs as it is, locked by its settings alone.
    """
    wrapper = shutil.which("bwrap")
    if wrapper is None:
        return [codex]
    home = os.environ.get("CODEX_HOME") or os.path.expanduser("~/.codex")
    command = [wrapper, "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--tmpfs", "/tmp"]
    command += ["--bind", home, home, "--unshare-pid", "--chdir", "/tmp"]
    for name in ("AGENTS.md", "AGENTS.override.md"):
        if os.path.exists(os.path.join(home, name)):
            command += ["--ro-bind", "/dev/null", os.path.join(home, name)]
    return [*command, codex]


def _check_sign_in(codex: str) -> None:
    """Raise PlannerMissing with what to do when `codex login status` says Codex is signed out or uses an API key."""
    status = subprocess.run(
        [codex, "login", "status"], capture_output=True, text=True, timeout=START_TIMEOUT,
        env=_trim_environment(os.environ), cwd=tempfile.gettempdir(), check=False,
    )
    said = f"{status.stdout}\n{status.stderr}".lower()
    if status.returncode != 0 or "not logged in" in said:
        raise PlannerMissing(SIGNED_OUT)
    if "api key" in said:
        raise PlannerMissing(API_KEY)


def _tool_names(tools: list[dict]) -> list[str]:
    names = []
    for tool in tools:
        names += _tool_names(tool["tools"]) if tool.get("tools") else [str(tool.get("name") or tool.get("type"))]
    return names


def _name_request(request: dict) -> str:
    method = request.get("method", "")
    if "commandExecution" in method or method == "execCommandApproval":
        return "a command"
    if "fileChange" in method or method == "applyPatchApproval":
        return "a file change"
    return f"a tool ({method})"


def _run(command: list[str]) -> str:
    """Run a Codex command that only reads its configuration and return what it printed."""
    try:
        done = subprocess.run(
            command, capture_output=True, text=True, timeout=START_TIMEOUT, env=_trim_environment(os.environ),
            cwd=tempfile.gettempdir(), check=False,
        )
    except subprocess.TimeoutExpired as error:
        raise LockBroken(f"`codex {' '.join(command[1:3])}` did not finish") from error
    if done.returncode != 0:
        raise LockBroken(f"`codex {' '.join(command[1:3])}` failed: {done.stderr.strip()[-200:]}")
    return done.stdout


def _trim_environment(environment: os._Environ[str] | dict[str, str]) -> dict[str, str]:
    """Keep what Codex needs to run and reach the network; leave out API keys and everything else."""
    kept = {name: value for name, value in environment.items() if name in KEPT_ENVIRONMENT or name.startswith("LC_")}
    kept |= {name: value for name, value in environment.items() if name.upper() in PROXIES}
    return kept


def _write_whole(text: str, *, name: str) -> str:
    """Write `text` to `name` in Wingsuit's cache folder by renaming a full copy over it, and return its path."""
    folder = os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "wingsuit")
    os.makedirs(folder, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=folder, suffix=".json")
    with os.fdopen(handle, "w") as file:
        file.write(text)
    path = os.path.join(folder, name)
    os.replace(temporary, path)
    return path
