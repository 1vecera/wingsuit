"""Which command starts Claude and which opens a web address: a flag beats the environment beats the file beats the default."""

import io
from types import SimpleNamespace

import pytest
from fakes_live import APPS, make_app, make_window

from wingsuit import cli, driver, values, voice
from wingsuit.catalogue import Apps
from wingsuit.desktop import HyprDesktop
from wingsuit.driver import Claude
from wingsuit.settings import CLAUDE, ConfigError, config_path, resolve
from wingsuit.values import ClaudeWriter

ACCOUNT = ("myclaude", "start", "personal")
PROFILE = "google-chrome-stable --profile-directory=Default"


def write_config(tmp_path, text: str):
    path = tmp_path / "wingsuit" / "config.toml"
    path.parent.mkdir()
    path.write_text(text)
    return path


def test_without_any_setting_claude_starts_plain_and_the_desktop_opens_addresses(tmp_path):
    settings = resolve(environment={}, path=tmp_path / "missing.toml")
    assert (settings.claude.words, settings.claude.source) == (CLAUDE, "default")
    assert (settings.browser.words, settings.browser.source) == ((), "default")
    assert settings.line() == "Claude command: claude (default); browser command: the desktop default (default)"


def test_the_file_sets_both_commands_and_names_itself_as_their_source(tmp_path):
    path = write_config(tmp_path, f'claude_command = "myclaude start personal"\nbrowser_command = "{PROFILE}"\n')
    settings = resolve(environment={}, path=path)
    assert settings.claude.words == ACCOUNT and settings.browser.words == tuple(PROFILE.split())
    assert settings.line() == f"Claude command: myclaude start personal ({path}); browser command: {PROFILE} ({path})"


def test_the_environment_beats_the_file_and_a_flag_beats_both(tmp_path):
    path = write_config(tmp_path, 'claude_command = "from-file"\nbrowser_command = "file-browser"\n')
    environment = {
        "WINGSUIT_CLAUDE_COMMAND": "from-environment --one",
        "WINGSUIT_BROWSER_COMMAND": "environment-browser",
    }
    settings = resolve(environment=environment, path=path)
    assert (
        settings.claude.words == ("from-environment", "--one") and settings.claude.source == "WINGSUIT_CLAUDE_COMMAND"
    )
    assert settings.browser.source == "WINGSUIT_BROWSER_COMMAND"
    settings = resolve(claude="from-flag", browser="flag-browser --x", environment=environment, path=path)
    assert settings.claude.words == ("from-flag",) and settings.claude.source == "--claude-command"
    assert settings.browser.words == ("flag-browser", "--x") and settings.browser.source == "--browser-command"


def test_each_command_picks_its_own_source(tmp_path):
    path = write_config(tmp_path, 'browser_command = "file-browser"\n')
    settings = resolve(claude="from-flag", environment={}, path=path)
    assert (settings.claude.source, settings.browser.source) == ("--claude-command", str(path))


def test_a_variable_that_is_set_but_empty_counts_as_not_set(tmp_path):
    settings = resolve(environment={"WINGSUIT_CLAUDE_COMMAND": ""}, path=tmp_path / "missing.toml")
    assert settings.claude.source == "default"


def test_words_are_split_as_a_shell_does_so_that_a_profile_with_a_space_stays_one_word(tmp_path):
    settings = resolve(browser='chrome "--profile-directory=Profile 1"', environment={}, path=tmp_path / "missing.toml")
    assert settings.browser.words == ("chrome", "--profile-directory=Profile 1")
    assert settings.browser.text == "chrome '--profile-directory=Profile 1'"


def test_the_config_file_is_under_the_config_home_when_one_is_set():
    assert config_path({"XDG_CONFIG_HOME": "/x/cfg"}).as_posix() == "/x/cfg/wingsuit/config.toml"
    assert config_path({}).as_posix().endswith(".config/wingsuit/config.toml")


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ('claude_command = "claude', "is not valid TOML"),
        ("claude_command = 3", "claude_command must be a string"),
        ('claude_cmd = "x"', "has no setting `claude_cmd`"),
        ('claude_command = "  "', "claude_command in"),
        ('browser_command = "chrome \'open"', "No closing quotation"),
    ],
)
def test_a_file_that_cannot_be_used_says_which_entry_and_why(tmp_path, text, said):
    path = write_config(tmp_path, text)
    with pytest.raises(ConfigError, match=said) as raised:
        resolve(environment={}, path=path)
    assert "\n" not in str(raised.value)


@pytest.mark.parametrize("value", ["", "  "])
def test_an_empty_flag_is_refused_rather_than_falling_back_to_the_wrong_account(tmp_path, value):
    with pytest.raises(ConfigError, match="--claude-command is empty"):
        resolve(claude=value, environment={}, path=tmp_path / "missing.toml")


def test_a_file_that_cannot_be_read_is_named(tmp_path):
    with pytest.raises(ConfigError, match="cannot be read"):
        resolve(environment={}, path=tmp_path)


def test_the_task_command_takes_a_claude_command_and_live_takes_that_and_a_browser_command():
    assert (
        cli.parse_arguments(["--claude-command", "myclaude start personal", "task"]).claude_command
        == "myclaude start personal"
    )
    assert cli.parse_arguments(["task"]).claude_command is None
    assert not hasattr(cli.parse_arguments(["task"]), "browser_command")
    arguments = voice.parse_arguments(["live", "--claude-command", "a b", "--browser-command", "c d"])
    assert (arguments.claude_command, arguments.browser_command) == ("a b", "c d")
    assert voice.parse_arguments(["live"]).browser_command is None


class Spy:
    """Stands in for `Claude` and records the command each process was started with."""

    started: list[tuple[str, tuple[str, ...]]]

    def __init__(self, started):
        self.started = started

    def __call__(self, prompt, model="opus", effort="low", *, command=CLAUDE):
        self.started.append((prompt.split()[0], tuple(command)))
        return SimpleNamespace(close=lambda: None, turns=[])


def test_the_planner_the_check_and_the_lister_of_a_task_all_start_under_the_claude_command(monkeypatch, capsys):
    started = []
    monkeypatch.setattr(cli, "Claude", Spy(started))
    monkeypatch.setattr(cli, "can_reach_claude", lambda: True)
    monkeypatch.setattr(
        cli,
        "Engine",
        lambda display, **keywords: SimpleNamespace(size=(100, 100), close=lambda: None, describe_screen=lambda: "DP-1"),
    )
    monkeypatch.setattr(cli, "_catch_ctrl_c", lambda controls: None)
    monkeypatch.setattr(cli, "_work", lambda *arguments, **keywords: (0, "done"))
    task = "pick the cheapest cable"
    code = cli.main(["--claude-command", "myclaude start personal", "--no-window", "--plain", "--no-takeover", task])
    assert code == 0
    assert len(started) == 3, "the planner, the check of the result and the lister of candidates"
    assert {command for _, command in started} == {ACCOUNT}
    first = capsys.readouterr().out.splitlines()[0]
    assert first == "Claude command: myclaude start personal (--claude-command)"


def test_a_task_with_a_bad_config_file_says_so_and_starts_nothing(monkeypatch, capsys, tmp_path):
    write_config(tmp_path, "claude_command = 3")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.setattr(cli, "Engine", lambda *arguments, **keywords: pytest.fail("started the desktop"))
    assert cli.main(["--no-takeover", "task"]) == 1
    assert "claude_command must be a string" in capsys.readouterr().err


def test_the_live_session_starts_every_claude_under_the_command_and_opens_sites_with_the_browser(monkeypatch, capsys):
    built = {}
    monkeypatch.setattr(voice, "read_key", lambda: "key")
    monkeypatch.setattr(voice, "find_key", lambda: ("gemini", ""))
    monkeypatch.setattr(voice, "GeminiDecisions", lambda key: object())
    monkeypatch.setattr(voice, "check_scribe", lambda *arguments, **keywords: "")
    monkeypatch.setattr(voice, "check_decisions", lambda decisions: "")
    monkeypatch.setattr(
        voice, "build", lambda **keywords: built.update(keywords) or (_ for _ in ()).throw(OSError("built"))
    )
    monkeypatch.setattr(voice.shutil, "which", lambda name: f"/usr/bin/{name}")
    code = voice.main(["live", "--claude-command", "myclaude start personal", "--browser-command", PROFILE, "--plain"])
    assert code == 1 and built["claude"] == ACCOUNT and built["browser"] == tuple(PROFILE.split())
    first = capsys.readouterr().out.splitlines()[0]
    assert (
        first
        == f"Claude command: myclaude start personal (--claude-command); browser command: {PROFILE} (--browser-command)"
    )


def test_a_browser_command_whose_program_is_missing_ends_a_live_session_before_it_listens(monkeypatch, capsys):
    monkeypatch.setattr(voice.shutil, "which", lambda name: None if name == "chrome-missing" else f"/usr/bin/{name}")
    monkeypatch.setattr(voice, "read_key", lambda: pytest.fail("went on to listen"))
    assert voice.main(["live", "--browser-command", "chrome-missing --profile-directory=Default"]) == 1
    said = capsys.readouterr().err
    assert "`chrome-missing --profile-directory=Default` cannot start" in said and "no `chrome-missing` program" in said


def test_the_brain_and_the_writer_of_a_live_session_start_under_the_claude_command(monkeypatch):
    started = []
    monkeypatch.setattr(voice, "Claude", Spy(started))
    monkeypatch.setattr(values, "Claude", Spy(started))
    voice._make_brain("claude", size=(10, 10), model="opus", effort="low", claude=ACCOUNT)
    writer = ClaudeWriter(command=ACCOUNT)
    writer.close()
    assert {command for _, command in started} == {ACCOUNT} and len(started) == 2


class Process:
    """What `subprocess.Popen` returns for `Claude`: records the command it was given."""

    stdin, stdout, stderr = io.StringIO(), io.StringIO(), io.StringIO()


def test_the_claude_command_comes_first_and_wingsuits_own_options_follow(monkeypatch):
    commands = []
    monkeypatch.setattr(driver.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(driver.subprocess, "Popen", lambda command, **keywords: commands.append(command) or Process())
    Claude("plan", model="opus", effort="low", command=ACCOUNT)
    Claude("plan")
    account, plain = commands
    assert account[:4] == ["myclaude", "start", "personal", "-p"] and plain[:2] == ["claude", "-p"]
    assert account[3:] == plain[1:], "the same options reach claude, whatever starts it"
    assert ["--input-format", "stream-json", "--output-format", "stream-json"] == [
        account[i]
        for i in (
            account.index("--input-format"),
            account.index("--input-format") + 1,
            account.index("--output-format"),
            account.index("--output-format") + 1,
        )
    ]


class Hypr:
    """Records what the desktop asks Hyprland to run and to focus."""

    def __init__(self, windows=()):
        self.ran, self.focused, self.shown = [], [], list(windows)

    def run(self, command):
        self.ran.append(command)

    def windows(self):
        return self.shown

    def focus(self, address):
        self.focused.append(address)


def open_with(browser, target, *, windows=(), apps=APPS):
    hypr = Hypr(windows)
    HyprDesktop(hypr, apps=apps, hands=None, browser=browser).open(target)
    return hypr


def test_a_web_address_follows_the_browser_command_and_is_quoted_for_the_shell():
    hypr = open_with(tuple(PROFILE.split()), "https://example.com/a?b=1&c=2")
    assert hypr.ran == [f"{PROFILE} 'https://example.com/a?b=1&c=2'"]


def test_a_browser_profile_with_a_space_stays_one_word_in_the_command():
    hypr = open_with(("chrome", "--profile-directory=Profile 1"), "http://example.com")
    assert hypr.ran == ["chrome '--profile-directory=Profile 1' http://example.com"]


def test_without_a_browser_command_an_address_opens_in_the_default_program_as_before():
    hypr = open_with((), "https://example.com")
    assert hypr.ran == ["chromium https://example.com"]


def test_files_and_other_schemes_still_open_in_the_program_for_their_kind(tmp_path):
    folder = tmp_path / "docs"
    folder.mkdir()
    for target in (str(folder), "mailto:jana@example.com", "ftp://example.com/a"):
        hypr = open_with(tuple(PROFILE.split()), target)
        assert PROFILE not in hypr.ran[0] and "xdg-open" in hypr.ran[0]


def test_the_window_of_the_browser_command_gets_the_focus_when_it_shows_the_new_tab():
    other = Apps(
        [make_app("firefox", "Firefox"), make_app("google-chrome-stable", "Chrome")],
        {"x-scheme-handler/https": "firefox"},
    )
    windows = [make_window("0xb", "foot", "~", 0), make_window("0xc", "google-chrome-stable", "Wikipedia", 1)]
    hypr = open_with(
        ("google-chrome-stable", "--profile-directory=Default"), "https://example.com", windows=windows, apps=other
    )
    assert hypr.focused == ["0xc"]
    assert (
        HyprDesktop(hypr, apps=other, hands=None, browser=("/usr/bin/google-chrome-stable",)).web_app().id
        == "google-chrome-stable"
    )
    assert HyprDesktop(hypr, apps=other, hands=None).web_app().id == "firefox"
