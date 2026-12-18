"""Choose how Wingsuit starts Claude and how it opens a site: two command prefixes, from a flag, the environment or a file.

`claude_command` starts every Claude process, the planner, the check of the result and the writer of values, such as
`myclaude start personal` for the second of two Claude accounts. `browser_command` opens every web address, such as
`google-chrome-stable --profile-directory=Default` for one profile of a browser; the address follows it. A flag beats
the environment, which beats `~/.config/wingsuit/config.toml`, which beats the default: plain `claude`, and the
desktop's default program for an address.
"""

import argparse
import os
import shlex
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

__all__ = [
    "CLAUDE",
    "ConfigError",
    "Setting",
    "Settings",
    "add_browser_argument",
    "add_claude_argument",
    "config_path",
    "resolve",
]

CLAUDE = ("claude",)
"""What starts Claude when nothing says otherwise."""
CLAUDE_VARIABLE, BROWSER_VARIABLE = "WINGSUIT_CLAUDE_COMMAND", "WINGSUIT_BROWSER_COMMAND"
KEYS = ("claude_command", "browser_command")


class ConfigError(ValueError):
    """A setting cannot be used; the message names where it was set and what is wrong, in one line."""


@dataclass(frozen=True)
class Setting:
    """One command prefix, split into words as a shell would, and where it came from."""

    words: tuple[str, ...]
    source: str
    """`--claude-command`, `WINGSUIT_CLAUDE_COMMAND`, the config file's path, or `default`."""

    @property
    def text(self) -> str:
        """The command as one line, which a shell reads back as the same words."""
        return shlex.join(self.words)


@dataclass(frozen=True)
class Settings:
    """What starts Claude, and what opens a web address; no browser words means the desktop's default program."""

    claude: Setting
    browser: Setting

    def line(self, *, browser: bool = True) -> str:
        """Return the first line Wingsuit prints, naming each command in use and where it came from.

        A run that never opens an address, `wingsuit "task"`, names only the Claude command.
        """
        said = f"Claude command: {self.claude.text} ({self.claude.source})"
        if not browser:
            return said
        return f"{said}; browser command: {self.browser.text or 'the desktop default'} ({self.browser.source})"


def add_claude_argument(parser: argparse.ArgumentParser) -> None:
    """Add `--claude-command` to `parser`; its value stays None when the flag is absent."""
    parser.add_argument(
        "--claude-command",
        metavar="COMMAND",
        help="what starts Claude, such as `myclaude start personal`; Wingsuit adds its own options after it "
        f"(default: ${CLAUDE_VARIABLE}, then claude_command in {_shown(config_path())}, then claude)",
    )


def add_browser_argument(parser: argparse.ArgumentParser) -> None:
    """Add `--browser-command` to `parser`; its value stays None when the flag is absent."""
    parser.add_argument(
        "--browser-command",
        metavar="COMMAND",
        help="what opens a web address, such as `google-chrome-stable --profile-directory=Default`; the address "
        f"follows it (default: ${BROWSER_VARIABLE}, then browser_command in {_shown(config_path())}, then the "
        "desktop's default program for the address)",
    )


def config_path(environment: Mapping[str, str] | None = None) -> Path:
    """Return the path of the config file: `~/.config/wingsuit/config.toml`, or under XDG_CONFIG_HOME."""
    environment = os.environ if environment is None else environment
    return Path(environment.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "wingsuit" / "config.toml"


def resolve(
    *,
    claude: str | None = None,
    browser: str | None = None,
    environment: Mapping[str, str] | None = None,
    path: Path | None = None,
) -> Settings:
    """Return the settings from the flags `claude` and `browser`, else the environment, else the config file.

    ConfigError says what is wrong when a flag or an entry is empty or cannot be split into words, when the file
    cannot be read as TOML, or when it holds an entry that is not a string or that nothing reads. A variable that is
    set but empty counts as not set.
    """
    environment = os.environ if environment is None else environment
    path = config_path(environment) if path is None else path
    sources = _Sources(environment, _read(path), path)
    return Settings(
        claude=sources.pick(claude, "--claude-command", CLAUDE_VARIABLE, "claude_command", default=CLAUDE),
        browser=sources.pick(browser, "--browser-command", BROWSER_VARIABLE, "browser_command", default=()),
    )


class _Sources:
    """The places a command can come from after the flag: the environment and the config file."""

    def __init__(self, environment: Mapping[str, str], table: dict[str, object], path: Path) -> None:
        self._environment, self._table, self._path = environment, table, path

    def pick(self, flag: str | None, flag_name: str, variable: str, key: str, *, default: tuple[str, ...]) -> Setting:
        """Take the command from `flag`, else `variable`, else the file's `key`, else `default`."""
        if flag is not None:
            return Setting(_split(flag, flag_name), flag_name)
        if self._environment.get(variable):
            return Setting(_split(self._environment[variable], variable), variable)
        if key in self._table:
            where = _shown(self._path)
            if not isinstance(self._table[key], str):
                raise ConfigError(f'{where}: {key} must be a string, as in {key} = "..."')
            return Setting(_split(self._table[key], f"{key} in {where}"), where)
        return Setting(default, "default")


def _split(text: str, where: str) -> tuple[str, ...]:
    """Return the words of `text` as a shell reads them; ConfigError names `where` when it has none or is cut off."""
    try:
        words = tuple(shlex.split(text))
    except ValueError as error:
        raise ConfigError(f"{where}: {error} in `{text}`") from None
    if not words:
        raise ConfigError(f"{where} is empty: give a command, or leave it out")
    return words


def _read(path: Path) -> dict[str, object]:
    """Return the config file's entries, none when the file does not exist."""
    try:
        text = path.read_text()
    except FileNotFoundError:
        return {}
    except OSError as error:
        raise ConfigError(f"{_shown(path)} cannot be read: {error.strerror or error}") from None
    try:
        table = tomllib.loads(text)
    except tomllib.TOMLDecodeError as error:
        raise ConfigError(f"{_shown(path)} is not valid TOML: {error}") from None
    unknown = sorted(set(table) - set(KEYS))
    if unknown:
        raise ConfigError(f"{_shown(path)} has no setting `{unknown[0]}`; the settings are {', '.join(KEYS)}")
    return table


def _shown(path: Path) -> str:
    """Return `path` with the home folder written as `~`."""
    try:
        return f"~/{path.relative_to(Path.home())}"
    except ValueError:
        return str(path)
