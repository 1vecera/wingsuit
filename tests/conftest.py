"""Keep every test off the real desktop and off the user's own settings.

Nothing may start the watch of the user's mouse and keyboard, and nothing may read his `~/.config/wingsuit/config.toml`.
"""

import pytest

from wingsuit import hyprland, takeover
from wingsuit.wire import WaylandError


@pytest.fixture(autouse=True)
def no_takeover_watch(monkeypatch) -> None:
    """Make `takeover.start` refuse, as on a desktop that cannot tell, so a test never installs anything in Hyprland."""

    def refuse(*arguments: object, **keywords: object) -> None:
        raise WaylandError("the tests do not watch a desktop")

    monkeypatch.setattr(takeover, "start", refuse)


@pytest.fixture(autouse=True)
def no_focused_monitor(monkeypatch) -> None:
    """Make the focused monitor unknown, as on Sway, so that a test never asks the Hyprland of the desktop it runs on."""
    monkeypatch.setattr(hyprland, "focused_monitor", lambda display=None: None)


@pytest.fixture(autouse=True)
def no_user_settings(monkeypatch, tmp_path_factory) -> None:
    """Point the config home at an empty folder and drop the command variables, so that a user's own choice of Claude
    account or browser profile never reaches a test."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path_factory.mktemp("config")))
    for name in ("WINGSUIT_CLAUDE_COMMAND", "WINGSUIT_BROWSER_COMMAND"):
        monkeypatch.delenv(name, raising=False)
