"""Find a running agentdesk desktop and respect a takeover by its user."""

import json
import os
from pathlib import Path

from wingsuit.wire import WaylandError

__all__ = ["DISPLAY", "find_socket", "has_user_control"]

DISPLAY = "agentdesk"
"""The display name that stands for whatever socket the running agentdesk desktop has."""


def find_socket() -> str:
    """Return the Wayland socket name from agentdesk's state file."""
    try:
        return json.loads((_find_directory() / "state.json").read_text())["socket"]
    except (OSError, ValueError, KeyError) as error:
        raise WaylandError("no agentdesk desktop is running; start it with `agentdesk start`") from error


def has_user_control() -> bool:
    """Say whether the user has taken the desktop over: it runs, but the agent's control file is gone."""
    directory = _find_directory()
    return (directory / "state.json").exists() and not (directory / "agent-control").exists()


def _find_directory() -> Path:
    return Path(os.environ.get("XDG_RUNTIME_DIR", "")) / "agentdesk"
