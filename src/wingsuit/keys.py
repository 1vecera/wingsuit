"""Keep the planner's keys inside the window it works in.

A key combination with Super, or one that cycles through windows such as Alt+Tab, belongs to the compositor, not to the
application under the pointer. It can bring another window or workspace forward, send the window away or close it, and
nothing in the picture says so beforehand. The planner is refused such a combination, and told what to do instead,
unless the task asks for what it does. Switching workspace or window on request is the live conductor's own action.
"""

import re

__all__ = ["asks_to_move", "leaves", "refusal"]

SUPER = frozenset({"super", "meta", "logo", "win", "windows", "mod4", "cmd"})
"""Names of the key that compositors take their shortcuts with."""
CYCLING = frozenset({"tab", "iso_left_tab", "escape"})
"""Keys that, with Alt, step through the windows."""
MOVING = frozenset({"left", "right", "up", "down", "page_up", "page_down", "prior", "next", "home", "end", "tab"})
"""Keys that, with Ctrl and Alt, move between workspaces or screens; a digit does too."""
WORKSPACE_WORDS = re.compile(r"\b(work ?space|desktop|monitor|other screen|next screen)\b", re.IGNORECASE)
FULL_SCREEN_WORDS = re.compile(r"\b(full[ -]?screen)\b", re.IGNORECASE)
WINDOW_WORDS = re.compile(r"\b(switch|go|change|cycle|flip)\b.{0,24}\bwindows?\b|\balt[ -]?tab\b", re.IGNORECASE)


def asks_to_move(task: str) -> bool:
    """Say whether the task itself is to go to another workspace, screen or window."""
    return bool(WORKSPACE_WORDS.search(task) or WINDOW_WORDS.search(task))


def leaves(combination: str, task: str = "") -> str:
    """Return what `combination` would do beyond the window, or '' when it stays in it or the `task` asks for it.

    A combination is words joined with `+`, such as `ctrl+l` or `super+shift+b`.
    """
    parts = [part.lower() for part in combination.split("+") if part]
    if len(parts) < 2:
        return ""
    *modifiers, key = parts
    if SUPER.intersection(modifiers):
        moves = bool(WORKSPACE_WORDS.search(task)) and (key.isdigit() or key in MOVING)
        full = key == "f" and bool(FULL_SCREEN_WORDS.search(task)) and set(modifiers) <= SUPER | {"shift"}
        return "" if moves or full else "a desktop shortcut"
    if "alt" in modifiers and key in CYCLING:
        return "" if WINDOW_WORDS.search(task) else "a shortcut that steps through the windows"
    if "alt" in modifiers and "ctrl" in modifiers and (key.isdigit() or key in MOVING):
        return "" if WORKSPACE_WORDS.search(task) else "a shortcut that moves between workspaces"
    return ""


def refusal(step_text: str, task: str = "") -> str:
    """Return the note for the planner when a key step holds a combination that leaves the window, else ''."""
    for combination in step_text.split():
        if what := leaves(combination, task):
            return (
                f"{combination} is {what}, which can bring another window or workspace forward, so it was not pressed. "
                "Stay in this window: use the mouse and the application's own keys, and say in done what you could not do"
            )
    return ""
