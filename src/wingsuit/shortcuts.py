"""Know the keyboard shortcuts of the major programs, so that "new slide" presses keys instead of starting the planner.

The table is data, `shortcuts.toml`: for each program the window classes it is found by and its shortcuts, each with
the short name a person says, the keys in the step language and, for a program with a command line that does the same
more reliably, that command. Shortcuts that work in most programs come last and give way to a program's own of the
same name. A terminal takes none of them, because ctrl+c there interrupts what runs. What the table could not check
against a program's documentation stays in it, marked `checked = false`, and is never offered or pressed.
"""

import shlex
import shutil
import tomllib
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

__all__ = ["Menu", "Shortcut", "Shortcuts", "load_shortcuts", "show_keys"]

TABLE = Path(__file__).with_name("shortcuts.toml")
MODIFIERS = ("ctrl", "shift", "alt", "super")
SHOWN = {
    "plus": "Plus", "minus": "Minus", "comma": ",", "equal": "=", "space": "Space", "Return": "Enter", "Escape": "Esc",
    "Page_Up": "Page Up", "Page_Down": "Page Down", "Left": "←", "Right": "→", "Up": "↑", "Down": "↓",
}
"""How a key is written for a person: the name the step language and the keyboard layout use, as printed on a key."""


@dataclass(frozen=True, kw_only=True)
class Shortcut:
    """One thing a program does from the keyboard, by its spoken name."""

    say: str
    """What a person says, in a few words: "new slide"."""
    keys: str = ""
    """The key combinations in the step language, such as `ctrl+m`; '' when only a command does it."""
    command: tuple[str, ...] = ()
    """A program and its arguments that do the same more reliably than the keys, or ()."""
    note: str = ""
    """What it does, when the spoken name alone leaves doubt."""
    checked: bool = True
    """It was checked against the program's own documentation or code."""

    @property
    def option(self) -> str:
        """Return what a model reads beside the name: the note, then the keys."""
        keys = f"{show_keys(self.keys)}" if self.keys else "by command"
        return f"{self.note} ({keys})" if self.note else keys

    @property
    def label(self) -> str:
        """Return the shortcut as the panel shows it: its name and its keys."""
        name = self.say[:1].upper() + self.say[1:]
        return f"{name} ({show_keys(self.keys)})" if self.keys else name


@dataclass(frozen=True, kw_only=True)
class Menu:
    """The shortcuts of the program in focus that may be pressed, by spoken name."""

    program: str
    """The program's name, or '' for a program the table does not know."""
    shortcuts: tuple[Shortcut, ...]

    def find(self, say: str) -> Shortcut | None:
        """Return the shortcut called `say`, or None."""
        return next((shortcut for shortcut in self.shortcuts if shortcut.say == say), None)

    def hint(self, name: str = "") -> str:
        """Write the line that tells the planner the keys of this program, which it should press instead of clicking."""
        keyed = [f"{shortcut.say} = {shortcut.keys}" for shortcut in self.shortcuts if shortcut.keys]
        if not keyed:
            return ""
        program = self.program or name or "the window in focus"
        return f"Keys of {program}; press them with key COMBO in place of clicking: " + "; ".join(keyed) + "."


@dataclass(frozen=True, kw_only=True)
class Program:
    """One program of the table: the window classes that are it, and its own shortcuts."""

    id: str
    name: str
    classes: frozenset[str]
    shortcuts: tuple[Shortcut, ...]
    common: bool = True
    """It takes the shortcuts that work in most programs, except those of `without`."""
    without: frozenset[str] = frozenset()
    prefixes: tuple[str, ...] = ()
    """Window classes that begin with one of these are the program too."""


class Shortcuts:
    """The table, found by the class of a window."""

    def __init__(self, programs: list[Program], common: tuple[Shortcut, ...]) -> None:
        """Keep `programs` and the `common` shortcuts, and refuse a table that names a class twice."""
        self._by_class: dict[str, Program] = {}
        for program in programs:
            for window_class in program.classes:
                if window_class in self._by_class:
                    raise ValueError(f"the window class {window_class} belongs to {self._by_class[window_class].id} and {program.id}")
                self._by_class[window_class] = program
        self._common = common

    def menu(self, window_class: str, *, name: str = "") -> Menu | None:
        """Return what may be pressed in a window of `window_class`, or None when nothing may be.

        A program the table does not know gets the common shortcuts under `name`, its name for itself, and a
        terminal gets only its own.
        """
        folded = window_class.strip().lower()
        program = self._by_class.get(folded) or next((p for p in self.programs() if folded.startswith(p.prefixes)), None)
        if program is None:
            program = Program(id="", name=name, classes=frozenset(), shortcuts=())
        own = {shortcut.say for shortcut in program.shortcuts}
        common = (
            [s for s in self._common if s.say not in own and s.say not in program.without] if program.common else []
        )
        usable = tuple(shortcut for shortcut in (*program.shortcuts, *common) if shortcut.checked)
        return Menu(program=program.name or name, shortcuts=usable) if usable else None

    def programs(self) -> list[Program]:
        """Return the programs, once each."""
        return list(dict.fromkeys(self._by_class.values()))

    @property
    def common(self) -> tuple[Shortcut, ...]:
        """The shortcuts that work in most programs."""
        return self._common


def load_shortcuts(path: Path = TABLE, *, which: Callable[[str], str | None] = shutil.which) -> Shortcuts:
    """Read the table at `path`; a command whose program `which` does not find is dropped, and its keys stay.

    A shortcut left with neither keys nor command is dropped. Raise ValueError for a table that contradicts itself:
    a name twice in one program, a `without` that names no common shortcut, a shortcut that does nothing.
    """
    table = tomllib.loads(path.read_text(encoding="utf-8"))
    common = _read(table["common"]["shortcuts"], "common", which)
    names = {shortcut.say for shortcut in common}
    programs = []
    for entry in table["program"]:
        shortcuts = _read(entry["shortcuts"], entry["id"], which)
        without = frozenset(entry.get("without", ()))
        if missing := without - names:
            raise ValueError(f"{entry['id']} leaves out {sorted(missing)}, which are no common shortcuts")
        programs.append(
            Program(
                id=entry["id"], name=entry["name"], classes=frozenset(c.lower() for c in entry["classes"]),
                shortcuts=shortcuts, common=entry.get("common", True), without=without,
                prefixes=tuple(p.lower() for p in entry.get("prefixes", ())),
            )
        )
    return Shortcuts(programs, common)


def show_keys(keys: str) -> str:
    """Write key combinations as a person reads them: `ctrl+shift+Page_Down` as `Ctrl+Shift+Page Down`."""
    return " then ".join("+".join(_show_part(part) for part in combination.split("+")) for combination in keys.split())


def command_line(shortcut: Shortcut) -> str:
    """Return the shortcut's command as one shell-quoted line."""
    return shlex.join(shortcut.command)


def _show_part(part: str) -> str:
    if part in SHOWN:
        return SHOWN[part]
    return part.capitalize() if part in MODIFIERS else part.upper() if len(part) == 1 else part


def _read(entries: list[dict], owner: str, which: Callable[[str], str | None]) -> tuple[Shortcut, ...]:
    """Read the shortcuts of one list, and refuse one that does nothing or is named twice."""
    shortcuts, seen = [], set()
    for entry in entries:
        shortcut = Shortcut(
            say=entry["say"], keys=entry.get("keys", ""), command=tuple(entry.get("command", ())),
            note=entry.get("note", ""), checked=entry.get("checked", True),
        )
        if shortcut.say in seen:
            raise ValueError(f"{owner} has {shortcut.say!r} twice")
        seen.add(shortcut.say)
        if not shortcut.keys and not shortcut.command:
            raise ValueError(f"{owner}: {shortcut.say!r} has neither keys nor a command")
        if shortcut.command and which(shortcut.command[0]) is None:
            shortcut = replace(shortcut, command=())
        if shortcut.keys or shortcut.command:
            shortcuts.append(shortcut)
    return tuple(shortcuts)
