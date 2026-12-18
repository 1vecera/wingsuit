"""Know what can be opened: the installed programs, well-known sites and the user's files.

A decision model chooses among the programs and sites by what they are called and what they are. A file is found by
the words of its name: lower case, no diacritics and a light Czech and English stem, so that "faktury" finds
"Faktura.pdf".
"""

import os
import re
import shlex
import threading
import unicodedata
import urllib.parse
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from wingsuit.hyprland import AppWindow

__all__ = ["App", "Apps", "FileIndex", "Site", "fold", "load_apps", "search_address", "stem_words"]

ENDINGS = ("ech", "ich", "ami", "emi", "ovi", "ove", "em", "om", "ou", "ho", "mu", "a", "e", "i", "o", "u", "y", "s")
"""Word endings dropped before comparing, longest first; only from words that keep three letters."""
FILLER = {
    "the", "a", "an", "my", "app", "application", "program", "window", "please", "some", "new",
    "aplikace", "aplikaci", "programu", "okno", "okna", "prosim", "ten", "ta", "to", "nejaky", "novy", "nove",
}
"""Words that never name a target, compared after folding."""
SKIPPED_DIRECTORIES = {"node_modules", "__pycache__", "site-packages", "dist-packages", "target", "build", "venv"}
FILE_LIMIT, FILE_DEPTH = 60_000, 5
FIELD_CODES = re.compile(r"%[fFuUdDnNickvm]")


@dataclass(frozen=True, kw_only=True)
class App:
    """One program from its desktop entry, with the folded words it can be called by."""

    id: str
    """The desktop entry's id, such as `org.gnome.Papers`."""
    name: str
    command: str
    """The command line without field codes, through a terminal for terminal programs."""
    categories: frozenset[str]
    window_class: str = ""
    generic: str = ""
    """The entry's generic name as written, such as "Web Browser", which tells a model what the program is."""
    opens: bool = False
    """The command takes a file or URL, through a %u, %U, %f or %F field code."""

    def command_for(self, target: str) -> str:
        """Return the command that opens `target`, a file path or URL, in this program."""
        return f"{self.command} {shlex.quote(target)}"


@dataclass(frozen=True, kw_only=True)
class Site:
    """A web site that can be called by name, with its search page when it has one."""

    name: str
    url: str
    search: str = ""
    """The search address with `{query}` in it."""


SITES = {
    "youtube": Site(name="YouTube", url="https://www.youtube.com", search="https://www.youtube.com/results?search_query={query}"),
    "google": Site(name="Google", url="https://www.google.com", search="https://www.google.com/search?q={query}"),
    "wikipedia": Site(name="Wikipedia", url="https://en.wikipedia.org", search="https://en.wikipedia.org/w/index.php?search={query}"),
    "wikipedie": Site(name="Wikipedie", url="https://cs.wikipedia.org", search="https://cs.wikipedia.org/w/index.php?search={query}"),
    "github": Site(name="GitHub", url="https://github.com", search="https://github.com/search?q={query}"),
    "gmail": Site(name="Gmail", url="https://mail.google.com"),
    "maps": Site(name="Google Maps", url="https://www.google.com/maps", search="https://www.google.com/maps/search/{query}"),
    "mapy": Site(name="Mapy.cz", url="https://mapy.cz", search="https://mapy.cz/?q={query}"),
    "seznam": Site(name="Seznam", url="https://www.seznam.cz", search="https://search.seznam.cz/?q={query}"),
    "linear": Site(name="Linear", url="https://linear.app"),
    "notion": Site(name="Notion", url="https://www.notion.so"),
    "chatgpt": Site(name="ChatGPT", url="https://chatgpt.com"),
    "claude": Site(name="Claude", url="https://claude.ai"),
    "netflix": Site(name="Netflix", url="https://www.netflix.com"),
}
"""Sites by their folded spoken name; Wikipedia in Czech is `wikipedie`."""
SEARCH = SITES["google"]


class Apps:
    """The installed programs, and which of them the user chose as default for links, folders and text."""

    def __init__(self, apps: Iterable[App], defaults: dict[str, str]) -> None:
        """Keep `apps`; `defaults` maps a MIME type such as `x-scheme-handler/https` to a desktop entry id."""
        self.all = {app.id: app for app in apps}
        self.defaults = defaults

    def default(self, mime_type: str) -> App | None:
        """Return the default program for `mime_type`, or None."""
        return self.all.get(self.defaults.get(mime_type, ""))

    def of_command(self, words: Sequence[str]) -> App | None:
        """Return the program that the command line `words` starts, or None.

        That is the entry whose command is the same words, else the entry that runs only the program, such as the
        browser itself; never a web app or a profile that merely runs the same program with other options.
        """
        wanted = _program_words(words)
        plain = None
        for app in self.all.values():
            try:
                have = _program_words(shlex.split(app.command))
            except ValueError:
                continue
            if have == wanted:
                return app
            if len(have) == 1 and have[0] == wanted[0] and plain is None:
                plain = app
        return plain

    def of_window(self, window: AppWindow) -> App | None:
        """Return the program a window belongs to, by its class."""
        folded = window.app.lower()
        for app in self.all.values():
            if folded and folded in (app.window_class.lower(), app.id.lower(), app.id.lower().rsplit(".", 1)[-1]):
                return app
        command = {app.command.split()[0].rsplit("/", 1)[-1].lower(): app for app in self.all.values() if app.command}
        return command.get(folded)


def load_apps(*, data_dirs: list[str], config_dirs: list[str], terminal: str) -> Apps:
    """Read the desktop entries under each of `data_dirs` and the default programs from the mimeapps lists.

    `data_dirs` and `config_dirs` go from the user's own to the system's; an entry in an earlier directory hides one
    of the same id in a later one. `terminal` is the command that runs a terminal program, such as `foot -e`.
    """
    entries: dict[str, App] = {}
    for directory in reversed(data_dirs):
        root = Path(directory) / "applications"
        for path in sorted(root.rglob("*.desktop")) if root.is_dir() else ():
            app_id = str(path.relative_to(root)).replace("/", "-").removesuffix(".desktop")
            app = _read_entry(path, app_id=app_id, terminal=terminal)
            if app is None:
                entries.pop(app_id, None)
            else:
                entries[app_id] = app
    defaults: dict[str, str] = {}
    lists = [Path(directory) / "mimeapps.list" for directory in config_dirs]
    lists += [Path(directory) / "applications" / "mimeapps.list" for directory in data_dirs]
    for path in reversed(lists):
        for mime_type, app_id in _read_defaults(path).items():
            if app_id in entries:
                defaults[mime_type] = app_id
    for path in reversed([Path(directory) / "xdg-terminals.list" for directory in config_dirs]):
        chosen = _read_terminals(path)
        if chosen in entries:
            defaults["x-terminal"] = chosen
    return Apps(entries.values(), defaults)


@dataclass
class FileIndex:
    """Files and folders under some roots, read in the background, found by the folded words of their names.

    It stays on each root's own file system, so a network drive mounted in the home folder is named but not walked.

    Each folded word points at the entries whose names hold it, so a lookup costs a few set operations however many
    files there are.
    """

    roots: list[Path]
    entries: list[tuple[tuple[str, ...], Path]] = field(default_factory=list)
    ready: threading.Event = field(default_factory=threading.Event)
    _by_word: dict[str, set[int]] = field(default_factory=dict)
    _by_name: dict[str, set[int]] = field(default_factory=dict)

    def start(self) -> None:
        """Read the roots on a background thread."""
        threading.Thread(target=self._read, name="file-index", daemon=True).start()

    def find(self, words: str) -> list[Path]:
        """Return the files and folders whose names hold every folded word of `words`, shortest path first."""
        stems = stem_words(words)
        if not stems:
            return []
        found = set.intersection(*(self._by_word.get(stem, set()) for stem in stems))
        found |= self._by_name.get("".join(stems), set())
        paths = [self.entries[index][1] for index in found]
        return sorted(paths, key=lambda path: (len(path.parts), len(str(path))))

    def _read(self) -> None:
        entries: list[tuple[tuple[str, ...], Path]] = []
        pending = [(Path(root), 0, _device(Path(root))) for root in self.roots]
        while pending and len(entries) < FILE_LIMIT:
            directory, depth, device = pending.pop()
            try:
                children = list(os.scandir(directory))
            except OSError:
                continue
            for child in children:
                if child.name.startswith(".") or child.name in SKIPPED_DIRECTORIES:
                    continue
                path = Path(child.path)
                entries.append((stem_words(path.stem if child.is_file() else path.name), path))
                if depth < FILE_DEPTH and child.is_dir(follow_symlinks=False) and _device(path) == device:
                    pending.append((path, depth + 1, device))
        by_word: dict[str, set[int]] = {}
        by_name: dict[str, set[int]] = {}
        for index, (names, _) in enumerate(entries):
            for name in names:
                by_word.setdefault(name, set()).add(index)
            by_name.setdefault("".join(names), set()).add(index)
        self.entries, self._by_word, self._by_name = entries, by_word, by_name
        self.ready.set()


def fold(text: str) -> str:
    """Return `text` in lower case without diacritics, with punctuation as spaces, for comparing file names."""
    plain = unicodedata.normalize("NFKD", text.lower())
    plain = "".join(character for character in plain if not unicodedata.combining(character))
    plain = "".join(character if character.isalnum() else " " for character in plain)
    return " ".join(plain.split())


def stem_words(text: str) -> tuple[str, ...]:
    """Return the stems of the words of `text` that can name something, leaving out filler such as "the"."""
    return tuple(_stem(word) for word in fold(text).split() if word not in FILLER)


def search_address(site: Site, query: str) -> str:
    """Return the address of `site`'s search for `query`."""
    return site.search.format(query=urllib.parse.quote_plus(query))


def _program_words(words: Sequence[str]) -> tuple[str, ...]:
    """Return `words` with the program named without its folder, to compare command lines."""
    return (words[0].rsplit("/", 1)[-1].lower(), *words[1:]) if words else ()


def _device(path: Path) -> int:
    """Return the file system a folder is on, so that the index never walks into a mount such as a network drive."""
    try:
        return path.stat(follow_symlinks=False).st_dev
    except OSError:
        return -1


def _stem(word: str) -> str:
    for ending in ENDINGS:
        if word.endswith(ending) and len(word) - len(ending) >= 3 and not word[-len(ending) - 1].isdigit():
            return word[: -len(ending)]
    return word


def _read_entry(path: Path, *, app_id: str, terminal: str) -> App | None:
    """Read the main section of one desktop entry, or return None for one that hides itself or is no program."""
    values: dict[str, str] = {}
    section = ""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return None
    for line in lines:
        if line.startswith("["):
            section = line.strip()
        elif section == "[Desktop Entry]" and "=" in line:
            key, _, value = line.partition("=")
            values.setdefault(key.strip(), value.strip())
    hidden = values.get("NoDisplay") == "true" or values.get("Hidden") == "true"
    if values.get("Type") != "Application" or hidden or not values.get("Exec"):
        return None
    exec_line = values["Exec"]
    opens = bool(re.search(r"%[fFuU]", exec_line))
    command = " ".join(FIELD_CODES.sub("", exec_line).replace("%%", "%").split())
    if values.get("Terminal") == "true":
        command = f"{terminal} {command}"
    return App(
        id=app_id,
        name=values.get("Name", app_id),
        command=command,
        categories=frozenset(filter(None, values.get("Categories", "").split(";"))),
        window_class=values.get("StartupWMClass", ""),
        generic=values.get("GenericName", ""),
        opens=opens,
    )


def _read_terminals(path: Path) -> str:
    """Return the first terminal of an xdg-terminal-exec preference list, or an empty string."""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    chosen = [line.strip().split(":")[0].removesuffix(".desktop") for line in lines if line.strip()[:1] not in ("", "#")]
    return chosen[0] if chosen else ""


def _read_defaults(path: Path) -> dict[str, str]:
    """Return the first default program of each MIME type in one mimeapps list."""
    defaults: dict[str, str] = {}
    section = ""
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return defaults
    for line in lines:
        if line.startswith("["):
            section = line.strip()
        elif section == "[Default Applications]" and "=" in line:
            mime_type, _, ids = line.partition("=")
            first = ids.split(";")[0].strip().removesuffix(".desktop")
            if first:
                defaults[mime_type.strip()] = first
    return defaults
