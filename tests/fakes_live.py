"""A fake desktop, planner, panel and clock for the live conductor, and a world of a few programs and windows."""

from wingsuit.catalogue import App, Apps
from wingsuit.hyprland import AppWindow
from wingsuit.intent import World


def make_app(app_id: str, name: str, *, categories: tuple[str, ...] = (), generic: str = "") -> App:
    return App(id=app_id, name=name, command=app_id, categories=frozenset(categories), generic=generic, opens=True)


APPS = Apps(
    [
        make_app("chromium", "Chromium", categories=("WebBrowser",), generic="Web Browser"),
        make_app("foot", "Foot", categories=("TerminalEmulator",), generic="Terminal"),
        make_app("omacalc", "Calculator", categories=("Calculator",)),
        make_app("org.gnome.Papers", "Document Viewer", categories=("Viewer",)),
    ],
    {"x-scheme-handler/https": "chromium", "x-terminal": "foot"},
)


def make_window(address: str, app: str, title: str, order: int) -> AppWindow:
    return AppWindow(address=address, app=app, title=title, pid=1, workspace=1, focus_order=order, at=(0, 0), size=(800, 600))


class FakeDesktop:
    """Records every call; a launch opens a window of the program and focuses it, as Hyprland would."""

    def __init__(self, windows: list[AppWindow]) -> None:
        self.shown, self.calls, self.space = list(windows), [], 1
        self._next = 0x100

    def windows(self) -> list[AppWindow]:
        return sorted(self.shown, key=lambda window: window.focus_order)

    def workspace(self) -> int:
        return self.space

    def launch(self, app_id: str) -> None:
        self.calls.append(("launch", app_id))
        self._next += 1
        self._refocus(make_window(hex(self._next), app_id, app_id, 0))

    def open(self, target: str) -> None:
        self.calls.append(("open", target))

    def web_app(self) -> App | None:
        return APPS.default("x-scheme-handler/https")

    def focus(self, address: str) -> None:
        self.calls.append(("focus", address))
        window = next(w for w in self.shown if w.address == address)
        self.shown.remove(window)
        self._refocus(window)

    def close(self, address: str) -> None:
        self.calls.append(("close", address))
        self.shown = [w for w in self.shown if w.address != address]

    def show_workspace(self, number: int) -> None:
        self.calls.append(("workspace", number))
        self.space = number

    def scroll(self, direction: str, amount: int) -> None:
        self.calls.append(("scroll", direction))

    def type(self, text: str) -> None:
        self.calls.append(("type", text))

    def key(self, combination: str) -> None:
        self.calls.append(("key", combination))

    def run(self, command: str) -> None:
        self.calls.append(("run", command))

    def _refocus(self, window: AppWindow) -> None:
        others = [make_window(w.address, w.app, w.title, w.focus_order + 1) for w in self.shown]
        self.shown = [make_window(window.address, window.app, window.title, 0), *others]


class FakeScreenWork:
    """Records what the conductor asks of the planner."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []
        self.busy = False
        self.asking = False
        self.question = ""
        self.on_done = None
        self.looks: int | None = None

    def prepare(self, task: str) -> None:
        self.calls.append(("prepare", task))

    def start(self, task: str, on_done, *, looks: int | None = None) -> None:
        self.calls.append(("start", task))
        self.looks = looks
        self.busy, self.on_done = True, on_done

    def drop(self) -> None:
        self.calls.append(("drop", ""))

    def stop(self) -> None:
        self.calls.append(("stop", ""))
        self.busy = False

    def steer(self, text: str) -> None:
        self.calls.append(("steer", text))

    def answer(self, yes: bool) -> None:
        self.calls.append(("answer", "yes" if yes else "no"))


class FakePanel:
    def __init__(self) -> None:
        self.heard_texts: list[str] = []
        self.shown: list[str] = []

    def heard(self, text: str) -> None:
        self.heard_texts.append(text)

    def doing(self, text: str, tone: str = "working") -> None:
        self.shown.append(text)


class Clock:
    def __init__(self) -> None:
        self.now = 100.0

    def __call__(self) -> float:
        return self.now


def make_world(desktop: FakeDesktop) -> World:
    return World(apps=APPS, windows=desktop.windows)


class FakeDecisions:
    """Answers each request from `script`, a function of the words and the silence that returns what to say.

    What it returns names options by a part of their key: `{"kind": "switch window", "window": "foot"}`, and a value
    by its first and last word: `{"value": ("cheap", "Lisbon")}`. Anything it leaves out is a sure no, or an unsure
    choice of the first option.
    """

    name = "fake"

    def __init__(self, script=lambda words, silence: {}, *, error: Exception | None = None) -> None:
        self.script, self.error = script, error
        self.asked: list[tuple[str, float]] = []
        self.questions: list[dict] = []
        self.contents: list[list[dict]] = []

    def decide(self, content, questions):
        from wingsuit.decisions import Answer, Decided

        text = content[0]["text"]
        words = text.split("“", 1)[1].split("”", 1)[0] if "“" in text else ""
        silence = float(text.split("silent for ", 1)[1].split(" s", 1)[0]) if "silent for" in text else 0.0
        self.asked.append((words, silence))
        self.questions.append(questions)
        self.contents.append(content)
        if self.error:
            raise self.error
        said = dict(self.script(words, silence))
        answers = {}
        for key, question in questions.items():
            if question["type"] == "noul":
                p = float(said.get(key, 0.9 if key == "addressed" else 0.0))
                answers[key] = Answer(value=p, probabilities={"yes": p, "no": 1 - p}, confidence=max(p, 1 - p))
                continue
            options = list(question["criteria"])
            wanted = said.get(key)
            if key in ("value_first", "value_last") and "value" in said:
                wanted = said["value"][0 if key == "value_first" else 1]
            chosen = next((o for o in options if wanted is not None and str(wanted).lower() in o.lower()), None)
            confidence = float(said.get(f"{key}_confidence", 0.95)) if chosen else 0.3
            chosen = chosen or options[0]
            rest = (1 - confidence) / max(1, len(options) - 1)
            probabilities = {o: (confidence if o == chosen else rest) for o in options}
            probabilities |= said.get(f"{key}_probabilities", {})
            answers[key] = Answer(value=chosen, probabilities=probabilities, confidence=confidence)
        return Decided(answers=answers, tokens=1000, ms=150)


class FakeWriter:
    def __init__(self, value: str = "", *, error: Exception | None = None) -> None:
        self.value, self.error, self.asked, self.before = value, error, [], []

    def write(self, words: str, kind: str, before: str = "") -> str:
        self.asked.append((words, kind))
        self.before.append(before)
        if self.error:
            raise self.error
        return self.value


class FakeRecorder:
    def __init__(self) -> None:
        self.events: list[tuple[str, dict]] = []

    def write(self, event: str, **fields) -> None:
        self.events.append((event, fields))
