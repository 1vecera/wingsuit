"""Ask a decision model what the user's words mean, and turn the options it chose into actions in plain code.

One request asks everything at once about the words heard so far: has he finished, is he speaking to the computer
at all, does he say stop, does he take back what ran last, what kind of request it is, which program, window, site or
workspace he means, and which of his own words hold a value such as a search phrase or the text to type. No rule
reads his words. Plain code only turns the chosen options into a desktop entry, a window's address, a web address or
a file, and hands the words to the planner, which sees the screen, when the model is not sure enough.
"""

import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass, field, replace

from wingsuit.catalogue import SEARCH, SITES, Apps, FileIndex, Site, search_address
from wingsuit.decisions import Answer, Decided, audio_block, choice, text_block, yes_no
from wingsuit.hyprland import AppWindow
from wingsuit.shortcuts import Menu, Shortcut, Shortcuts, command_line, load_shortcuts

__all__ = [
    "ELSEWHERE",
    "THRESHOLDS",
    "Action",
    "Plan",
    "Question",
    "Situation",
    "Thresholds",
    "Words",
    "World",
    "ask",
    "complete",
    "decide",
    "focused_menu",
    "has_finished",
]


@dataclass(frozen=True, kw_only=True)
class Thresholds:
    """Every level a probability or a confidence of the decision model is compared with, in one place.

    `bench/decide_tune.py` prints, from replays of the bench's recordings, a table for each level: what would have
    been cut off, how long each would have waited, what room talk would have started, and what would have been right.
    The values here are the ones its tables chose; the README says which row each came from.
    """

    quiet: float = 0.4
    """Seconds of silence from which his words may be acted on: while his voice still sounds, more words are coming."""
    finished: float = 0.93
    """The probability that he has finished from which his words are acted on, once he is `quiet`."""
    late: float = 3.0
    """Seconds of silence from which `finished_late` applies instead of `finished`."""
    finished_late: float = 0.6
    """The probability that he has finished from which his words are acted on after `late` seconds of silence."""
    prepare: float = 0.7
    """The probability that he has finished from which screen work starts early, its first lines held."""
    addressed: float = 0.5
    """The probability that he speaks to the computer below which finished words are left alone."""
    turn_done: float = 0.6
    """Smart Turn's probability, from the sound of his voice, from which it agrees that he has finished.

    Then `finished_turn` is enough from `quiet` s of silence and `finished_turn_late` from `turn_late` s.
    """
    finished_turn: float = 0.93
    """The probability that he has finished that is enough, once he is `quiet` and the sound agrees."""
    turn_late: float = 2.0
    """Seconds of silence from which `finished_turn_late` is enough when the sound agrees that he has finished."""
    finished_turn_late: float = 0.6
    turn_hold: float = 0.0
    """Smart Turn's probability below which nothing acts and nothing is left alone before `late`: he goes on."""
    stop: float = 0.8
    """The probability that he says stop from which everything that runs halts."""
    relation: float = 0.6
    """The confidence in how his newest words relate to what came before from which that relation is used."""
    kind: float = 0.6
    """The confidence in the kind of request below which the planner gets his words, with the screen."""
    target: float = 0.5
    """The confidence in the program, window, site, workspace or scrolling from which it is used."""
    shortcut: float = 0.7
    """The confidence in the keyboard shortcut from which its keys are pressed: a key cannot always be taken back."""
    span: float = 0.6
    """The confidence in the first and in the last word of a value from which his own words are used."""
    verbatim: float = 0.4
    """The probability that a value is a run of his own words from which those words are used as it."""
    open_ended: float = 0.6
    """The probability that a request has no clear end ("make it pretty") from which the planner gets a short budget."""
    remember: float = 0.6
    """The probability that he said something to keep in mind from which it goes into the session's memory."""
    unheard: float = 0.25
    """The probability of his speaking to the computer from which words that were left alone are still remembered."""


THRESHOLDS = Thresholds()

NONE = "none of these"
"""The option for nothing that fits, in every choice of a target."""
KINDS = {
    "open program": "Start a program, or a new window of one.",
    "switch window": "Bring a window that is already open to the front.",
    "open site": "Open a well-known web site by its name.",
    "open address": "Open a web address that he says or spells out.",
    "search": "Search the web or a site for something.",
    "open file": "Open a file or folder by its name.",
    "scroll": "Scroll what is on the screen.",
    "workspace": "Go to a numbered workspace.",
    "type": "Type text into the window in focus: words he dictates, or text he asks for.",
    "screen": "Anything that needs a look at the screen: click, select, read, fill in, copy, close, or several steps.",
}
AFTER_ACTION = {
    "other one": 'Swap what the assistant just did for the next likely choice, as in "no, the other one".',
    "undo": 'Only take back what the assistant just did, as in a bare "no" or "undo that".',
}
ANSWERS = {"yes": "Answer yes to the assistant's question.", "no": "Answer no to the assistant's question."}
RELATIONS = {
    "new": "A request of its own.",
    "continue": "More of the same request: the rest of its sentence, more text to type, a detail or the fix of a "
    'detail ("no, in Prague"), or a next step on what the assistant just did ("and type ls", "multiply them by two").',
    "correct": "He starts over or says it was wrong: his newest words alone say again all he wants, in place of the "
    'words before them, or say that what the assistant just did was wrong ("no, the browser"), or he says what he '
    'really wanted or that it was not done ("wait, but I wanted the photograph", "no, I meant the other one", '
    '"you haven\'t done it").',
    "cancel": 'He calls off what came before ("never mind", "forget it", "cancel that").',
    "filler": 'Nothing to do: only a filler, a hesitation or an acknowledgment ("um", "okay", "yes" when nothing was '
    "asked), or he talks to himself. A remark about what the assistant did or did not do is never a filler.",
}
"""How his newest stretch of words relates to the words before it and to what the assistant did."""
SHORTCUT_KIND = (
    "Press a key command of {program} that does what he asks without a look at the screen, as in {examples}, or any "
    "other in the list of its shortcuts."
)
SHORTCUT_EXAMPLES = 5
SCREEN_OTHERWISE = (
    "Anything that needs a look at the screen: click, select, read, fill in, or several steps; also what no "
    "shortcut of the program in focus does."
)
ELSEWHERE = " (on another workspace or screen)"
"""The end of the name of a focused window that is not on the working screen: its keys are none of his business."""
VALUE_KINDS = ("search", "open address", "type", "open file")
"""Kinds whose value is a phrase, text, a name or an address rather than one of a list."""
SCROLLS = {"down": "", "up": "", "top": "All the way to the top.", "bottom": "All the way to the bottom."}
SCROLL_SIZES = {"a little": "A few lines.", "a page": "About a screenful.", "a lot": "Several screens."}
SCROLL_STEPS = {"a little": 3, "a page": 6, "a lot": 15}
WORKSPACES = 10
MOST_OPTIONS = 254
"""Options of one choice besides `none of these`; the API takes 255."""
PAUSE_SHOWN = 0.25
"""Pauses shorter than this many seconds are not marked in the words the model reads."""
PUNCTUATION = " .,!?;:\"'“”„‘’()"
DEFAULT_NOTES = {
    "x-scheme-handler/https": "the default web browser",
    "x-terminal": "the default terminal",
    "inode/directory": "the default file manager",
    "text/plain": "the default text editor",
}
SCENE = (
    "A man is speaking near his Linux desktop, which has a voice assistant. The assistant hears everything he says, "
    "also talk that is not meant for it. It can start programs, switch between open windows, open web sites and "
    "addresses, search the web, open files, scroll, switch workspaces, type what he dictates, stop, and do anything "
    "else on the screen by looking at it. He speaks English with a Czech accent, often in long run-on sentences with "
    "restarts and repeated words, and he pauses to think in the middle of a sentence."
)


@dataclass(frozen=True, kw_only=True)
class World:
    """What the words can name: programs, the open windows, sites and files."""

    apps: Apps
    windows: Callable[[], list[AppWindow]]
    files: FileIndex | None = None
    sites: dict[str, Site] = field(default_factory=lambda: dict(SITES))
    shortcuts: Shortcuts = field(default_factory=load_shortcuts)


@dataclass(frozen=True, kw_only=True)
class Action:
    """One thing to do: `kind` says what, `target` says on what, and `label` says it in a few words for the panel.

    Kinds: `launch` a program by desktop id, `focus` a window by address, `url` an address, `search` an address too,
    `scroll` up, down, top or bottom by `amount` notches, `workspace` by number, `file` a path, `type` text, `keys`
    to press, `run` a command line, and `screen` a task for the planner.
    """

    kind: str
    target: str
    label: str
    amount: int = 0
    alternatives: tuple[tuple[str, str, str], ...] = ()
    """Other kinds, targets and labels the model found likely, best first, for "no, the other one"."""
    words: str = ""
    """The words it came from, as heard."""

    @property
    def key(self) -> tuple[str, str, int]:
        """What makes two actions the same one."""
        return self.kind, self.target, self.amount

    def other(self) -> "Action | None":
        """Return the first alternative as an action, with the rest as its own alternatives, or None."""
        if not self.alternatives:
            return None
        (kind, target, label), *rest = self.alternatives
        return replace(self, kind=kind, target=target, label=label, alternatives=tuple(rest))


@dataclass(frozen=True, kw_only=True)
class Words:
    """What he said so far in one request, in stretches with the pause before each, and how long he has been quiet."""

    pieces: tuple[tuple[float, str], ...]
    """Each stretch of his words after the seconds of the pause before it, 0 for the first."""
    silence: float = 0.0
    """Seconds since his voice last sounded; 0 while he speaks."""

    @property
    def text(self) -> str:
        """Return the words as one line."""
        return " ".join(piece for _, piece in self.pieces if piece)

    def shown(self) -> str:
        """Return the words with each longer pause marked where it fell, as the model reads them."""
        parts = []
        for pause, piece in self.pieces:
            if pause >= PAUSE_SHOWN and parts:
                parts.append(f"[pause {pause:.1f} s]")
            if piece:
                parts.append(piece)
        return " ".join(parts)


@dataclass(frozen=True, kw_only=True)
class Situation:
    """The state his words may refer to: what ran last and how it ended, what runs, and what is on the desktop."""

    last: str = ""
    """What ran for his previous words, such as `switched to Foot: ~`, or ''."""
    last_words: str = ""
    last_ago: float = 0.0
    result: str = ""
    """How what ran last ended: the planner's last report, or that it failed, or ''."""
    options: tuple[str, ...] = ()
    """The other choices the last action had, as shown for "the other one"."""
    working: str = ""
    """The task the planner works on now, or ''."""
    question: str = ""
    """A question the computer asked him and waits on, or ''."""
    focused: str = ""
    """The window in focus, by its program and title."""
    pointer: str = ""
    """The window the mouse pointer rests over, or where it rests."""
    selection: str = ""
    """The start of the text selected now, or ''."""
    memory: str = ""
    """What he asked earlier in this session and how it ended, newest first, as `Memory.render` writes it, or ''."""


@dataclass(frozen=True, kw_only=True)
class Question:
    """One request to the decision model, with what is needed to read its answers back."""

    content: list[dict]
    questions: dict[str, dict]
    words: Words
    tokens: tuple[str, ...]
    """His words, split at spaces, in the order the value's options number them."""
    programs: dict[str, str]
    """Option key to desktop entry id."""
    windows: dict[str, AppWindow]
    """Option key to window."""
    sites: dict[str, Site]
    positions: dict[str, int]
    """Option key to the index of a word in `tokens`."""
    earlier: bool = False
    """His words hold stretches before the newest one that nothing has acted on yet."""
    light: bool = False
    """Asked while his voice still sounds: only whether he finished, speaks to it, says stop, and the kind."""
    shortcuts: dict[str, Shortcut] = field(default_factory=dict)
    """Option key to the shortcut of the program in focus."""
    focused: str = ""
    """The address of the window in focus when the question was written, whose shortcuts it offers; '' for none."""


@dataclass(frozen=True, kw_only=True)
class Plan:
    """What to do about the words now, and why."""

    step: str
    """`wait`, `prepare`, `stop`, `ignore`, `act`, `write`, `screen`, `other`, `undo` or `answer`; or, for his newest
    stretch of words, `drop` it as a filler, `restart` the request from it, or `cancel` the words before it."""
    why: str = ""
    action: Action | None = None
    task: str = ""
    """The planner's task for `prepare` and `screen`."""
    kind: str = ""
    """For `write`: the kind of request whose value a model must write."""
    site: Site | None = None
    """For `write` of a search: where it searches."""
    correction: bool = False
    """The words take back what ran for the words before."""
    follow: bool = False
    """The words go on from what ran for the words before, which the planner then hears of."""
    yes: bool = False
    open_ended: bool = False
    """For `screen`: the request has no clear end, so the planner gets a short budget of looks."""
    remember: bool = False
    """The words say something to keep in mind, whether or not they are acted on."""


def ask(words: Words, situation: Situation, world: World, *, audio: bytes = b"", light: bool = False) -> Question:
    """Write one request about `words`: the shared input and every question, with the options numbered back.

    A `light` request, made while his voice still sounds and nothing may act, leaves out the programs, windows, sites
    and his words as options, which are most of its tokens; it can still stop work or start the planner early.
    """
    windows = world.windows()
    programs = _program_options(world.apps)
    shown_windows = _window_options(windows, world.apps)
    sites = {_site_key(key, site): site for key, site in world.sites.items()}
    tokens = tuple(words.text.split())
    first = max(0, len(tokens) - MOST_OPTIONS)
    positions = {f"{index + 1} {token[:40]}": index for index, token in enumerate(tokens[first:], start=first)}
    menu = focused_menu(world, windows, elsewhere=situation.focused.endswith(ELSEWHERE))
    kinds = dict(KINDS)
    if menu is not None:
        kinds.pop("screen")
        examples = ", ".join(f"“{shortcut.say}”" for shortcut in menu.shortcuts[:SHORTCUT_EXAMPLES])
        kinds |= {"shortcut": SHORTCUT_KIND.format(program=menu.program, examples=examples), "screen": SCREEN_OTHERWISE}
    if situation.last:
        kinds |= AFTER_ACTION
    if situation.question:
        kinds |= ANSWERS
    questions = {
        "finished": yes_no(
            "Has he finished saying what he wants the assistant to do, so that it should act now?",
            yes="He has said all of it; acting now would not cut him off.",
            no="More is coming: he stopped in the middle of a sentence or of the text he dictates, paused to think, "
            "used a filler such as um, or is restarting.",
        ),
        "addressed": yes_no(
            "Is he talking to the assistant, asking it to do something on the computer?",
            yes='A request or a command for the computer, also one put as a wish ("I want to write an email to Jana '
            'that…"); text he dictates for it to type, even when that text speaks to someone else; an answer to '
            'its question; or a remark about what it did or did not do, or what he wanted instead ("wait, but I '
            'wanted…", "you should paste it into…").',
            no="He talks to someone else in the room or on the phone, wonders aloud about something that is not on the "
            "computer, or reads something out.",
        ),
        "stop": yes_no("Do his latest words tell the assistant to stop or cancel what it is doing?"),
        "kind": choice("What does he want the assistant to do?", kinds),
        "site": choice("Which web site does he mean?", {key: "" for key in sites} | {NONE: "No site here fits."}),
        "search_site": choice(
            "Where should the search run?",
            {"the web": "A web search engine."} | {key: "" for key, site in sites.items() if site.search},
        ),
        "scroll": choice("Which way should it scroll?", SCROLLS),
        "scroll_size": choice("How far should it scroll?", SCROLL_SIZES),
        "workspace": choice("Which workspace number does he mean?", {str(n): "" for n in range(1, WORKSPACES + 1)}),
    }
    if light:
        questions = {key: questions[key] for key in ("finished", "addressed", "stop", "kind")}
        programs, shown_windows, sites, positions = {}, {}, {}, {}
    if menu is not None and not light:
        options = {shortcut.say: shortcut.option for shortcut in menu.shortcuts}
        questions["shortcut"] = choice(
            f"Which keyboard shortcut of {menu.program} does he ask for?",
            options | {NONE: "None of these is what he asks for."},
        )
    if programs:
        questions["program"] = choice("Which program does he mean?", programs | {NONE: "No program here fits."})
    if shown_windows:
        options = {key: note for key, (_, note) in shown_windows.items()}
        questions["window"] = choice("Which open window does he mean?", options | {NONE: "No open window fits."})
        questions["any_window"] = yes_no(
            "Would any window of the program he names do, because he names only the program, not one window of it?",
            yes='As in "switch to the terminal".',
            no='He means one particular window, as in "the GitHub one" or "the other window".',
        )
    earlier = len([piece for _, piece in words.pieces if piece]) > 1
    relations = RELATIONS if earlier or situation.last or situation.memory else {key: RELATIONS[key] for key in ("new", "filler")}
    if not light:
        # The newest stretch is named here, not in the shared scene, where it drew the other answers to itself.
        newest = next((piece for _, piece in reversed(words.pieces) if piece), "")
        questions["relation"] = choice(
            f"His newest words are the last stretch, “{newest[-300:]}”. How do they relate to his words before them "
            "and to what the assistant did?",
            relations,
        )
        questions["remember"] = yes_no(
            "Besides or instead of asking for something, does he tell the assistant something to keep in mind for "
            "later requests?",
            yes="How he likes things done, a name or what a thing is called, or that something he said before was "
            'wrong ("I prefer pink", "call it the garden slide", "that is not what I meant").',
            no="Only a request, a filler or talk that is not for the assistant.",
        )
        questions["open_ended"] = yes_no(
            "Is all that he asks for open-ended, with no clear point at which it is done?",
            yes='Only a wish about quality or style that can be pursued without end ("make it pretty", "improve it", '
            '"tidy this up", "make it look better").',
            no="A request with a clear result: open, type, draw, find, add or change one thing; also one that mixes "
            'such a task with a wish like "make it pretty".',
        )
    if positions:
        value = (
            "Some requests carry a value in his words: the phrase to search for, the text to type, the name of a "
            "file, or a web address. Leave out the command words and the name of the site."
        )
        options = {key: "" for key in positions} | {NONE: "His words hold no such value."}
        questions["value_first"] = choice(f"{value} Which of his words does that value begin with?", options)
        questions["value_last"] = choice(f"{value} Which of his words does that value end with?", options)
        questions["verbatim"] = yes_no(
            "Is that value exactly a run of his own words as he said them, ready to use without rewriting?",
            yes="The words between its first and its last word are the value as it is.",
            no="It must be composed, translated or corrected, or put together from letters he spells out or words "
            'such as "dot com".',
        )
    content = [text_block(_describe_scene(words, situation, windows, world.apps, audio=bool(audio)))]
    if audio:
        content.append(audio_block(audio))
    return Question(
        content=content,
        questions=questions,
        words=words,
        tokens=tokens,
        programs=_program_ids(world.apps),
        windows={key: window for key, (window, _) in shown_windows.items()},
        sites=sites,
        positions=positions,
        earlier=earlier,
        light=light,
        shortcuts={shortcut.say: shortcut for shortcut in menu.shortcuts} if menu is not None and not light else {},
        focused=next((window.address for window in windows if window.focus_order == 0), "") if menu is not None else "",
    )


def decide(
    question: Question, decided: Decided, world: World, thresholds: Thresholds = THRESHOLDS, *, turn: float | None = None
) -> Plan:
    """Turn the model's answers to `question` into what to do now; anything it is not sure of goes to the planner.

    `turn` is Smart Turn's latest probability in this silence that he has finished, from the sound of his voice, or
    None. Whether he is done, how his newest words relate to what came before, and whether he speaks to the computer
    at all are decided once he has finished, on all his words together.
    """
    answers, t = decided.answers, thresholds
    words = question.words.text
    stop, finished, addressed = answers["stop"].yes, answers["finished"].yes, answers["addressed"].yes
    kind = answers["kind"]
    if stop >= t.stop:
        return Plan(step="stop", why=f"stop {stop:.2f}")
    silence = question.words.silence
    sound = "" if turn is None else f", sound {turn:.2f}"
    remember, open_ended = answers.get("remember"), answers.get("open_ended")
    keep = remember is not None and remember.yes >= t.remember
    ended = open_ended is not None and open_ended.yes >= t.open_ended
    relation = answers.get("relation")
    related = str(relation.value) if relation is not None and relation.confidence >= t.relation else "new"
    how = f"{related} {relation.confidence:.2f}" if relation is not None else related
    goes_on = turn is not None and turn < t.turn_hold
    alone = related == "filler" and not question.earlier and addressed < t.addressed
    if alone and silence >= t.quiet and finished >= t.finished_late and not goes_on:
        # A filler that is all he said runs nothing, so it needs less than acting does. After other words a filler
        # stays with them: the model calls pieces of dictation fillers too.
        return Plan(step="drop", why=f"only a filler: {how}, finished {finished:.2f}{sound}", remember=keep or addressed >= t.unheard)
    if question.light or silence < t.quiet or not has_finished(finished, silence, turn, t):
        early = finished >= t.prepare and addressed >= t.addressed and kind.value == "screen"
        if early and kind.confidence >= t.kind:
            return Plan(
                step="prepare", task=words, why=f"finished {finished:.2f}{sound}, screen {kind.confidence:.2f}", open_ended=ended
            )
        return Plan(step="wait", why=f"finished {finished:.2f}{sound}")
    if related == "cancel":
        return Plan(step="cancel", why=f"called off: {how}")
    if related == "correct" and question.earlier:
        return Plan(step="restart", why=f"said again: {how}")
    if addressed < t.addressed:
        return Plan(
            step="ignore", why=f"not for the computer: addressed {addressed:.2f}", remember=keep or addressed >= t.unheard
        )
    correction = related == "correct"
    follow = related == "continue" and not question.earlier
    if kind.confidence < t.kind:
        why = f"unsure what he wants: {kind.value} {kind.confidence:.2f}"
        return Plan(step="screen", task=words, why=why, correction=correction, follow=follow, open_ended=ended, remember=keep)
    chosen = str(kind.value)
    if chosen in ANSWERS:
        return Plan(step="answer", yes=chosen == "yes", why=f"{chosen} {kind.confidence:.2f}")
    if chosen == "other one":
        return Plan(step="other", why=f"the other one {kind.confidence:.2f}")
    if chosen == "undo":
        return Plan(step="undo", why=f"undo {kind.confidence:.2f}")
    if chosen == "screen":
        return Plan(
            step="screen", task=words, why=f"screen work {kind.confidence:.2f}", correction=correction, follow=follow,
            open_ended=ended, remember=keep,
        )
    plan = _resolve(chosen, question, answers, world, t)
    why = f"{chosen} {kind.confidence:.2f}; {plan.why}".rstrip("; ")
    return replace(plan, correction=correction, follow=follow, why=why, remember=keep)


def focused_menu(world: World, windows: list[AppWindow], *, elsewhere: bool = False) -> Menu | None:
    """Return the shortcuts that may be pressed in the window in focus, or None when there is none or it is `elsewhere`.

    A window that is not on the screen he works on is left alone: keys would go to it, and he cannot see them act.
    """
    focused = next((window for window in windows if window.focus_order == 0), None)
    if focused is None or elsewhere:
        return None
    app = world.apps.of_window(focused)
    return world.shortcuts.menu(focused.app, name=app.name if app else focused.app)


def has_finished(finished: float, silence: float, turn: float | None, t: Thresholds = THRESHOLDS) -> bool:
    """Say whether he has finished, from Gemini's `finished` and Smart Turn's `turn` after `silence` seconds.

    While the sound says he goes on, nothing counts before `late`. When it agrees that he has finished, the levels
    `finished_turn` and, from `turn_late`, `finished_turn_late` are enough; otherwise `finished` and, from `late`,
    `finished_late`, as without the sound.
    """
    if turn is not None and turn < t.turn_hold and silence < t.late:
        return False
    agreed = t.finished_turn_late if silence >= t.turn_late else t.finished_turn
    if turn is not None and turn >= t.turn_done and finished >= agreed:
        return True
    return finished >= (t.finished_late if silence >= t.late else t.finished)


def complete(plan: Plan, value: str, question: Question, world: World) -> Plan:
    """Finish a `write` plan with the value a model wrote; a value that resolves to nothing goes to the planner."""
    done = _with_value(plan.kind, value, question=question, world=world, site=plan.site)
    return replace(done, correction=plan.correction, follow=plan.follow)


def _resolve(kind: str, question: Question, answers: dict[str, Answer], world: World, t: Thresholds) -> Plan:
    """Resolve the options chosen for `kind` into an action, a value to write, or the planner when unsure."""
    words = question.words.text
    unsure = lambda what, answer: Plan(step="screen", task=words, why=f"unsure which {what}: {answer.value} {answer.confidence:.2f}")
    if kind == "open program":
        answer = answers.get("program")
        if answer is None:
            return Plan(step="screen", task=words, why="no programs are installed")
        if answer.value not in question.programs:
            return unsure("program", answer)
        ranked = [(key, p) for key, p in answer.ranked() if key in question.programs]
        apps = [world.apps.all[question.programs[key]] for key, _ in ranked]
        kind_of = lambda app: (app.generic or app.id).lower()
        alike = sum(p for (_, p), app in zip(ranked, apps, strict=True) if kind_of(app) == kind_of(apps[0]))
        if max(answer.confidence, alike) < t.target:
            return unsure("program", answer)
        apps = [app for (_, p), app in zip(ranked, apps, strict=True) if p >= 0.05]
        actions = [("launch", app.id, f"Open {app.name}") for app in apps]
        return _act(actions, words)
    if kind == "switch window":
        answer = answers.get("window")
        if answer is None or answer.value == NONE:
            return Plan(step="screen", task=words, why="no open window fits")
        ranked = [(key, p) for key, p in answer.ranked() if key in question.windows]
        top = question.windows[str(answer.value)]
        # Two windows of one program together count as sure when any of them would do, as for "the terminal".
        same = sum(p for key, p in ranked if question.windows[key].app == top.app)
        any_window = answers.get("any_window")
        sure = max(answer.confidence, same) if any_window is not None and any_window.yes >= 0.5 else answer.confidence
        if sure < t.target:
            return unsure("window", answer)
        actions = [("focus", question.windows[key].address, f"Switch to {_name(question.windows[key])}") for key, p in ranked if p >= 0.02]
        return _act(actions, words)
    if kind == "open site":
        answer = answers["site"]
        if answer.value == NONE or answer.confidence < t.target:
            return unsure("site", answer)
        sites = [question.sites[key] for key, p in answer.ranked() if key in question.sites and p >= 0.05]
        return _act([("url", site.url, f"Open {site.name}") for site in sites], words)
    if kind == "shortcut":
        return _press(question, answers.get("shortcut"), t)
    if kind == "workspace":
        answer = answers["workspace"]
        if answer.confidence < t.target:
            return unsure("workspace", answer)
        return _act([("workspace", str(answer.value), f"Workspace {answer.value}")], words)
    if kind == "scroll":
        direction, size = answers["scroll"], answers["scroll_size"]
        if direction.confidence < t.target:
            return unsure("way to scroll", direction)
        amount = SCROLL_STEPS.get(str(size.value), SCROLL_STEPS["a page"]) if size.confidence >= t.target else SCROLL_STEPS["a page"]
        label = {"top": "Scroll to the top", "bottom": "Scroll to the bottom"}.get(str(direction.value), f"Scroll {direction.value}")
        action = Action(kind="scroll", target=str(direction.value), label=label, amount=amount, words=words)
        return Plan(step="act", action=action)
    site = None
    if kind == "search":
        where = answers["search_site"]
        site = question.sites.get(str(where.value)) if where.confidence >= t.target else None
        site = site or SEARCH
    value, why = _span(question, answers, t)
    if value is None:
        return Plan(step="write", kind=kind, site=site, why=why)
    return replace(_with_value(kind, value, question=question, world=world, site=site), why="his own words")


def _press(question: Question, answer: Answer | None, t: Thresholds) -> Plan:
    """Turn the shortcut the model chose into keys to press, or a command to run; when it is unsure, into screen work."""
    words = question.words.text
    if answer is None or answer.value not in question.shortcuts:
        return Plan(step="screen", task=words, why="no shortcut fits")
    if answer.confidence < t.shortcut:
        return Plan(step="screen", task=words, why=f"unsure which shortcut: {answer.value} {answer.confidence:.2f}")
    shortcut = question.shortcuts[str(answer.value)]
    kind, target = ("run", command_line(shortcut)) if shortcut.command else ("keys", shortcut.keys)
    action = Action(kind=kind, target=target, label=shortcut.label, words=words)
    return Plan(step="act", action=action, why=f"{shortcut.say} {answer.confidence:.2f}")


def _span(question: Question, answers: dict[str, Answer], t: Thresholds) -> tuple[str | None, str]:
    """Return the run of his words the model points at as the value, or None and why a model must write it."""
    first, last, verbatim = answers.get("value_first"), answers.get("value_last"), answers.get("verbatim")
    if first is None or last is None or verbatim is None:
        return None, "no words to point at"
    if verbatim.yes < t.verbatim:
        return None, f"not his words as said: verbatim {verbatim.yes:.2f}"
    if NONE in (first.value, last.value) or min(first.confidence, last.confidence) < t.span:
        return None, f"unsure where the value is: {first.confidence:.2f} to {last.confidence:.2f}"
    start, end = question.positions[str(first.value)], question.positions[str(last.value)]
    if end < start:
        return None, "the value ends before it begins"
    if start == min(question.positions.values()) and start > 0:
        return None, "the value may begin before the words the model was shown"
    return " ".join(question.tokens[start : end + 1]), ""


def _with_value(kind: str, value: str, *, question: Question, world: World, site: Site | None) -> Plan:
    """Turn a value into the action of `kind`, or into screen work when it names nothing that can be opened."""
    words = question.words.text
    bare = value.strip(PUNCTUATION)
    if kind == "type":
        return Plan(step="act", action=Action(kind="type", target=value.strip(), label=f"Type “{_short(value)}”", words=words))
    if kind == "search":
        site = site or SEARCH
        return Plan(
            step="act",
            action=Action(kind="search", target=search_address(site, bare), label=f"Search {site.name}: {bare}", words=words),
        )
    if kind == "open address":
        address = _address(bare)
        if not address:
            return Plan(step="screen", task=words, why=f"not a web address: {bare}")
        return Plan(step="act", action=Action(kind="url", target=address, label=f"Open {address.removeprefix('https://')}", words=words))
    found = world.files.find(bare) if world.files and bare else []
    if not found:
        return Plan(step="screen", task=words, why=f"no file is called {bare}")
    others = tuple(("file", str(path), f"Open {path.name}") for path in found[1:5])
    action = Action(kind="file", target=str(found[0]), label=f"Open {found[0].name}", alternatives=others, words=words)
    return Plan(step="act", action=action)


def _act(choices: list[tuple[str, str, str]], words: str) -> Plan:
    """Act on the first of `choices`, keeping the rest for "the other one"."""
    (kind, target, label), *rest = choices
    return Plan(step="act", action=Action(kind=kind, target=target, label=label, alternatives=tuple(rest), words=words))


def _address(value: str) -> str:
    """Return `value` as an https address when it has a host with a dot and no spaces, else ''."""
    candidate = value.strip().lower()
    candidate = candidate if "://" in candidate else f"https://{candidate}"
    host = urllib.parse.urlsplit(candidate).hostname or ""
    if " " in candidate or "." not in host or host.startswith(".") or host.endswith("."):
        return ""
    return candidate


def _describe_scene(words: Words, situation: Situation, windows: list[AppWindow], apps: Apps, *, audio: bool) -> str:
    """Write the shared input: the scene, his words with their pauses, the silence, and the state they may refer to."""
    lines = [SCENE, "", "What he has said so far, from a speech recognizer that makes small mistakes, with his pauses:"]
    lines.append(f"“{words.shown()}”")
    lines.append(f"He has now been silent for {words.silence:.1f} s." if words.silence >= 0.1 else "He is still speaking.")
    if audio:
        lines.append("The last seconds of his voice follow as audio.")
    lines.append("")
    if situation.last:
        lines.append(
            f"Before these words, the assistant {situation.last} {situation.last_ago:.0f} s ago, "
            f"after he said “{situation.last_words}”."
            + (f" It ended: {situation.result.rstrip('.')}." if situation.result else "")
        )
        if situation.options:
            lines.append(f"Its other choices for that were: {'; '.join(situation.options)}.")
    if situation.question:
        lines.append(f"The assistant asked him “{situation.question}” and waits for yes or no.")
    elif situation.working:
        lines.append(f"The assistant is working on: {situation.working}")
    else:
        lines.append("The assistant is not working on anything.")
    focused = situation.focused or _name(next((window for window in windows if window.focus_order == 0), None), apps)
    lines.append(f"The window in focus: {focused}." if focused else "No window has the focus.")
    if situation.pointer:
        lines.append(f"The mouse pointer rests over {situation.pointer}.")
    if situation.selection:
        lines.append(f"Selected now: “{situation.selection}”.")
    if situation.memory:
        lines.append("")
        lines.append(
            "Earlier in this session, newest first. His words may refer back to these (\"it\", \"the other one\", "
            "\"like before\"), and a remark about what the assistant did or did not do is meant for it:"
        )
        lines.append(situation.memory)
    return "\n".join(lines) + "\n"


def _program_options(apps: Apps) -> dict[str, str]:
    """Return each program's option key and what it is: its generic name, and whether it is a default."""
    notes: dict[str, list[str]] = {}
    for mime_type, note in DEFAULT_NOTES.items():
        if (app := apps.default(mime_type)) is not None:
            notes.setdefault(app.id, []).append(note)
    options = {}
    for key, app_id in _program_ids(apps).items():
        app = apps.all[app_id]
        described = [app.generic] if app.generic and app.generic.lower() != app.name.lower() else []
        options[key] = ", ".join(described + notes.get(app_id, []))
    return options


def _program_ids(apps: Apps) -> dict[str, str]:
    """Return a unique option key for each program, its name, and the desktop entry id it stands for."""
    keys: dict[str, str] = {}
    for app in sorted(apps.all.values(), key=lambda app: app.name.lower())[:MOST_OPTIONS]:
        key = _option_key(app.name or app.id)
        keys[key if key not in keys else _option_key(f"{app.name} ({app.id})")] = app.id
    return keys


def _window_options(windows: list[AppWindow], apps: Apps) -> dict[str, tuple[AppWindow, str]]:
    """Return a unique option key for each open window, with the window and where it is in the focus order."""
    options: dict[str, tuple[AppWindow, str]] = {}
    for window in sorted(windows, key=lambda window: window.focus_order)[:MOST_OPTIONS]:
        order = {0: "in focus now", 1: "in focus just before"}.get(window.focus_order, f"used {window.focus_order + 1}. last")
        base = key = _option_key(_name(window, apps))
        number = 1
        while key in options:
            number += 1
            key = f"{base[:110]} ({number})"
        options[key] = (window, f"{order}, on workspace {window.workspace}")
    return options


def _site_key(key: str, site: Site) -> str:
    return {"wikipedia": "Wikipedia (English)", "wikipedie": "Wikipedie (Czech Wikipedia)"}.get(key, site.name)


def _name(window: AppWindow | None, apps: Apps | None = None) -> str:
    """Name a window by its program and title."""
    if window is None:
        return ""
    app = apps.of_window(window) if apps else None
    title = window.title if len(window.title) <= 70 else window.title[:69] + "…"
    program = app.name if app else window.app
    return f"{program}: {title}" if title else program


def _option_key(text: str) -> str:
    """Return `text` as an option key: at most 120 characters, without control characters or outer spaces."""
    cleaned = "".join(character if character.isprintable() else " " for character in text)
    return " ".join(cleaned.split())[:120] or "?"


def _short(text: str) -> str:
    return text if len(text) <= 40 else text[:39] + "…"
