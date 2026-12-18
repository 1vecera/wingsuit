"""The conductor acts once the decision model says he has finished, never on a pause alone, and follows corrections."""

from dataclasses import replace
from itertools import pairwise

from fakes_live import (
    APPS,
    Clock,
    FakeDecisions,
    FakeDesktop,
    FakePanel,
    FakeRecorder,
    FakeScreenWork,
    FakeWriter,
    make_window,
    make_world,
)

from wingsuit.decisions import DecisionError
from wingsuit.intent import THRESHOLDS, Action
from wingsuit.live import ASK_AT, GIVE_UP, Done, Live, _after
from wingsuit.shortcuts import load_shortcuts
from wingsuit.speech import Heard

BROWSER, TERMINAL = make_window("0xa", "chromium", "Wikipedia", 0), make_window("0xb", "foot", "~", 1)


class Voice:
    """When his voice last sounded, as the gate would tell it."""

    def __init__(self, clock: Clock) -> None:
        self.clock, self.at = clock, None

    def __call__(self):
        return self.at


def make_live(
    script=lambda words, silence: {}, *, windows=None, writer=None, error=None, thresholds=THRESHOLDS, turn=None,
    desktop=None,
):
    desktop = desktop or FakeDesktop(windows if windows is not None else [BROWSER, TERMINAL])
    screen, panel, clock, recorder = FakeScreenWork(), FakePanel(), Clock(), FakeRecorder()
    decisions = FakeDecisions(script, error=error)
    voice = Voice(clock)
    logged: list[str] = []
    live = Live(
        world=make_world(desktop), desktop=desktop, screen=screen, panel=panel, decisions=decisions, writer=writer,
        recorder=recorder, voice_at=voice, clock=clock, log=logged.append, spawn=lambda work: work(), thresholds=thresholds,
        turn=turn,
    )
    return live, desktop, screen, clock, decisions, voice, recorder, logged


def say(live, clock, voice, text, *, segment=0, final=False, after=0.2, speaking=False):
    """Speak until `after` seconds from now, then hear `text` as Scribe sends it, once he is quiet unless `speaking`."""
    clock.now += after
    voice.at = clock.now
    if not speaking:
        clock.now += THRESHOLDS.quiet + 0.05
    live.handle(Heard(text=text, final=final, at=clock.now, segment=segment))
    live.drain()


def wait(live, clock, seconds, *, step=0.05):
    """Let `seconds` of silence pass, with the conductor's timers running."""
    for _ in range(round(seconds / step)):
        clock.now += step
        live.tick()
        live.drain()


def finished_when(*endings, **said):
    """Say the words are finished once they end with one of `endings`, and what they ask for."""
    return lambda words, silence: {"finished": 0.95 if words.rstrip(".").endswith(endings) else 0.05, **said}


def test_a_clear_request_runs_once_he_is_quiet_and_the_model_says_he_finished_once_only():
    """"Open the terminal." may begin "Open the terminal and type ls": nothing acts while his voice still sounds."""
    live, desktop, *_, clock, decisions, voice, _, _ = make_live(
        finished_when("terminal", kind="open program", program="Foot")
    )
    say(live, clock, voice, "Open the", speaking=True)
    say(live, clock, voice, "Open the terminal.", speaking=True)
    assert desktop.calls == [], "the words look finished, but his voice still sounds"
    wait(live, clock, THRESHOLDS.quiet + 0.05)
    assert desktop.calls == [], "a draft never acts: the answer waits for Scribe's commit"
    live.handle(Heard(text="Open the terminal.", final=True, at=clock.now, segment=0))
    live.drain()
    assert desktop.calls == [("launch", "foot")], "the commit of the same words acts on the answer kept, at once"
    assert len(decisions.asked) == 2, "one request on his first words, one once he was quiet"
    assert set(decisions.questions[0]) == {"finished", "addressed", "stop", "kind"}, "light while his voice sounds"
    assert "program" in decisions.questions[1], "everything once he is quiet"


def test_the_moment_he_is_quiet_unchanged_words_are_asked_about_in_full():
    live, desktop, _, clock, decisions, voice, _, _ = make_live(finished_when("terminal", kind="open program", program="Foot"))
    say(live, clock, voice, "Open the terminal.", final=True, speaking=True)
    wait(live, clock, THRESHOLDS.quiet - 0.1)
    assert desktop.calls == [] and all(set(q) == {"finished", "addressed", "stop", "kind"} for q in decisions.questions)
    wait(live, clock, 0.15)
    assert desktop.calls == [("launch", "foot")], "no wait for the next step of silence"


def test_while_his_voice_sounds_changed_words_are_asked_about_once_a_second():
    live, desktop, _, clock, decisions, voice, _, _ = make_live(
        lambda words, silence: {"finished": 0.99, "kind": "type", "value": ("so", "Wednesday"), "verbatim": 0.9}
    )
    text = ""
    for word in ["so", "I", "want", "to", "write", "an", "email", "to", "Jana", "that", "the", "meeting", "is", "moved", "to", "Wednesday"]:
        text = f"{text} {word}".strip()
        say(live, clock, voice, text, speaking=True)
    assert len(decisions.asked) == 4, "fifteen changes of the words in three seconds: the first, then one a second"
    assert desktop.calls == [], "nothing while his voice sounds, however sure the model is"


def test_long_dictation_runs_on_through_pauses_and_commits_until_he_is_done():
    """Scribe commits a stretch after each thinking pause; none of them ends the request."""
    script = lambda words, silence: {
        "finished": 0.97 if words.endswith("train.") and silence >= 0.6 else 0.1,
        "kind": "type",
        "value": ("Dear", "train."),
        "verbatim": 0.95,
    }
    live, desktop, _, clock, decisions, voice, _, _ = make_live(script)
    say(live, clock, voice, "Write dear Peter,", segment=0, speaking=True)
    say(live, clock, voice, "Write dear Peter,", segment=0, final=True, after=0.4, speaking=True)
    wait(live, clock, 2.5)
    say(live, clock, voice, "I will be late", segment=1, speaking=True)
    say(live, clock, voice, "I will be late because I missed the train.", segment=1, final=True, after=0.6, speaking=True)
    wait(live, clock, 0.3)
    assert desktop.calls == [], "not before the model hears enough silence after the last word"
    wait(live, clock, 0.6)
    assert desktop.calls == [("type", "dear Peter, I will be late because I missed the train.")]
    asked_words = {words for words, _ in decisions.asked}
    assert "Write dear Peter, [pause 2.6 s] I will be late because I missed the train." in asked_words


def test_after_a_long_silence_a_lower_probability_that_he_finished_is_enough():
    """Dictation never looks quite finished: from `late` seconds of silence on, `finished_late` counts."""
    levels = replace(THRESHOLDS, finished=0.9, late=2.0, finished_late=0.6)
    script = lambda words, silence: {"finished": 0.7, "kind": "type", "value": ("I", "train."), "verbatim": 0.9}
    live, desktop, _, clock, _, voice, _, _ = make_live(script, thresholds=levels)
    say(live, clock, voice, "I will be late because I missed the train.", final=True, speaking=True)
    wait(live, clock, 1.9)
    assert desktop.calls == [], "0.7 is not enough before the long silence"
    wait(live, clock, 0.4)
    assert desktop.calls == [("type", "I will be late because I missed the train.")]


def test_nothing_is_asked_while_nobody_speaks():
    live, _, _, clock, decisions, _, _, _ = make_live()
    wait(live, clock, 30, step=0.5)
    assert decisions.asked == []


def test_unfinished_words_are_asked_about_again_only_at_the_silences_where_a_decision_is_due_and_then_left_alone():
    live, desktop, _, clock, decisions, voice, recorder, _ = make_live(lambda words, silence: {"finished": 0.2})
    say(live, clock, voice, "So I was thinking that")
    wait(live, clock, 3.5)
    silences = [silence for _, silence in decisions.asked]
    assert [round(silence, 1) for silence in silences] == [0.5, 0.8, 1.3, 2.0, 3.0], "the first once he is quiet, then ASK_AT"
    assert all(b > a for a, b in pairwise(silences)) and set(ASK_AT) >= {0.8, 1.3, 2.0, 3.0}
    wait(live, clock, GIVE_UP, step=0.25)
    asked = len(decisions.asked)
    wait(live, clock, 5, step=0.25)
    assert len(decisions.asked) == asked, "left alone after the long silence"
    assert any(event == "ignore" and "never finished" in fields["why"] for event, fields in recorder.events)
    assert desktop.calls == []


def test_talk_that_is_not_for_the_computer_is_ignored_and_recorded_with_why():
    live, desktop, screen, clock, _, voice, recorder, _ = make_live(
        lambda words, silence: {"finished": 0.95, "addressed": 0.03, "kind": "screen"}
    )
    say(live, clock, voice, "Honey, do you want some tea?", final=True)
    assert desktop.calls == [] and screen.calls == []
    assert [fields["why"] for event, fields in recorder.events if event == "ignore"] == [
        "not for the computer: addressed 0.03"
    ]


def test_a_spoken_stop_halts_screen_work_even_before_the_words_are_finished():
    script = lambda words, silence: (
        {"stop": 0.97} if words.startswith("Stop") else {"finished": 0.95, "kind": "screen"}
    )
    live, _, screen, clock, *_ = make_live(script)
    voice = live._voice_at_source
    say(live, clock, voice, "Click the first link.", final=True)
    assert screen.calls[-1] == ("start", "Click the first link.")
    say(live, clock, voice, "Stop", segment=1)
    assert screen.calls[-1] == ("stop", "")


def test_the_panels_stop_needs_no_model():
    live, _, screen, clock, decisions, voice, _, _ = make_live(finished_when("link", kind="screen"))
    say(live, clock, voice, "Click the first link.", final=True)
    asked = len(decisions.asked)
    live.stop()
    live.drain()
    assert screen.calls[-1] == ("stop", "") and len(decisions.asked) == asked


def test_words_the_model_is_not_sure_of_go_to_the_planner_with_the_screen():
    live, desktop, screen, clock, _, voice, recorder, _ = make_live(
        lambda words, silence: {"finished": 0.97, "kind": "open program", "kind_confidence": 0.4}
    )
    say(live, clock, voice, "Do the thing with the stuff.", final=True)
    assert desktop.calls == [] and screen.calls == [("start", "Do the thing with the stuff.")]
    assert any(event == "planner" and "unsure what he wants" in fields["why"] for event, fields in recorder.events)


def test_a_value_that_is_his_own_words_is_used_as_said():
    live, desktop, _, clock, *_ = make_live(
        finished_when("Lisbon", kind="search", search_site="the web", value=("cheap", "Lisbon."), verbatim=0.9)
    )
    say(live, clock, live._voice_at_source, "Search for cheap flights to Lisbon.", final=True)
    assert desktop.calls == [("open", "https://www.google.com/search?q=cheap+flights+to+Lisbon")]


def test_a_value_that_must_be_rewritten_comes_from_the_writer():
    writer = FakeWriter("www.seznam.cz")
    live, desktop, _, clock, *_ = make_live(
        finished_when("cz", kind="open address", value=("www", "cz."), verbatim=0.05), writer=writer
    )
    say(live, clock, live._voice_at_source, "Open www dot seznam dot cz.", final=True)
    assert writer.asked == [("Open www dot seznam dot cz.", "open address")]
    assert desktop.calls == [("open", "https://www.seznam.cz")]


def test_a_failed_writer_leaves_the_words_to_the_planner():
    live, desktop, screen, clock, *_ = make_live(
        finished_when("cz", kind="open address", verbatim=0.05), writer=FakeWriter(error=RuntimeError("offline"))
    )
    say(live, clock, live._voice_at_source, "Open www dot seznam dot cz.", final=True)
    assert desktop.calls == [] and screen.calls == [("start", "Open www dot seznam dot cz.")]


def test_a_correction_in_the_next_words_undoes_the_last_action_and_runs_the_new_one():
    def script(words, silence):
        if words.startswith("No"):
            return {"finished": 0.95, "correction": 0.9, "kind": "switch window", "window": "Chromium"}
        return {"finished": 0.95, "kind": "switch window", "window": "Foot"}

    live, desktop, _, clock, *_ = make_live(script)
    voice = live._voice_at_source
    say(live, clock, voice, "Switch to the terminal.", final=True)
    say(live, clock, voice, "No, the browser.", segment=1, final=True)
    assert desktop.calls == [("focus", "0xb"), ("focus", "0xa")], "a focus replaced by a focus needs no refocus between"


def test_the_other_one_takes_the_next_window_the_model_found_likely():
    windows = [BROWSER, TERMINAL, make_window("0xc", "foot", "htop", 2)]

    def script(words, silence):
        if words.startswith("No"):
            return {"finished": 0.95, "kind": "other one"}
        return {
            "finished": 0.95, "kind": "switch window", "window": "Foot: ~", "window_confidence": 0.55,
            "window_probabilities": {"Foot: htop": 0.43}, "any_window": 0.9,
        }

    live, desktop, _, clock, *_ = make_live(script, windows=windows)
    voice = live._voice_at_source
    say(live, clock, voice, "Switch to the terminal.", final=True)
    say(live, clock, voice, "No, the other one.", segment=1, final=True)
    assert desktop.calls == [("focus", "0xb"), ("focus", "0xc")], "two terminals together are sure enough"


def test_with_no_other_candidate_the_other_one_is_taken_back_and_the_planner_gets_his_words_with_what_ran():
    """ "Switch to the terminal." … "No, the browser.": the model may hear the other one where only one terminal is."""

    def script(words, silence):
        if words.startswith("No"):
            return {"finished": 0.95, "kind": "other one"}
        return {"finished": 0.95, "kind": "switch window", "window": "Foot: ~", "window_confidence": 0.99, "any_window": 0.9}

    live, desktop, screen, clock, *_ = make_live(script)
    voice = live._voice_at_source
    say(live, clock, voice, "Switch to the terminal.", final=True)
    say(live, clock, voice, "No, the browser.", segment=1, final=True)
    assert desktop.calls == [("focus", "0xb"), ("focus", "0xa")], "taken back to the window in focus before"
    task = "No, the browser. (He said this right after “Switch to the terminal.”, which ran as “Switch to foot: ~” and was taken back.)"
    assert screen.calls[-1] == ("start", task)


def test_a_value_written_right_after_an_action_is_written_with_what_he_said_just_before():
    def script(words, silence):
        if words.startswith("Search"):
            return {"finished": 0.95, "kind": "search", "search_site": "the web", "value": ("weather", "Prague."), "verbatim": 0.9}
        return {"finished": 0.95, "kind": "search", "search_site": "the web", "verbatim": 0.1}

    writer = FakeWriter("weather in Prague for the weekend")
    live, desktop, _, clock, *_ = make_live(script, writer=writer)
    voice = live._voice_at_source
    say(live, clock, voice, "Search for weather in Prague.", final=True)
    say(live, clock, voice, "For the weekend.", segment=1, final=True)
    assert writer.asked == [("For the weekend.", "search")] and writer.before == ["Search for weather in Prague."]
    assert desktop.calls[-1] == ("open", "https://www.google.com/search?q=weather+in+Prague+for+the+weekend")


def test_an_answer_about_older_words_is_not_acted_on():
    pending = []
    live, desktop, _, clock, _, voice, _, _ = make_live(finished_when("terminal", kind="open program", program="Foot"))
    live._spawn = pending.append
    say(live, clock, voice, "Open the terminal.")
    say(live, clock, voice, "Open the terminal and")
    pending.pop(0)()
    live.drain()
    assert desktop.calls == [], "the answer said finished, but for words that have grown since"
    pending.pop(0)()
    live.drain()
    assert desktop.calls == []


def test_screen_work_starts_early_and_its_held_answer_is_used_for_the_same_words():
    def script(words, silence):
        return {"finished": 0.97 if silence >= 0.6 else 0.75, "kind": "screen"}

    live, _, screen, clock, *_ = make_live(script)
    say(live, clock, live._voice_at_source, "Select the second result.", final=True)
    assert screen.calls == [("prepare", "Select the second result.")]
    wait(live, clock, 0.6)
    assert screen.calls == [("prepare", "Select the second result."), ("start", "Select the second result.")]


def test_a_failing_model_is_told_once_and_nothing_runs_without_it():
    live, desktop, screen, clock, _, voice, _, logged = make_live(error=DecisionError("cannot reach the model"))
    say(live, clock, voice, "Open the terminal.", final=True)
    wait(live, clock, 3)
    assert desktop.calls == [] and screen.calls == []
    assert [line for line in logged if line.startswith("wingsuit:")] == [
        "wingsuit: cannot reach the model; nothing runs until it answers"
    ]


def test_every_transcript_and_decision_is_recorded_with_its_probabilities():
    live, _, _, clock, _, voice, recorder, _ = make_live(finished_when("terminal", kind="open program", program="Foot"))
    say(live, clock, voice, "Open the")
    say(live, clock, voice, "Open the terminal.", final=True)
    kinds = [event for event, _ in recorder.events]
    assert kinds[:2] == ["partial", "ask"] and "final" in kinds and "act" in kinds
    decided = [fields for event, fields in recorder.events if event == "decided"]
    assert decided[-1]["answers"]["finished"]["value"] == 0.95 and decided[-1]["plan"] == "act"


def test_an_empty_commit_takes_back_the_partial_words_of_its_stretch():
    """Scribe sometimes sends a partial such as "Hy" and then commits its stretch empty: those words were not said."""
    live, desktop, _, clock, decisions, voice, recorder, _ = make_live(
        finished_when("terminal", kind="open program", program="Foot")
    )
    say(live, clock, voice, "Hy", segment=0)
    say(live, clock, voice, "", segment=0, final=True)
    say(live, clock, voice, "Open the terminal.", segment=1, final=True)
    assert decisions.asked[-1][0] == "Open the terminal."
    assert desktop.calls == [("launch", "foot")]
    assert any(event == "ignore" and "took back" in fields["why"] for event, fields in recorder.events)


def test_the_last_seconds_of_his_voice_go_with_the_words_when_asked_for():
    desktop = FakeDesktop([BROWSER, TERMINAL])
    decisions, clock = FakeDecisions(), Clock()
    live = Live(
        world=make_world(desktop), desktop=desktop, screen=FakeScreenWork(), panel=FakePanel(), decisions=decisions,
        audio=lambda: b"\x01\x00" * 1600, clock=clock, log=lambda text: None, spawn=lambda work: work(),
    )
    live.handle(Heard(text="Open the", final=False, at=clock.now, segment=0))
    live.drain()
    assert decisions.questions and decisions.asked == [("Open the", 0.0)]
    assert decisions.contents[-1][1]["type"] == "audio" and decisions.contents[-1][1]["mime_type"] == "audio/wav"


def test_a_spoken_yes_answers_the_planners_question_and_keeps_it_on_the_panel():
    live, _, screen, clock, decisions, voice, _, _ = make_live(lambda words, silence: {"finished": 0.95, "kind": "yes"})
    screen.asking, screen.question = True, "Send the mail?"
    say(live, clock, voice, "Yes.", final=True)
    assert "yes" in decisions.questions[-1]["kind"]["criteria"]
    assert "asked him “Send the mail?”" in decisions.contents[-1][0]["text"]
    assert screen.calls == [("answer", "yes")]
    assert "" not in live._panel.shown, "the panel's question is not cleared for the new words"


def test_only_committed_words_act_and_nothing_of_them_is_left_over():
    live, desktop, _, clock, decisions, voice, _, _ = make_live(
        lambda words, silence: {
            "finished": 0.95, "kind": "type", "value": ("hello", words.split()[-1]), "verbatim": 0.9
        } if words.startswith("Type") else {}
    )
    say(live, clock, voice, "Type hello word")
    assert desktop.calls == [], "Scribe may still change a draft"
    say(live, clock, voice, "Type hello world.", final=True)
    say(live, clock, voice, "Scroll down", segment=1)
    assert desktop.calls == [("type", "hello world.")]
    assert decisions.asked[-1][0] == "Scroll down", "nothing of the committed words is left over"


def test_a_stop_keeps_the_words_heard_after_it_was_asked():
    pending = []
    script = lambda words, silence: (
        {"stop": 0.97} if words == "Stop" else {"finished": 0.95, "kind": "open program", "program": "Foot"}
    )
    live, desktop, screen, clock, _, voice, _, _ = make_live(script)
    live._spawn = pending.append
    say(live, clock, voice, "Stop")
    say(live, clock, voice, "Stop, open the terminal.")
    pending.pop(0)()
    live.drain()
    assert screen.calls == [("stop", "")]
    pending.pop(0)()
    live.drain()
    assert desktop.calls == [("launch", "foot")], "the words after the stop became a request of their own"


def test_newer_words_win_over_a_value_still_being_written():
    pending = []

    def script(words, silence):
        if words.startswith("Type"):
            return {"finished": 0.95, "kind": "type", "verbatim": 0.1}
        return {"finished": 0.95, "kind": "switch window", "window": "Foot"}

    writer = FakeWriter("Dear Peter")
    live, desktop, _, clock, _, voice, recorder, _ = make_live(script, writer=writer)
    live._spawn = pending.append
    say(live, clock, voice, "Type a greeting for Peter.", final=True)
    pending.pop(0)()
    live.drain()
    say(live, clock, voice, "Switch to the terminal.", segment=1, final=True)
    pending.pop(-1)()
    live.drain()
    pending.pop(0)()
    live.drain()
    assert desktop.calls == [("focus", "0xb")], "the greeting is not typed into the terminal"
    assert any(event == "ignore" and "newer words" in fields["why"] for event, fields in recorder.events)


def test_a_failure_in_one_step_never_stops_the_conductor():
    class Broken(FakeDesktop):
        def launch(self, app_id):
            raise RuntimeError("no such program")

        def windows(self):
            if getattr(self, "fail_windows", False):
                self.fail_windows = False
                raise OSError("Hyprland went away")
            return super().windows()

    desktop = Broken([BROWSER, TERMINAL])
    decisions, recorder = FakeDecisions(finished_when("terminal", "browser", kind="switch window", window="Foot")), FakeRecorder()
    live = Live(
        world=make_world(desktop), desktop=desktop, screen=FakeScreenWork(), panel=FakePanel(), decisions=decisions,
        recorder=recorder, log=lambda text: None, spawn=lambda work: work(),
    )
    live.start()
    desktop.fail_windows = True
    live.hear(Heard(text="Switch to the terminal.", final=True, at=0, segment=0))
    live.hear(Heard(text="Switch to the browser.", final=True, at=0, segment=1))
    deadline = __import__("time").monotonic() + 2
    while ("focus", "0xb") not in desktop.calls and __import__("time").monotonic() < deadline:
        __import__("time").sleep(0.02)
    live.close()
    assert ("focus", "0xb") in desktop.calls
    assert any(event == "note" and "Hyprland went away" in fields["detail"] for event, fields in recorder.events)


class Sound:
    """Smart Turn as a fixed answer, and the moments it was asked from."""

    def __init__(self, p):
        self.p, self.since = p, []

    def probability(self, since):
        self.since.append(since)
        return self.p


def test_drafts_heard_in_a_silence_or_repeating_the_last_commit_are_left_out():
    """In a real session the drafts "Um." and "Ten." came 1.3 and 1.9 s into a silence and joined the request."""
    live, _, _, clock, decisions, voice, recorder, _ = make_live()
    say(live, clock, voice, "In rows, fill out numbers one to 20.", final=True)
    clock.now += 1.0
    live.handle(Heard(text="Um.", final=False, at=clock.now, segment=1))
    say(live, clock, voice, "Fill out numbers one to 20.", segment=1, speaking=True, after=0.0)
    live.handle(Heard(text="In rows, fill out numbers one to 20.", final=False, at=clock.now, segment=2))
    live.drain()
    why = [fields["why"] for event, fields in recorder.events if event == "ignore"]
    assert any("into a silence" in w for w in why) and "a draft that repeats the last commit" in why
    asked = decisions.asked[-1][0]
    assert "Um" not in asked and asked.count("In rows") == 1, "neither draft joined the words"


def test_a_stretch_that_scribe_rewrote_completely_is_heard_as_new_words():
    rewritten = ["Multiply", "everything", "by", "two."]
    assert _after(["Ten."], rewritten) == rewritten
    assert _after(["Open", "the", "terminal."], ["Open", "the", "terminal.", "And", "type"]) == ["And", "type"]


def test_a_filler_starts_nothing_and_later_words_do_not_join_it():
    def script(words, silence):
        if words == "Okay.":
            return {"finished": 0.8, "addressed": 0.2, "relation": "filler", "relation_confidence": 0.9}
        return {"finished": 0.95, "kind": "open program", "program": "Foot"}

    live, desktop, screen, clock, decisions, voice, _, _ = make_live(script)
    say(live, clock, voice, "Okay.", final=True)
    wait(live, clock, 1.0)
    assert desktop.calls == [] and screen.calls == []
    say(live, clock, voice, "Open the terminal.", segment=1, final=True)
    assert decisions.asked[-1][0] == "Open the terminal." and desktop.calls == [("launch", "foot")]


def test_words_said_again_replace_the_garbled_start_and_never_mind_calls_it_off():
    def script(words, silence):
        if words.endswith("one to 20."):
            return {"finished": 0.97, "kind": "screen", "relation": "correct", "relation_confidence": 0.9}
        if words.endswith("never mind."):
            return {"finished": 0.97, "relation": "cancel", "relation_confidence": 0.9}
        return {"finished": 0.1}

    live, _, screen, clock, _, voice, _, _ = make_live(script)
    say(live, clock, voice, "Fallout numbers", final=True)
    say(live, clock, voice, "In rows, fill out numbers one to 20.", segment=1, final=True)
    wait(live, clock, 0.3)
    assert screen.calls[-1] == ("start", "In rows, fill out numbers one to 20.")
    say(live, clock, voice, "Open the", segment=2, final=True)
    say(live, clock, voice, "Oh, never mind.", segment=3, final=True)
    wait(live, clock, 1.0)
    assert [call for call in screen.calls if call[0] == "start"] == [("start", "In rows, fill out numbers one to 20.")]


def test_words_that_go_on_from_screen_work_reach_the_planner_with_what_it_did():
    def script(words, silence):
        relation = "continue" if words.startswith("Multiply") else "new"
        return {"finished": 0.97, "kind": "screen", "relation": relation, "relation_confidence": 0.9}

    live, _, screen, clock, decisions, voice, _, _ = make_live(script)
    say(live, clock, voice, "In rows, fill out numbers one to 20.", final=True)
    live._queue.put(("screen-done", "Filled cells A1 to A20 with the numbers 1 to 20."))
    live.drain()
    say(live, clock, voice, "Multiply everything by two.", segment=1, final=True)
    task = screen.calls[-1][1]
    assert task.startswith("Multiply everything by two. (He said this right after “In rows, fill out numbers one to 20.”")
    assert "it ended: Filled cells A1 to A20 with the numbers 1 to 20" in task
    assert "It ended: Filled cells A1 to A20" in decisions.contents[-1][0]["text"], "the decision model knew it too"


def test_the_sound_of_his_voice_holds_finished_looking_words_and_lets_late_ones_go_sooner():
    finished = lambda level: lambda words, silence: {"finished": level, "kind": "open program", "program": "Foot"}
    holding = replace(THRESHOLDS, turn_hold=0.3)
    live, desktop, _, clock, _, voice, recorder, _ = make_live(finished(0.97), turn=Sound(0.1), thresholds=holding)
    say(live, clock, voice, "Open the terminal.", final=True)
    wait(live, clock, THRESHOLDS.late - 1.0)
    assert desktop.calls == [], "the sound says he goes on"
    wait(live, clock, 1.2)
    assert desktop.calls == [("launch", "foot")], "from `late` on, as before"
    assert any(event == "turn" for event, _ in recorder.events)
    live, desktop, _, clock, _, voice, _, _ = make_live(finished(0.65), turn=Sound(0.9))
    say(live, clock, voice, "Open the terminal.", final=True)
    wait(live, clock, THRESHOLDS.turn_late - THRESHOLDS.quiet - 0.2)
    assert desktop.calls == []
    wait(live, clock, 0.4)
    assert desktop.calls == [("launch", "foot")], "the sound agrees: the late level from `turn_late`, not `late`"


def test_the_state_record_holds_the_pointer_and_selection_from_when_he_began():
    class Desk(FakeDesktop):
        def pointer(self):
            return (100, 100)

        def selection(self):
            return "Hyprland is a dynamic tiling"

    desktop = Desk([make_window("0xa", "chromium", "Wikipedia", 0)])
    live, _, _, clock, decisions, voice, _, _ = make_live(desktop=desktop)
    say(live, clock, voice, "Copy this.", final=True)
    scene = decisions.contents[-1][0]["text"]
    assert "The mouse pointer rests over Chromium: Wikipedia at 100 100." in scene
    assert "Selected now: “Hyprland is a dynamic tiling”." in scene


def test_a_taken_back_address_closes_the_window_of_the_browser_command_not_the_default_browser():
    chromium, foot = make_window("0xa", "chromium", "Wikipedia", 0), make_window("0xb", "foot", "~", 1)

    class Desk(FakeDesktop):
        def web_app(self):
            return APPS.all["foot"]

    live_desktop = Desk([chromium, foot])
    live, *_ = make_live(desktop=live_desktop)
    done = Done(action=Action(kind="url", target="https://x.cz", label="Open x.cz"), at=0.0, focused="", workspace=1, known=frozenset(), segment=-1)
    assert live._close_opened(done) is True
    assert live_desktop.calls == [("close", "0xb")], "only the browser command's program, though the default https program is Chromium"


# --- a real session: corrections after a long task, the cadence of asking, memory, budgets and the screen in use ---


def finish_screen(live, result):
    live._queue.put(("screen-done", result))
    live.drain()


def the_scene(decisions):
    return decisions.contents[-1][0]["text"]


def test_a_correction_seven_seconds_after_a_task_that_ran_for_24_is_still_about_that_task():
    """In a real session "Wait, but I wanted the photograph" came 31 s after the task began, and was dropped."""
    def script(words, silence):
        if words.startswith("Wait"):
            return {"finished": 0.97, "kind": "screen", "relation": "correct", "relation_confidence": 0.9}
        return {"finished": 0.97, "kind": "screen", "kind_confidence": 0.9}

    live, _, screen, clock, decisions, voice, _, _ = make_live(script)
    say(live, clock, voice, "Make a slide with a heart.", final=True)
    assert screen.busy
    clock.now += 24.0
    finish_screen(live, "Added a slide with a pink heart; I could not add a photograph.")
    clock.now += 7.0
    say(live, clock, voice, "Wait, but I wanted the photograph of the lighthouse.", segment=1, final=True)
    scene = the_scene(decisions)
    assert "the assistant started working on: Make a slide with a heart" in scene
    assert "It ended: Added a slide with a pink heart" in scene
    assert "correct" in decisions.questions[-1]["relation"]["criteria"], "so the model may call it a correction"
    assert screen.calls[-1][0] == "start" and screen.calls[-1][1].startswith("Wait, but I wanted the photograph of the lighthouse.")


def test_while_the_planner_still_works_what_it_does_stays_something_he_may_correct():
    live, _, _, clock, decisions, voice, _, _ = make_live(lambda words, silence: {"finished": 0.97, "kind": "screen"})
    say(live, clock, voice, "Make it pretty.", final=True)
    clock.now += 90.0
    say(live, clock, voice, "And add a title.", segment=1, final=True)
    assert "started working on: Make it pretty." in the_scene(decisions)


def test_words_that_were_left_alone_stay_in_the_memory_for_what_he_says_next():
    """"You should paste it into Impress." was dropped as a filler; it still tells what the next request means."""
    def script(words, silence):
        if words.startswith("You should"):
            return {"finished": 0.9, "addressed": 0.3, "relation": "filler", "relation_confidence": 0.8}
        return {"finished": 0.97, "kind": "screen"}

    live, _, screen, clock, decisions, voice, recorder, _ = make_live(script)
    say(live, clock, voice, "You should paste it into Impress.", final=True)
    assert screen.calls == [] and any(event == "ignore" for event, _ in recorder.events)
    say(live, clock, voice, "Paste the picture.", segment=1, final=True)
    assert "he said in passing: “You should paste it into Impress.”" in the_scene(decisions)


def test_a_filler_of_two_words_is_not_kept_in_the_memory():
    live, _, _, clock, decisions, voice, _, _ = make_live(
        lambda words, silence: {"finished": 0.9, "addressed": 0.3, "relation": "filler", "relation_confidence": 0.8}
        if words == "Mm-hmm." else {"finished": 0.97, "kind": "screen"}
    )
    say(live, clock, voice, "Mm-hmm.", final=True)
    say(live, clock, voice, "Draw a flower.", segment=1, final=True)
    assert "Mm-hmm" not in the_scene(decisions)


def test_what_he_asked_and_what_came_of_it_goes_to_the_model_and_to_the_planner_newest_first():
    live, _, screen, clock, decisions, voice, _, _ = make_live(lambda words, silence: {"finished": 0.97, "kind": "screen"})
    say(live, clock, voice, "Draw a small picture of a house.", final=True)
    clock.now += 5
    finish_screen(live, "Drew a small house: a rectangle body, triangle roof and a door.")
    say(live, clock, voice, "Draw a complex picture of a flower.", segment=1, final=True)
    clock.now += 5
    finish_screen(live, "Drew a flower with petals, center, stem and leaves.")
    say(live, clock, voice, "Now make it bigger.", segment=2, final=True)
    memory = the_scene(decisions).split("newest first")[1]
    assert memory.index("Draw a complex picture of a flower.") < memory.index("Draw a small picture of a house.")
    assert "→ Drew a flower with petals" in memory
    assert "“it” is the flower" in screen.calls[-1][1], "it is resolved for the planner, in code"
    assert live.memory.render(2000).splitlines()[0].startswith("- ") and "make it bigger" in live.memory.render(2000)


def test_the_other_slide_and_like_before_reach_the_planner_resolved():
    live, _, screen, clock, _, voice, _, _ = make_live(lambda words, silence: {"finished": 0.97, "kind": "screen"})
    for number, (words, result) in enumerate(
        [("Add a slide.", "Added a new slide 2."), ("Paste the picture.", "Pasted the lighthouse picture onto slide 3.")]
    ):
        say(live, clock, voice, words, segment=number, final=True)
        clock.now += 5
        finish_screen(live, result)
    say(live, clock, voice, "Go to the other slide.", segment=2, final=True)
    assert "“the other slide” is slide 2; slide 3 is the one worked on last" in screen.calls[-1][1]
    finish_screen(live, "Went to slide 2.")
    say(live, clock, voice, "Paste the picture again.", segment=3, final=True)
    assert "earlier request “Paste the picture.”" in screen.calls[-1][1]


def test_an_open_ended_request_gets_a_short_budget_and_is_told_to_finish_with_what_it_changed():
    def script(words, silence):
        return {"finished": 0.97, "kind": "screen", "open_ended": 0.9 if "pretty" in words else 0.05}

    live, _, screen, clock, _, voice, _, _ = make_live(script)
    say(live, clock, voice, "Now make it pretty.", final=True)
    task = screen.calls[-1][1]
    assert task.startswith("Now make it pretty.") and "no clear end" in task and "within 6 looks" in task
    assert screen.looks == 6
    finish_screen(live, "Colored the petals pink and the leaves green.")
    say(live, clock, voice, "Draw a heart.", segment=1, final=True)
    assert screen.looks is None and "no clear end" not in screen.calls[-1][1], "a clear request keeps the full budget"


def test_while_he_dictates_on_the_asks_come_further_apart_as_each_answer_finds_him_midsentence():
    live, _, _, clock, decisions, voice, _, _ = make_live(lambda words, silence: {"finished": 0.02})
    text = ""
    at = []
    for number in range(50):
        text = f"{text} word{number}".strip()
        before = len(decisions.asked)
        say(live, clock, voice, text, speaking=True, after=0.2)
        if len(decisions.asked) > before:
            at.append(clock.now)
    gaps = [b - a for a, b in pairwise(at)]
    assert len(decisions.asked) <= 8, "ten seconds of dictation: it was 10 requests at one a second"
    assert gaps[0] < gaps[-1] <= 3.4 and all(b >= a - 0.25 for a, b in pairwise(gaps)), gaps


def test_a_draft_that_changes_while_an_answer_is_on_its_way_is_not_asked_about_at_once():
    live, _, _, clock, decisions, voice, _, _ = make_live(lambda words, silence: {"finished": 0.3})
    say(live, clock, voice, "Open the terminal and")
    asked = len(decisions.asked)
    clock.now += 0.1
    live.handle(Heard(text="Open the terminal and type", final=False, at=clock.now, segment=0))
    live.drain()
    assert len(decisions.asked) == asked, "0.1 s after the last request, in a silence"
    wait(live, clock, 0.3)
    assert len(decisions.asked) == asked + 1


class Screened(FakeDesktop):
    """A desktop whose working screen shows workspace 1; a window on workspace 2 is on another screen."""

    def on_screen(self, windows):
        return [window for window in windows if window.workspace == 1]

    def pointer(self):
        return (100, 100)


def test_the_pointer_and_the_focus_name_only_what_is_on_the_working_screen():
    """In a real session the pointer was "over the mail window" in 12 of 16 requests; that window was on another workspace."""
    elsewhere = replace(make_window("0xc", "mail", "Inbox", 0), workspace=2)
    here = replace(make_window("0xa", "chromium", "Wikipedia", 1), workspace=1)
    live, _, _, clock, decisions, voice, _, _ = make_live(desktop=Screened([elsewhere, here]))
    say(live, clock, voice, "Open the terminal", speaking=True)
    scene = the_scene(decisions)
    assert "The window in focus: mail: Inbox (on another workspace or screen)." in scene
    assert "The mouse pointer rests over Chromium: Wikipedia at 100 100." in scene


def test_words_the_model_finds_near_to_finished_are_asked_about_every_third_of_a_second_so_that_acting_is_not_slower():
    """The answer that crosses the level acts, so words the model finds near to finished are not asked about sparsely."""
    live, _, _, clock, decisions, voice, _, _ = make_live(lambda words, silence: {"finished": min(0.9, 0.8 + 0.1 * silence)})
    say(live, clock, voice, "Open the terminal and")
    wait(live, clock, 1.5)
    silences = [silence for _, silence in decisions.asked]
    gaps = [b - a for a, b in pairwise(silences)]
    assert len(gaps) >= 3 and all(0.29 <= gap <= 0.41 for gap in gaps), gaps


def test_a_preference_said_in_passing_is_kept_even_when_it_asks_for_nothing():
    def script(words, silence):
        if words.startswith("I like"):
            return {"finished": 0.95, "addressed": 0.1, "remember": 0.9, "relation": "new", "relation_confidence": 0.9}
        return {"finished": 0.97, "kind": "screen"}

    live, _, screen, clock, decisions, voice, _, _ = make_live(script)
    say(live, clock, voice, "I like my flowers pink, always.", final=True)
    assert screen.calls == [], "nothing is asked for"
    say(live, clock, voice, "Draw a flower.", segment=1, final=True)
    assert "he said in passing: “I like my flowers pink, always.”" in the_scene(decisions)
    assert "he said in passing" in live.memory.render(900), "and the planner reads it as well"


IMPRESS = make_window("0xc", "libreoffice-impress", "Deck", 0)


def test_new_slide_presses_the_keys_of_the_program_in_focus_and_never_starts_the_planner():
    live, desktop, screen, clock, decisions, voice, _, _ = make_live(
        finished_when("slide", kind="shortcut", shortcut="new slide"), windows=[IMPRESS, BROWSER]
    )
    say(live, clock, voice, "New slide.", final=True)
    wait(live, clock, 0.2)
    assert desktop.calls == [("key", "ctrl+m")]
    assert screen.calls == [], "no screen work for a key"
    assert "shortcut" in decisions.questions[-1] and "new slide" in decisions.questions[-1]["shortcut"]["criteria"]


def test_a_shortcut_the_model_is_not_sure_of_goes_to_the_planner_and_presses_nothing():
    live, desktop, screen, clock, _, voice, _, _ = make_live(
        finished_when("slide", kind="shortcut", shortcut="new slide", shortcut_confidence=0.55), windows=[IMPRESS, BROWSER]
    )
    say(live, clock, voice, "New slide.", final=True)
    wait(live, clock, 0.2)
    assert desktop.calls == [] and screen.calls[-1] == ("start", "New slide.")


def test_herdr_is_driven_by_its_own_command_not_by_keys():
    herdr = make_window("0xd", "herdr-app", "Herdr", 0)
    live, desktop, *_, clock, _, voice, _, _ = make_live(
        finished_when("tab", kind="shortcut", shortcut="new tab"), windows=[herdr]
    )
    live._world = replace(live._world, shortcuts=load_shortcuts(which=lambda program: f"/usr/bin/{program}"))
    say(live, clock, voice, "New tab.", final=True)
    wait(live, clock, 0.2)
    assert desktop.calls == [("run", "herdr-app do tab.new")]


def test_keys_are_not_pressed_when_the_focus_moved_since_the_question():
    live, desktop, screen, clock, _, voice, _, _ = make_live(
        finished_when("slide", kind="shortcut", shortcut="new slide"), windows=[IMPRESS, BROWSER]
    )
    original = desktop.windows
    desktop.windows = lambda: [replace(w, focus_order=1 - w.focus_order) for w in original()]
    say(live, clock, voice, "New slide.", final=True)
    wait(live, clock, 0.2)
    assert desktop.calls == [] and screen.calls[-1] == ("start", "New slide.")
