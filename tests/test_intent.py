"""One request asks everything within the API's limits, and plain code resolves only what the model chose."""

import re

from fakes_live import APPS, FakeDecisions, make_window

from wingsuit.catalogue import FileIndex
from wingsuit.intent import NONE, Situation, Words, World, ask, complete, decide

WINDOWS = [make_window("0xa", "chromium", "Wikipedia", 0), make_window("0xb", "foot", "~", 1)]
WORLD = World(apps=APPS, windows=lambda: WINDOWS)


NOTHING_RAN = Situation()


def answer(words, said, *, world=WORLD, situation=NOTHING_RAN, silence=0.5):
    question = ask(Words(pieces=((0, words),), silence=silence), situation, world)
    decided = FakeDecisions(lambda w, s: said).decide(question.content, question.questions)
    return question, decide(question, decided, world)


def test_every_question_and_option_keeps_to_the_apis_limits():
    words = " ".join(f"word{n}" for n in range(300))
    question = ask(Words(pieces=((0, words),)), Situation(last="x", last_words="y", question="Send it?"), WORLD)
    for key, asked in question.questions.items():
        assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", key)
        if asked["type"] == "choice":
            options = asked["criteria"]
            assert 2 <= len(options) <= 255
            assert all(0 < len(o) <= 128 and o == o.strip() and o.isprintable() for o in options)
            assert all(isinstance(note, str) for note in options.values())
    assert "word299" in question.questions["value_last"]["criteria"].__repr__(), "a long dictation keeps its end"


def test_the_shared_input_holds_his_words_with_pauses_the_silence_and_what_ran():
    words = Words(pieces=((0, "Write dear Peter,"), (1.4, "I will be late")), silence=0.8)
    situation = Situation(last="typed hello", last_words="type hello", last_ago=4)
    text = ask(words, situation, WORLD).content[0]["text"]
    assert "“Write dear Peter, [pause 1.4 s] I will be late”" in text
    assert "silent for 0.8 s" in text and "typed hello 4 s ago" in text
    assert "The window in focus: Chromium: Wikipedia." in text


def test_two_windows_of_the_named_program_together_are_sure_enough():
    windows = [*WINDOWS, make_window("0xc", "foot", "htop", 2)]
    world = World(apps=APPS, windows=lambda: windows)
    said = {
        "finished": 0.97, "kind": "switch window", "window": "Foot: ~", "window_confidence": 0.45,
        "window_probabilities": {"Foot: htop": 0.4}, "any_window": 0.9,
    }
    _, plan = answer("Switch to the terminal.", said, world=world)
    assert plan.step == "act" and plan.action.target == "0xb"
    assert [target for _, target, _ in plan.action.alternatives][:1] == ["0xc"]
    _, plan = answer("Switch to the htop one.", said | {"any_window": 0.1}, world=world)
    assert plan.step == "screen", "one particular window, and the model is not sure which"


def test_an_unsure_target_goes_to_the_planner():
    said = {"finished": 0.97, "kind": "open program", "program": "Calculator", "program_confidence": 0.3}
    _, plan = answer("Open the thing.", said)
    assert plan.step == "screen" and "unsure which program" in plan.why


def test_nothing_that_fits_goes_to_the_planner():
    _, plan = answer("Open the music player.", {"finished": 0.97, "kind": "open program", "program": NONE})
    assert plan.step == "screen"


def test_a_web_address_is_resolved_and_one_that_is_not_goes_to_the_planner():
    said = {"finished": 0.97, "kind": "open address", "value": ("github.com", "github.com."), "verbatim": 0.9}
    _, plan = answer("Open github.com.", said)
    assert plan.action.target == "https://github.com"
    question, plan = answer("Open the dot thing.", {"finished": 0.97, "kind": "open address", "verbatim": 0.1})
    assert plan.step == "write"
    assert complete(plan, "not an address", question, WORLD).step == "screen"


def test_a_file_is_found_by_the_words_the_model_points_at(tmp_path):
    (tmp_path / "faktura.pdf").write_text("x")
    index = FileIndex(roots=[tmp_path])
    index.start()
    index.ready.wait(5)
    world = World(apps=APPS, windows=lambda: WINDOWS, files=index)
    said = {"finished": 0.97, "kind": "open file", "value": ("faktura", "faktura"), "verbatim": 0.9}
    _, plan = answer("Open the file faktura.", said, world=world)
    assert plan.step == "act" and plan.action.target == str(tmp_path / "faktura.pdf")


def test_after_an_action_he_may_take_it_back_or_ask_for_the_other_one():
    situation = Situation(last="brought a window to the front: Switch to Foot: ~", last_words="terminal", last_ago=2)
    question, plan = answer("No, the other one.", {"finished": 0.97, "kind": "other one"}, situation=situation)
    assert "other one" in question.questions["kind"]["criteria"]
    assert {"continue", "correct", "cancel", "filler"} <= set(question.questions["relation"]["criteria"])
    assert plan.step == "other"
    _, plan = answer("Hello.", {"finished": 0.97, "kind": "type", "verbatim": 0.9, "value": ("Hello.", "Hello.")})
    assert plan.action.kind == "type" and plan.action.target == "Hello."


def test_a_long_dictation_whose_start_the_model_could_not_see_goes_to_the_writer():
    words = " ".join(f"word{n}" for n in range(300))
    said = {"finished": 0.97, "kind": "type", "verbatim": 0.95, "value": ("47 word46", "word299")}
    question, plan = answer(words, said)
    assert min(question.positions.values()) == 46
    assert plan.step == "write" and "before the words the model was shown" in plan.why


def test_the_sound_of_his_voice_holds_a_request_back_or_lets_a_late_one_go_sooner():
    from dataclasses import replace

    from wingsuit.intent import THRESHOLDS, has_finished

    T = replace(THRESHOLDS, turn_hold=0.3)
    assert has_finished(0.95, 0.5, None, T), "without the sound, Gemini's level as before"
    assert not has_finished(0.97, 1.0, 0.1, T), "the sound says he goes on: nothing before `late`"
    assert has_finished(0.65, T.late, 0.1, T), "from `late` on, the late level as before"
    assert not has_finished(0.65, T.turn_late - 0.1, 0.9, T)
    assert has_finished(0.65, T.turn_late, 0.9, T), "the sound agrees: the late level from `turn_late`"
    assert not has_finished(0.65, T.turn_late, T.turn_done - 0.01, T)


def test_his_newest_words_may_be_a_filler_a_restart_or_a_call_off():
    from dataclasses import replace

    from wingsuit.intent import THRESHOLDS

    filler = {"finished": 0.7, "addressed": 0.2, "relation": "filler", "relation_confidence": 0.9}
    _, plan = answer("Okay.", filler)
    assert plan.step == "drop", "a filler starts nothing, even when he does not sound finished enough to act"
    question = ask(Words(pieces=((0, "Okay."),), silence=0.5), NOTHING_RAN, WORLD)
    decided = FakeDecisions(lambda w, s: filler).decide(question.content, question.questions)
    holding = replace(THRESHOLDS, turn_hold=0.3)
    assert decide(question, decided, WORLD, holding, turn=0.1).step == "wait", "unless the sound says he goes on"
    words = Words(pieces=((0, "Fill out numbers"), (1.4, "In rows, fill out numbers one to 20.")), silence=0.6)
    question = ask(words, NOTHING_RAN, WORLD)
    assert "“In rows, fill out numbers one to 20.”" in question.questions["relation"]["instructions"]
    assert "His newest" not in question.content[0]["text"], "the shared scene leaves the newest words unmarked"
    decided = FakeDecisions(lambda w, s: {**filler, "finished": 0.97}).decide(question.content, question.questions)
    assert decide(question, decided, WORLD).step == "ignore", "after other words a filler stays with them"
    for relation, step in (("correct", "restart"), ("cancel", "cancel"), ("continue", "screen")):
        said = {"finished": 0.97, "kind": "screen", "relation": relation, "relation_confidence": 0.9}
        decided = FakeDecisions(lambda w, s, said=said: said).decide(question.content, question.questions)
        assert decide(question, decided, WORLD).step == step


def test_after_an_action_the_next_words_may_go_on_from_it_or_correct_it():
    situation = Situation(
        last="started working on: In rows, fill out numbers one to 20.", last_words="In rows, fill out numbers one to 20.",
        last_ago=6, result="Filled cells A1 to A20 with the numbers 1 to 20.", options=("Open Foot", "Open Papers"),
        focused="LibreOffice Calc: Untitled 1", pointer="LibreOffice Calc: Untitled 1 at 300 400", selection="1",
    )
    said = {"finished": 0.97, "kind": "screen", "relation": "continue", "relation_confidence": 0.9}
    question, plan = answer("Multiply everything by two.", said, situation=situation)
    scene = question.content[0]["text"]
    for told in ("It ended: Filled cells A1 to A20 with the numbers 1 to 20.", "Its other choices for that were: Open Foot",
                 "The window in focus: LibreOffice Calc", "pointer rests over LibreOffice Calc", "Selected now: “1”"):
        assert told in scene
    assert plan.step == "screen" and plan.follow and not plan.correction
    _, plan = answer("No, the browser.", {**said, "kind": "screen", "relation": "correct"}, situation=situation)
    assert plan.correction and not plan.follow
