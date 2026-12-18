"""The session memory keeps what he asked and what came of it, newest first and short, and resolves what refers back."""

from fakes_live import Clock

from wingsuit.memory import CORRECTED, Memory, things


def test_the_things_a_result_names_are_the_ones_it_made_or_found():
    """The sentences are the planner's own reports from a real session."""
    assert things("Drew a flower with petals, center, stem and leaves.") == ("flower",)
    assert things("Drew a small house: a rectangle body, triangle roof and a door.") == ("house",)
    assert things("Created a new presentation from the Beehive template.") == ("presentation", "the Beehive template")
    assert things("Selected the Beehive template.") == ("Beehive template",)
    assert things("Pasted the lighthouse picture from the clipboard onto slide 3.") == ("lighthouse picture", "slide 3")
    assert things('Added a new slide titled "Our Favorite Things" with Fido; I could not add a photograph.') == (
        "slide “Our Favorite Things”",
    )
    assert things("Added a new slide.") == ("slide",)
    assert things("The lighthouse photo is copied to the clipboard; you took over before I could paste it.") == ("lighthouse photo",)
    assert things("") == ()


def make(clock=None):
    clock = clock or Clock()
    return Memory(clock=clock), clock


def ask(memory, clock, words, result, *, after=10.0, kind="asked"):
    entry = memory.begin(words, kind)
    clock.now += after
    memory.finish(entry, result)
    return entry


def test_it_is_the_thing_the_newest_request_made():
    memory, clock = make()
    ask(memory, clock, "Draw a small picture of a house.", "Drew a small house: a rectangle body, triangle roof and a door.")
    ask(memory, clock, "Draw a complex picture of a flower.", "Drew a flower with petals, center, stem and leaves.")
    note = memory.refer("Now make it bigger.")
    assert "“it” is the flower" in note and "Draw a complex picture of a flower." in note


def test_it_inside_a_request_that_names_what_it_means_is_left_alone():
    """"Find a photograph of a lighthouse and paste it here": the it is the photograph, not what ran last."""
    memory, clock = make()
    ask(memory, clock, "Draw a complex picture of a flower.", "Drew a flower with petals, center, stem and leaves.")
    assert memory.refer("Find a photograph of a lighthouse and paste it here.") == ""
    assert "“it” is the flower" in memory.refer("Paste it into Impress.")


def test_its_and_the_it_of_a_contraction_are_not_pointers_and_a_result_that_made_nothing_gives_no_thing():
    memory, clock = make()
    ask(memory, clock, "Paste the picture of the lighthouse into Impress.", "stopped for newer words")
    assert memory.refer("It's under the clipboard.") == "" and memory.refer("Put it there.") == ""
    ask(memory, clock, "Draw a flower.", "Drew a flower on slide 2.")
    assert memory.refer("It's under the clipboard.") == "", "the it of it's is not a pointer"


def test_the_other_slide_is_the_slide_that_is_not_the_one_worked_on_last():
    memory, clock = make()
    ask(memory, clock, "Add a new slide.", "Added a new slide 2.")
    ask(memory, clock, "Paste the picture.", "Pasted the lighthouse picture onto slide 3.")
    note = memory.refer("Go to the other slide and make it pink.")
    assert "“the other slide” is slide 2" in note and "slide 3 is the one worked on last" in note


def test_the_other_slide_with_only_one_slide_known_is_not_that_one():
    memory, clock = make()
    ask(memory, clock, "Paste the picture.", "Pasted the lighthouse picture onto slide 3.")
    assert "is not slide 3" in memory.refer("Show me the other slide.")


def test_like_before_is_the_earlier_request_with_the_most_words_in_common():
    memory, clock = make()
    ask(memory, clock, "Draw a small picture of a house.", "Drew a small house: a rectangle body, triangle roof and a door.")
    ask(memory, clock, "Draw a complex picture of a flower.", "Drew a flower with petals, center, stem and leaves.")
    ask(memory, clock, "Add a new slide.", "Added a new slide.")
    note = memory.refer("Draw a tree like before.")
    assert "earlier request “Draw a small picture of a house.”" not in note, "a tree is drawn like the flower: the same verb alone ties"
    note = memory.refer("Draw a house like before.")
    assert "earlier request “Draw a small picture of a house.”" in note and "triangle roof" in note


def test_again_points_at_the_same_earlier_request():
    memory, clock = make()
    ask(memory, clock, "Paste the lighthouse picture into Impress.", "I could not see Impress.")
    ask(memory, clock, "Add a new slide.", "Added a new slide.")
    assert "Paste the lighthouse picture into Impress." in memory.refer("Paste the lighthouse again.")


def test_words_that_refer_to_nothing_get_no_note():
    memory, clock = make()
    ask(memory, clock, "Add a new slide.", "Added a new slide.")
    assert memory.refer("Open the terminal.") == ""
    assert Memory(clock=clock).refer("make it bigger") == "", "nothing was done yet, so nothing is pointed at"


def test_the_list_is_newest_first_and_says_how_long_ago():
    memory, clock = make()
    ask(memory, clock, "Draw a small picture of a house.", "Drew a small house.", after=5)
    clock.now += 100
    memory.begin("Draw a flower.")
    lines = memory.render(2000).splitlines()
    assert lines[0] == "- just now, he asked: “Draw a flower.” (still being done)"
    assert lines[1].startswith("- 2 min ago, he asked: “Draw a small picture of a house.” → Drew a small house")


def test_a_correction_and_a_remark_in_passing_stay_in_the_list():
    memory, clock = make()
    ask(memory, clock, "Find a photograph.", "Could not find one.")
    memory.note("I like pink flowers.")
    ask(memory, clock, "Wait, but I wanted the photograph of the lighthouse.", "Searched for it.", kind=CORRECTED)
    text = memory.render(2000)
    assert "he corrected: “Wait, but I wanted the photograph of the lighthouse.”" in text
    assert "he said in passing: “I like pink flowers.”" in text


def test_the_list_never_passes_its_size_and_the_oldest_go_first():
    memory, clock = make()
    for number in range(30):
        ask(memory, clock, f"Request number {number} with some more words in it to take room.", "Done it and said so at length.")
    text = memory.render(400)
    assert len(text) <= 400
    assert "number 29" in text.splitlines()[0] and "number 0 " not in text
    assert len(memory.entries) == 12, "only the last twelve are kept"
    assert len(memory.render(60)) <= 60, "even the newest line is cut to the limit"


def test_the_same_remark_twice_in_a_row_is_kept_once():
    memory, _ = make()
    memory.note("I like pink.")
    memory.note("I like pink.")
    assert len(memory.entries) == 1
