"""The cheapest, the first, the largest and counts are chosen in code from a listing, and what ran is compared with it."""

import time
from types import SimpleNamespace

import pytest

from wingsuit import state
from wingsuit.driver import Driver
from wingsuit.ranking import Candidate, Listing, Rule, decide, find_rule, note_for, parse, verify

CABLES = [
    "ITEM K1236 | 279 | 6",
    "ITEM K1292 | 249 | 19",
    "ITEM K1432 | 319 | 33",
    "ITEM K1502 | 199 | 44",
    "COVERAGE: complete",
]


@pytest.mark.parametrize(
    ("task", "pick", "word"),
    [
        ("put two of the cheapest braided USB-C to USB-C cable in the cart", "smallest", "cheapest"),
        ("buy the first direct train that leaves after 14:00", "smallest", "first"),
        ("open the largest file in Downloads", "largest", "largest"),
        ("pick the most expensive plan", "largest", "most expensive"),
        ("book the last free table", "largest", "last"),
        ("how many invoices are overdue?", "count", "how many"),
        ("Kolik faktur je po splatnosti?", "count", "Kolik"),
        ("vyber nejlevnější kabel", "smallest", "nejlevnější"),
        ("what is the cheapest and the largest one?", "smallest", "cheapest"),
    ],
)
def test_a_task_that_picks_by_an_order_or_counts_has_a_rule(task, pick, word):
    assert find_rule(task) == Rule(pick=pick, word=word)


@pytest.mark.parametrize(
    "task", ["fill in the first name Jana and the last name Malá", "book a table for Jana", "open the browser"]
)
def test_other_tasks_have_none(task):
    assert find_rule(task) is None


def test_the_listing_is_read_from_the_models_lines_whatever_marks_surround_them():
    listing = parse(["**ITEM K1502 | 199 | 44**", "- ITEM k1236 | 279,5 | 6", "I looked", "coverage: Partial", "CHOSEN: `k1236`, none"])
    assert listing.candidates == [Candidate("K1502", 199.0, 44), Candidate("K1236", 279.5, 6)]
    assert not listing.complete and listing.chosen == ["K1236"]
    assert parse(["COVERAGE: complete", "CHOSEN: none"]) == Listing(complete=True)


def test_the_cheapest_is_chosen_in_code_and_the_run_is_compared_with_it():
    rule = find_rule("the cheapest cable")
    right = decide(rule, parse([*CABLES, "CHOSEN: K1502"]), "ordered K1502")
    wrong = decide(rule, parse([*CABLES, "CHOSEN: K1236"]), "ordered K1236")
    assert right == (True, "the cheapest of 4 fitting rows is K1502 (199), as chosen")
    assert wrong == (False, "the cheapest of 4 fitting rows is K1502 (199), but the screens show K1236")


def test_a_tie_accepts_any_of_the_tied_rows_and_the_largest_takes_the_highest_value():
    rows = ["ITEM A | 5 | 1", "ITEM B | 9 | 2", "ITEM C | 9 | 3", "COVERAGE: complete"]
    assert decide(find_rule("the largest"), parse([*rows, "CHOSEN: C"]), "")[0] is True
    assert decide(find_rule("the largest"), parse([*rows, "CHOSEN: A"]), "")[0] is False
    assert decide(find_rule("the cheapest"), parse([*rows, "CHOSEN: A"]), "")[0] is True


def test_the_first_and_the_last_in_a_list_go_by_the_place_not_the_value():
    rows = ["ITEM EC 175 | 900 | 3", "ITEM RJ 1001 | 700 | 1", "ITEM IC 2 | 800 | 2", "COVERAGE: complete"]
    assert decide(find_rule("the first train"), parse([*rows, "CHOSEN: RJ 1001"]), "")[0] is True
    assert decide(find_rule("the last train"), parse([*rows, "CHOSEN: EC 175"]), "")[0] is True
    assert decide(find_rule("the first train"), parse([*rows, "CHOSEN: EC 175"]), "")[0] is False


def test_a_list_that_was_not_seen_whole_cannot_confirm_anything():
    ok, note = decide(find_rule("the cheapest"), parse(["ITEM K1236 | 279 | 6", "COVERAGE: partial", "CHOSEN: K1236"]), "")
    assert not ok and "do not show the whole list" in note and "cheapest cannot be confirmed" in note


@pytest.mark.parametrize(
    "answer", [["COVERAGE: complete", "CHOSEN: K1"], [*CABLES], ["ITEM A | 1 | 1", "COVERAGE: complete", "CHOSEN: none"]]
)
def test_what_the_pictures_leave_open_is_left_to_the_ordinary_check(answer):
    assert decide(find_rule("the cheapest"), parse(answer), "") is None


def test_a_count_is_compared_with_the_agents_number():
    rows = ["ITEM A | 0 | 1", "ITEM B | 0 | 2", "ITEM B | 0 | 2", "ITEM C | 0 | 3", "COVERAGE: complete"]
    rule = find_rule("how many are overdue")
    assert decide(rule, parse(rows), "There are 3 overdue invoices") == (True, "counted 3 fitting rows, as the agent says")
    assert decide(rule, parse(rows), "5 are overdue") == (False, "the list shows 3 fitting rows, but the agent says 5")
    assert decide(rule, parse(rows), "none") is None


class Lister:
    def __init__(self, *answer: str) -> None:
        self.answer, self.asked = list(answer), []

    def lines(self, text, *jpegs):
        self.asked.append((text, jpegs))
        yield from self.answer


def picture(name: bytes):
    return SimpleNamespace(jpeg=lambda: name)


def test_verify_asks_for_a_listing_and_decides_in_code():
    lister = Lister(*CABLES, "CHOSEN: K1502")
    verdict, said = verify(
        lister, find_rule("the cheapest"), task="the cheapest cable", claim="done",
        pictures=[picture(b"list 1"), picture(b"list 2"), picture(b"cart"), picture(b"final")], listed=2,
    )
    assert verdict.ok and verdict.note.startswith("verified: the cheapest of 4")
    assert said.startswith("listed 4 candidates, the whole list, chosen K1502")
    text, jpegs = lister.asked[0]
    assert jpegs == (b"list 1", b"list 2", b"cart", b"final")
    assert "2 screen(s) of the list, then 1 page(s) the agent left, then the screen now" in text


class Judge:
    def __init__(self, answer: str = "yes") -> None:
        self.answer, self.asked = answer, []

    def lines(self, text, *jpegs):
        self.asked.append(text)
        yield self.answer


class Brain:
    def __init__(self, *turns: list[str]) -> None:
        self.turns, self.sent = list(turns), []

    def lines(self, text, *jpegs):
        self.sent.append(text)
        yield from self.turns.pop(0)

    def interrupt(self) -> None:
        pass


class Screen:
    """A screen whose scans show two pictures and whose steps all work."""

    size = (100, 100)

    def frame(self):
        return picture(b"final")

    def window(self) -> str:
        return ""

    def replaced(self, since):
        return [picture(b"cart")]

    def catch_up(self, cancel=None, *, expecting=False) -> None:
        pass

    def flow(self, step, seen, cancel=None):
        scanned = (picture(b"list 1"), picture(b"list 2")) if str(step).startswith("scan") else ()
        return SimpleNamespace(ok=True, changed=True, note="", ms=0.0, waited_ms=0.0, read_ms=0.0, pictures=scanned)


def parse_step(line: str) -> str:
    return line


TASK = "In the shop, put two of the cheapest 2 m braided cable in the cart and order it."


def test_a_run_that_never_saw_the_whole_list_fails_the_check_without_asking_the_pictures_judge():
    lister = Lister("ITEM K1236 | 279 | 6", "COVERAGE: partial", "CHOSEN: K1236")
    judge, brain = Judge(), Brain(["click 10 10", "done ordered K1236"], ["done nothing to fix"])
    report = Driver(Screen(), parse_step, brain).run(TASK, judge=judge, lister=lister)
    assert report.verified is False and "cheapest cannot be confirmed" in report.check
    assert judge.asked == [], "the pictures' judge was never asked: the code had refused already"
    assert "picks by a rule (cheapest)" in brain.sent[0], "the planner hears that every candidate must be seen"


def test_a_run_that_scanned_is_checked_against_the_choice_made_in_code_and_then_by_the_pictures():
    lister = Lister(*CABLES, "CHOSEN: K1502")
    judge = Judge("yes")
    report = Driver(Screen(), parse_step, Brain(["scan 10 10"], ["click 10 10", "done ordered K1502"])).run(
        TASK, judge=judge, lister=lister
    )
    assert report.verified is True and report.check.startswith("verified: the cheapest of 4 fitting rows is K1502")
    assert lister.asked[0][1] == (b"list 1", b"list 2", b"cart", b"final") and len(judge.asked) == 1


def test_a_wrong_choice_after_a_scan_is_found_by_the_code_not_the_judge():
    lister = Lister(*CABLES, "CHOSEN: K1236")
    judge = Judge("yes")
    brain = Brain(["scan 10 10"], ["click 10 10", "done ordered K1236"], ["done nothing to fix"])
    report = Driver(Screen(), parse_step, brain).run(TASK, judge=judge, lister=lister)
    assert report.verified is False and "is K1502 (199), but the screens show K1236" in report.check
    assert judge.asked == []


def test_a_task_that_does_not_pick_is_not_listed():
    lister, judge = Lister(), Judge("yes")
    report = Driver(Screen(), parse_step, Brain(["done ok"])).run("book a table for Jana", judge=judge, lister=lister)
    assert report.verified is True and lister.asked == []


def test_without_a_lister_the_planner_is_not_told_about_a_check_that_lists():
    brain = Brain(["done ok"])
    Driver(Screen(), parse_step, brain).run(TASK, judge=Judge("yes"))
    assert "rule" not in brain.sent[0] and note_for(find_rule(TASK)).startswith("This task picks by a rule (cheapest)")


class Reading:
    """A picture Tesseract reads, with the words it would find."""

    def __init__(self, words: str) -> None:
        self.words = words

    def jpeg(self) -> bytes:
        return b"x"

    def image(self) -> str:
        return self.words


@pytest.fixture
def ocr(monkeypatch):
    monkeypatch.setattr(
        state.labels, "read", lambda image: [SimpleNamespace(text=word, box=(0, 0, 1, 1), height=1) for word in image.split()]
    )


def test_values_the_task_names_are_looked_for_as_text_before_any_model_judges(ocr):
    task = "Send the invoice FV-2026-0412 to jana@example.com with the note 'Paid in full'"
    facts = state.read_facts(task, [Reading("Sent to Jana@Example.com FV-2026-0412"), Reading("a page")], ["Paid in full"])
    assert facts.seen == ["jana@example.com", "FV-2026-0412"] and facts.typed == ["Paid in full"] and facts.missing == []
    assert "read as text on the screens: “jana@example.com”" in facts.lines()
    assert state.literals(task) == ["Paid in full", "jana@example.com", "FV-2026-0412"]


def test_a_value_on_no_screen_and_never_typed_fails_the_check_without_a_model(ocr):
    class Pages(Screen):
        def frame(self):
            return Reading("Thank you for booking")

    judge = Judge("yes")
    report = Driver(Pages(), parse_step, Brain(["type Jana", "done booked"], ["done as it was"])).run(
        "Book a table and put 'One guest is vegan' in the note", judge=judge
    )
    wanted = "“One guest is vegan” is on no screen the run left or ended on, and was never typed"
    assert report.verified is False and report.check == wanted
    assert judge.asked == []


def test_a_value_the_agent_typed_is_left_to_the_judge_with_that_said(ocr):
    class Pages(Screen):
        def frame(self):
            return Reading("Thank you for booking")

    judge = Judge("yes")
    report = Driver(Pages(), parse_step, Brain(["type One guest is vegan", "done booked"])).run(
        "Book a table and put 'One guest is vegan' in the note", judge=judge
    )
    assert report.verified is True
    assert "typed by the agent but not read on any screen: “One guest is vegan”" in judge.asked[0]


def test_the_check_loses_no_time_to_reading_when_the_task_names_no_exact_value():
    started = time.monotonic()
    assert state.read_facts("book a table for Jana", [Reading("x")], []) == state.Facts()
    assert time.monotonic() - started < 0.05
