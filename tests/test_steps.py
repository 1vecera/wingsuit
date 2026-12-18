"""Step lines become the right steps, and wrong ones say why."""

import pytest

from wingsuit.steps import NotACommand, StepError, parse


@pytest.mark.parametrize(
    ("line", "fields"),
    [
        ("click 10 20", {"verb": "click", "point": (10, 20)}),
        ("  Double 10, 20", {"verb": "double", "point": (10, 20)}),
        ("drag 1 2 3 4", {"verb": "drag", "point": (1, 2), "end": (3, 4)}),
        ("scroll 5 6 down 4", {"verb": "scroll", "point": (5, 6), "mode": "down", "amount": 4}),
        ("key ctrl+a BackSpace", {"verb": "key", "text": "ctrl+a BackSpace"}),
        ("wait 250", {"verb": "wait", "mode": "", "amount": 250}),
        ("wait change", {"verb": "wait", "mode": "change", "amount": 5000}),
        ("wait still 800", {"verb": "wait", "mode": "still", "amount": 800}),
        ("triple 5 6", {"verb": "triple", "point": (5, 6)}),
        ("triple-click 90 85", {"verb": "triple", "point": (90, 85)}),
        ("Right-click 7 8", {"verb": "right", "point": (7, 8)}),
        ("press ctrl+s", {"verb": "key", "text": "ctrl+s"}),
        ('click "Continue"', {"verb": "click", "point": None, "label": "Continue"}),
        ("right-click “New folder”", {"verb": "right", "label": "New folder"}),
        ("double 'Cart (2)' ", {"verb": "double", "label": "Cart (2)"}),
        ("scan 632 400", {"verb": "scan", "point": (632, 400)}),
        ("back 3", {"verb": "back", "amount": 3}),
    ],
)
def test_valid_lines(line, fields):
    """Each command fills in its own fields."""
    step = parse(line)
    assert {name: getattr(step, name) for name in fields} == fields


@pytest.mark.parametrize(
    ("line", "text"),
    [
        ("type  two spaces  ", " two spaces  "),
        ('type Příliš "ok", 10 × 2', 'Příliš "ok", 10 × 2'),
        (r"type a\nb\tc\\n", "a\nb\tc\\n"),
        ("type click 1 2", "click 1 2"),
    ],
)
def test_text_is_literal(line, text):
    """Text keeps its spaces and quotes, and only the three escapes change."""
    assert parse(line).text == text


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("", "empty"),
        ("tap 1 2", "unknown command"),
        ("click 1", "needs 2 coordinates"),
        ("click a 2", "not a whole number"),
        ("drag 1 2 3", "needs 4 coordinates"),
        ("scroll 1 2 sideways 3", "direction"),
        ("scroll 1 2 up 0", "notches"),
        ("type", "needs text"),
        ("key", "needs a key"),
        ("wait", "needs a time"),
        ("wait 99999", "ms"),
    ],
)
def test_invalid_lines(line, reason):
    """The error names the problem."""
    with pytest.raises(StepError, match=reason):
        parse(line)


@pytest.mark.parametrize(
    "line",
    ["Need to see more listings.", "GTK dialog; ctrl+l opens location field.", "Cart has 1; I'll set it.", "Missed K1397."],
)
def test_prose_is_told_apart_from_a_command_in_the_wrong_form(line):
    """A note names no action, so it is no command at all; a line that names one in a form the language lacks is."""
    with pytest.raises(NotACommand):
        parse(line)
    with pytest.raises(StepError) as raised:
        parse("tap 1 2")
    assert not isinstance(raised.value, NotACommand)


@pytest.mark.parametrize("line", ["Tab", "Return", "Escape key", "tap 1 2"])
def test_a_bare_key_or_a_lone_word_stops_the_answer_like_any_command_in_the_wrong_form(line):
    with pytest.raises(StepError) as raised:
        parse(line)
    assert not isinstance(raised.value, NotACommand)


@pytest.mark.parametrize("line", ['click ""', 'click "Continue', 'triple "Annual meeting"'])
def test_a_label_needs_its_quotes_text_and_a_verb_that_takes_one(line):
    with pytest.raises(StepError, match="needs|not a whole number"):
        parse(line)
