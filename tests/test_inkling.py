"""Inkling's streamed JSON becomes command lines in pixels, one by one."""

from wingsuit.inkling import read_actions

ANSWER = (
    '{"actions": [{"action": "click", "target": "Name", "point_2d": [500, 1000]}, '
    '{"action": "type", "text": "a [b], {c}\\nd"}, {"action": "key", "text": "ctrl+l"}, {"action": "look"}]}'
)


def test_each_action_comes_out_as_soon_as_it_is_complete():
    read = []

    def pieces():
        for character in ANSWER:
            read.append(character)
            yield character

    lines = read_actions(pieces(), (1280, 800))
    assert next(lines) == "click 640 799"
    assert "".join(read).endswith("1000]}"), "nothing beyond the first action was needed"
    assert list(lines) == ["type a [b], {c}\\nd", "key ctrl+l", "look"]


def test_an_answer_cut_short_keeps_only_whole_actions():
    assert list(read_actions(iter([ANSWER[:80], ANSWER[80:100]]), (100, 100))) == ["click 50 99"]
