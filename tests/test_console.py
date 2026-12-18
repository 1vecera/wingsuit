"""The terminal view tells each request's words, decision, route, steps and result, and never holds up the work."""

import io
import json

from wingsuit.console import Console, Story, Tee, join_line
from wingsuit.replay import read_events

ANSWERS = {
    "finished": {"value": 0.96, "confidence": 0.96},
    "addressed": {"value": 0.98, "confidence": 0.98},
    "kind": {"value": "open program", "confidence": 0.94},
    "program": {"value": "Firefox", "confidence": 0.91},
    "stop": {"value": 0.01, "confidence": 0.99},
}


def told(story: Story, events: list[tuple[str, float, dict]], width: int = 200) -> list[str]:
    for event, t, fields in events:
        story.apply(event, t, fields)
    return [join_line(line, width=width, colour=False) for line in story.take_lines()]


def decided(plan: str, *, why: str = "", answers: dict | None = None, t: float = 1.2) -> tuple[str, float, dict]:
    fields = {"request": 1, "plan": plan, "why": why, "answers": answers or ANSWERS, "ms": 210, "tokens": 1000}
    return ("decided", t, fields)


def test_a_direct_action_shows_its_words_probabilities_route_and_reaction():
    lines = told(
        Story(),
        [
            ("ask", 0.9, {"request": 1, "detail": "Open Firefox.", "silence": 0.4}),
            decided("act"),
            ("act", 1.4, {"detail": "launch Open Firefox", "target": "firefox"}),
        ],
    )
    text = "\n".join(lines)
    assert "“Open Firefox.”" in text and "Gemini 210 ms" in text
    assert "finished █ 0.96" in text and "open program 0.94" in text and "Firefox 0.91" in text
    assert "Hyprland  launch Open Firefox" in text and text.endswith("0.90 s after the words ended")


def test_screen_work_shows_each_step_with_its_time_and_the_result():
    lines = told(
        Story(planner="Claude Opus"),
        [
            ("ask", 2.0, {"request": 1, "detail": "Make it full screen.", "silence": 0.4}),
            decided("screen", why="screen work 0.95", t=2.2),
            ("planner", 2.3, {"detail": "Make it full screen.", "why": "screen work 0.95"}),
            ("step", 3.1, {"line": "key F11", "text": "Press F11"}),
            ("ran", 3.15, {"line": "key F11", "note": "sent", "seconds": 0.05}),
            ("planner-done", 3.9, {"result": "Pressed F11."}),
        ],
    )
    text = "\n".join(lines)
    assert "Claude Opus on the screen  screen work 0.95" in text
    assert any("0.80  Press F11   sent" in line and line.endswith("50 ms") for line in lines)
    assert lines[-1].strip().startswith("→ Pressed F11.") and lines[-1].endswith("1.60 s")


def test_answers_that_wait_stay_in_the_live_block_with_one_spark_each():
    story = Story()
    waiting = {**ANSWERS, "finished": {"value": 0.3, "confidence": 0.7}}
    lines = told(
        story,
        [
            ("ask", 0.5, {"request": 1, "detail": "Open the", "silence": 0.1}),
            decided("wait", answers=waiting, t=0.6),
            ("ask", 0.8, {"request": 1, "detail": "Open the terminal", "silence": 0.3}),
            decided("wait", answers=ANSWERS, t=0.9),
        ],
    )
    assert lines == []
    block = [join_line(line, width=200, colour=False) for line in story.live(now=1.0, fps=10, dropped=0)]
    assert "“Open the terminal”" in block[1] and "finished ▃█ 0.96" in block[2] and "silence 0.3 s" in block[2]
    assert "Gemini 2 asks · 2,000 tokens" in block[3]


def test_bypass_mode_says_so_at_the_start_in_the_footer_and_at_each_question_not_asked():
    story = Story()
    lines = told(
        story,
        [
            ("session", 0.0, {"command": "task", "planner": "Claude Opus", "mode": "bypass", "task": "send it"}),
            ("confirm", 1.0, {"question": "Send the email?", "asked": False}),
        ],
    )
    assert "BYPASS" in lines[0] and "never asks" in lines[0]
    assert "not asked, bypass mode: Send the email?" in lines[-1]
    assert "BYPASS" in join_line(story.live(now=1, fps=10, dropped=0)[-1], width=200, colour=False)


def test_a_task_shows_its_looks_steps_result_and_check():
    lines = told(
        Story(command="task", planner="Claude Opus"),
        [
            ("look", 0.1, {"turn": 1}),
            ("ran", 1.3, {"line": 'click "Continue"', "note": "sent", "seconds": 0.2}),
            ("done", 1.5, {"result": "booked"}),
            ("checking", 1.6, {"pictures": 2}),
            ("check", 3.6, {"verified": True, "note": "verified", "seconds": 2.0}),
        ],
    )
    text = "\n".join(lines)
    assert "look 1  Claude Opus sees the screen" in text and "first line in 1.00 s" in text
    assert "Click “Continue”" in text and "done booked" in text
    assert "and 1 earlier pages" in text and "✓ verified" in text


def test_a_line_is_cut_to_the_width_and_its_time_kept_at_the_right_edge():
    line = [("a" * 50, ""), ("\t12 ms", "2")]
    joined = join_line(line, width=30, colour=False)
    assert len(joined) == 30 and joined.endswith("…  12 ms")
    assert join_line([("short", "1"), ("\t1 ms", "2")], width=20, colour=True).startswith("\x1b[1mshort\x1b[0m")


def test_writing_never_waits_and_a_full_queue_drops_its_oldest_events_and_says_how_many():
    out = io.StringIO()
    console = Console(Story(), out=out, capacity=3, colour=False)
    for number in range(5):
        console.write("note", t=float(number), detail=f"note {number}")
    assert console.dropped == 2
    console.draw()
    text = out.getvalue()
    assert "note 0" not in text and "note 4" in text and "2 dropped" in text


def test_the_tee_passes_each_event_to_every_sink():
    class Sink:
        def __init__(self):
            self.events = []

        def write(self, event, **fields):
            self.events.append((event, fields))

    first, second = Sink(), Sink()
    Tee(first, None, second).write("act", detail="launch")
    assert first.events == second.events == [("act", {"detail": "launch"})]


def test_a_record_replays_as_its_events_with_their_seconds(tmp_path):
    record = tmp_path / "session.jsonl"
    record.write_text(json.dumps({"t": 1.5, "event": "act", "segment": -1, "detail": "launch"}) + "\n\n")
    assert read_events(record) == [("act", 1.5, {"segment": -1, "detail": "launch"})]
