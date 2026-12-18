"""How long from the end of his speech to the first thing that is done, from a session's record and from its audio."""

import json

import numpy as np
import pytest

from wingsuit import latency
from wingsuit.console import Story
from wingsuit.latency import PLANNER_START, Sample, Tracker, measure, refine, summarize


def feed(tracker: Tracker, events: list[tuple]) -> list[Sample]:
    return [sample for event, t, fields in events if (sample := tracker.feed(event, t, fields))]


DIRECT = [
    ("ask", 6.0, {"request": 1, "silence": 0.4}),
    ("decided", 6.2, {"request": 1, "plan": "wait"}),
    ("ask", 6.5, {"request": 1, "silence": 0.9}),
    ("decided", 6.7, {"request": 1, "plan": "act"}),
    ("act", 6.9, {"detail": "launch Open Firefox"}),
    ("act", 9.0, {"detail": "type Type ls"}),
]


def test_a_direct_request_waits_from_the_last_voice_the_gate_heard_to_its_first_act():
    (sample,) = feed(Tracker(), DIRECT)
    assert (sample.kind, sample.request) == ("launch", 1)
    assert sample.ended == pytest.approx(5.6) and sample.seconds == pytest.approx(1.3), "the later question, not the first"


def test_a_planner_request_waits_until_its_first_step_on_the_screen():
    events = [
        ("ask", 10.0, {"request": 2, "silence": 0.6}),
        ("decided", 10.1, {"request": 2, "plan": "screen"}),
        ("planner", 10.1, {"detail": "Make it full screen"}),
        ("look", 10.2, {}),
        ("step", 11.4, {"line": "key F11"}),
        ("step", 11.5, {"line": "key Tab"}),
    ]
    (sample,) = feed(Tracker(), events)
    assert (sample.kind, sample.seconds) == ("screen", pytest.approx(11.4 - 9.4))


def test_a_record_with_no_steps_counts_to_the_planners_start_and_says_so():
    events = [e for e in [DIRECT[0], ("decided", 10.1, {"request": 1, "plan": "screen"}), ("planner", 10.1, {})]]
    (sample,) = feed(Tracker(steps=False), events)
    assert sample.kind == PLANNER_START


def test_answers_steering_and_acts_without_a_request_start_nothing():
    events = [
        ("act", 1.0, {"detail": "launch Early"}),
        ("ask", 2.0, {"request": 3, "silence": 0.5}),
        ("decided", 2.1, {"request": 3, "plan": "act"}),
        ("act", 2.2, {"detail": "answer yes"}),
        ("act", 2.3, {"detail": "steer the planner: no, the other one"}),
        ("act", 2.4, {"detail": "focus Brought a window to the front"}),
        ("act", 2.6, {"detail": "scroll Scroll down"}),
    ]
    samples = feed(Tracker(), events)
    assert [(s.request, s.kind) for s in samples] == [(3, "focus")], "each request counts once, at its first act"


def test_a_question_while_he_still_speaks_leaves_the_end_open():
    events = [("ask", 3.0, {"request": 4, "silence": 0.0}), ("decided", 3.1, {"request": 4, "plan": "act"}), ("act", 3.2, {"detail": "url Open x"})]
    assert feed(Tracker(), events) == []


def test_the_table_has_a_row_per_kind_and_all_and_keeps_the_planners_start_out_of_all():
    samples = [Sample(i, "launch", 0.0, wait) for i, wait in enumerate([1.0, 2.0, 3.0, 4.0])]
    samples.append(Sample(9, "url", 0.0, 10.0))
    samples.append(Sample(10, PLANNER_START, 0.0, 99.0))
    table = summarize(samples)
    assert list(table) == ["launch", "planner start", "url", "all"]
    assert table["launch"] == {"n": 4, "median": 2.5, "p95": 4.0, "worst": 4.0}
    assert table["all"]["n"] == 5 and table["all"]["worst"] == 10.0


def test_the_95th_percentile_is_the_nearest_rank():
    waits = [Sample(i, "x", 0.0, float(i + 1)) for i in range(100)]
    assert summarize(waits)["x"]["p95"] == 95.0


def write_record(path, events: list[tuple]) -> None:
    path.write_text("".join(json.dumps({"t": t, "event": event, **fields}) + "\n" for event, t, fields in events) + '{"t": 9\n')


def test_a_record_is_read_through_a_line_cut_off_by_a_crash(tmp_path):
    record = tmp_path / "2026-01-05T10-00-00.jsonl"
    write_record(record, DIRECT)
    assert [s.kind for s in measure(record)] == ["launch"]


def tone(seconds: float, level: float, rate: int = 16_000) -> np.ndarray:
    time_axis = np.arange(int(seconds * rate)) / rate
    return (level * 32768 * np.sin(2 * np.pi * 220 * time_axis)).astype("<i2")


def test_kept_audio_moves_the_end_of_speech_to_the_last_loud_moment(tmp_path):
    quiet = lambda seconds: tone(seconds, 0.0005)
    audio = np.concatenate([quiet(0.5), tone(1.0, 0.1), quiet(1.5)])  # voice from 0.5 s to 1.5 s of the stretch
    record = tmp_path / "2026-01-05T10-00-00.jsonl"
    events = [
        ("audio", 11.0, {"at": 10.0, "offset": 0.0, "seconds": 3.0}),
        ("ask", 12.5, {"request": 1, "silence": 0.6}),  # the gate says his voice ended at 11.9 of the session
        ("decided", 12.6, {"request": 1, "plan": "act"}),
        ("act", 12.8, {"detail": "launch Open Firefox"}),
    ]
    write_record(record, events)
    record.with_suffix(".wav").write_bytes(b"\0" * 44 + audio.tobytes())
    (sample,) = measure(record)
    assert sample.ended == pytest.approx(11.5, abs=0.05), "the audio shows him stopping at 11.5, not 11.9"
    assert sample.seconds == pytest.approx(12.8 - 11.5, abs=0.05)


def test_audio_that_does_not_cover_the_end_leaves_the_gates_word():
    sample = Sample(1, "launch", ended=50.0, acted=51.0)
    assert refine(sample, tone(1.0, 0.1), [(10.0, 0.0, 1.0)]) == sample


def test_the_view_keeps_a_running_median_in_its_footer():
    story = Story(command="live", planner="Claude Opus", mode="auto")
    for event, t, fields in DIRECT:
        story.apply(event, t, fields)
    footer = "".join(text for text, _ in story.live(now=10.0, fps=10.0, dropped=0)[-1])
    assert "median 1.30 s to first action (1)" in footer


def test_the_command_prints_the_table_for_the_records_it_is_given(tmp_path, capsys):
    record = tmp_path / "2026-01-05T10-00-00.jsonl"
    write_record(record, DIRECT)
    assert latency.main([str(record)]) == 0
    printed = capsys.readouterr().out
    assert "1 requests in 1 session(s)" in printed and "launch" in printed and "fewer than 20 requests" in printed
    assert latency.main([str(tmp_path / "missing.jsonl")]) == 1
