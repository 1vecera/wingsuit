"""A live session's record is one JSON line per event, kept for its owner alone."""

import json
import stat

import pytest

from wingsuit.record import Record


def test_the_record_is_owner_only_and_holds_each_event_with_its_time(tmp_path):
    clock = iter([10.0, 10.5, 11.25]).__next__
    record = Record(tmp_path / "live", clock=clock)
    record.write("partial", segment=0, detail="Open the")
    record.write("decided", answers={"finished": {"value": 0.93}}, plan="act")
    record.close()
    assert stat.S_IMODE(record.path.stat().st_mode) == 0o600
    assert stat.S_IMODE(record.path.parent.stat().st_mode) == 0o700
    lines = [json.loads(line) for line in record.path.read_text().splitlines()]
    assert lines == [
        {"t": 0.5, "event": "partial", "segment": 0, "detail": "Open the"},
        {"t": 1.25, "event": "decided", "answers": {"finished": {"value": 0.93}}, "plan": "act"},
    ]


def test_audio_is_kept_only_around_speech_and_each_stretch_is_placed_in_the_session(tmp_path):
    import wave

    from wingsuit.record import AudioRecord

    record = Record(tmp_path / "live", clock=lambda: 100.0)
    kept = AudioRecord(record.path.with_suffix(".wav"), record)
    chunk = b"\x10\x00" * 800
    voiced = [False] * 40 + [True] * 20 + [False] * 60 + [True] * 4 + [False] * 30
    for index, voice in enumerate(voiced):
        kept.add(chunk, 100 + (index + 1) * 0.05, voice)
    kept.close()
    record.close()
    assert stat.S_IMODE(kept.path.stat().st_mode) == 0o600
    with wave.open(str(kept.path)) as audio:
        seconds = audio.getnframes() / audio.getframerate()
    stretches = [json.loads(line) for line in record.path.read_text().splitlines()]
    assert [(s["event"], s["at"], s["offset"]) for s in stretches] == [("audio", 1.5, 0.0), ("audio", 5.5, 2.5)]
    assert seconds == pytest.approx(2.5 + 1.7), "0.5 s before each voice and 1 s after it, not the silence between"


def test_only_the_newest_audio_is_kept_and_text_records_stay(tmp_path):
    import os

    from wingsuit.record import prune_audio

    for age, name in enumerate(["new.wav", "mid.wav", "old.wav", "old.jsonl"]):
        path = tmp_path / name
        path.write_bytes(b"x" * 100)
        os.utime(path, (1000 - age, 1000 - age))
    assert prune_audio(tmp_path, keep=250) == (1, 100)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mid.wav", "new.wav", "old.jsonl"]
    assert prune_audio(tmp_path, keep=50, current=tmp_path / "new.wav") == (1, 100)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["new.wav", "old.jsonl"], "never the current session's"
