"""Smart Turn reads the turn's audio as its authors prepare it, and its weights are used only when their hash matches."""

import hashlib

import numpy as np
import pytest

from wingsuit.turn import HeardTurn, TurnAudio, fetch_model, log_mel

RATE = 16_000


def test_a_short_turn_gets_silence_before_it_and_a_long_one_keeps_its_end():
    rng = np.random.default_rng(1)
    short, long = rng.normal(0, 0.1, RATE * 2).astype(np.float32), rng.normal(0, 0.1, RATE * 11).astype(np.float32)
    padded = np.concatenate([np.zeros(RATE * 6, dtype=np.float32), short])
    assert log_mel(short).shape == (80, 800)
    assert np.array_equal(log_mel(short), log_mel(padded)), "zeros go before the audio, never after it"
    assert np.array_equal(log_mel(long), log_mel(long[-RATE * 8 :])), "only the last 8 s count"
    loud = log_mel(short).mean(axis=0)
    assert loud[-100:].mean() > loud[:500].mean() + 1, "the voice sits at the end of the picture"


def test_the_weights_are_kept_only_when_their_checksum_matches(tmp_path):
    source = tmp_path / "served.onnx"
    source.write_bytes(b"weights")
    target = tmp_path / "cache" / "model.onnx"
    with pytest.raises(OSError, match="checksum"):
        fetch_model(target, url=source.as_uri(), sha256="0" * 64)
    assert not target.exists() and not target.with_suffix(".part").exists()
    right = hashlib.sha256(b"weights").hexdigest()
    assert fetch_model(target, url=source.as_uri(), sha256=right) == target
    assert target.read_bytes() == b"weights"


def test_the_turn_is_heard_from_just_before_its_first_voice_to_now_with_the_silence():
    audio = TurnAudio(seconds=12)
    chunk = (np.full(800, 1000, dtype="<i2")).tobytes()
    voiced = [False] * 20 + [True] * 10 + [False] * 8
    for index, voice in enumerate(voiced):
        audio.add(chunk, 100 + (index + 1) * 0.05, voice)

    class Model:
        def probability(self, samples):
            self.samples = len(samples)
            return 0.8

    model = Model()
    heard = HeardTurn(audio, model)
    assert heard.probability(since=100 + 30 * 0.05) is None, "no voice after that moment"
    assert heard.probability(since=100.0) == 0.8
    assert model.samples == (4 + 10 + 8) * 800, "0.2 s of the room, the voice, and the silence after it"
