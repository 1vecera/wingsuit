"""Audio goes to Scribe only around a voice, recordings play at the microphone's pace, and Scribe's events become Heard."""

import json
import wave
from array import array

import numpy as np

from wingsuit import speech
from wingsuit.speech import (
    CHUNK_BYTES,
    HANGOVER_CHUNKS,
    OPEN_CHUNKS,
    PREROLL_CHUNKS,
    Gate,
    Scribe,
    play_file,
    speech_end,
)

SILENCE = b"\0" * CHUNK_BYTES
VOICE = array("h", [8000, -8000] * (CHUNK_BYTES // 4)).tobytes()


def test_the_gate_sends_the_voice_with_what_came_just_before_and_after():
    sent: list[bytes] = []
    gate = Gate(sent.append)
    for _ in range(HANGOVER_CHUNKS + 20):
        gate.feed(SILENCE, 0.0)
    before = len(sent)
    for moment in range(1, OPEN_CHUNKS):
        gate.feed(VOICE, float(moment))
    assert len(sent) == before, "a voice opens the gate only once it lasts"
    gate.feed(VOICE, float(OPEN_CHUNKS))
    assert sent[before + PREROLL_CHUNKS - OPEN_CHUNKS + 1 :] == [VOICE] * OPEN_CHUNKS
    assert len(sent) - before == PREROLL_CHUNKS + 1, "the half second before, the voice's start included, goes out"
    for _ in range(HANGOVER_CHUNKS + 5):
        gate.feed(SILENCE, 9.0)
    assert len(sent) - before == PREROLL_CHUNKS + 1 + HANGOVER_CHUNKS, "then silence for a while, then nothing"
    assert gate.voice_at == float(OPEN_CHUNKS)


def noise(level: float, *, seconds: float, seed: int = 0) -> list[bytes]:
    """Make steady noise at `level` of full scale, in chunks."""
    rng = np.random.default_rng(seed)
    samples = (rng.normal(0, level * 32768, int(seconds * 16_000))).clip(-32768, 32767).astype(np.int16)
    pcm = samples.tobytes()
    return [pcm[i : i + CHUNK_BYTES] for i in range(0, len(pcm) - CHUNK_BYTES + 1, CHUNK_BYTES)]


def voice(level: float, *, seconds: float) -> list[bytes]:
    """Make a vowel-like sound at `level` of full scale: a 180 Hz tone with harmonics, in chunks."""
    t = np.arange(int(seconds * 16_000)) / 16_000
    wave_ = sum(np.sin(2 * np.pi * 180 * k * t) / k for k in range(1, 6))
    samples = (wave_ / np.sqrt(np.mean(wave_**2)) * level * 32768).astype(np.int16).tobytes()
    return [samples[i : i + CHUNK_BYTES] for i in range(0, len(samples) - CHUNK_BYTES + 1, CHUNK_BYTES)]


def strikes(room: list[bytes], *, peak: float, seed: int = 1) -> list[bytes]:
    """Add one key strike, a 6 ms click at `peak` of full scale, to each of the room's chunks."""
    rng = np.random.default_rng(seed)
    struck = []
    for chunk in room:
        samples = np.frombuffer(chunk, np.int16).astype(np.float64)
        start = int(rng.integers(0, len(samples) - 96))
        samples[start : start + 96] += rng.normal(0, peak * 32768 / 3, 96) * np.exp(-np.arange(96) / 24)
        struck.append(samples.clip(-32768, 32767).astype(np.int16).tobytes())
    return struck


def feed(gate: Gate, chunks: list[bytes]) -> int:
    """Feed the chunks and return how many the gate passed on."""
    before = gate.sent
    for chunk in chunks:
        gate.feed(chunk, 0.0)
    return gate.sent - before


def test_a_quiet_room_and_a_noisy_one_send_nothing():
    for level in (0.0004, 0.007):
        assert feed(Gate(lambda pcm: None), noise(level, seconds=30)) == 0


def test_a_soft_voice_in_a_quiet_room_opens_the_gate_that_a_fixed_level_kept_shut():
    room = noise(0.0005, seconds=5)
    gate = Gate(lambda pcm: None)
    feed(gate, room)
    assert feed(gate, voice(0.006, seconds=0.5)) > 0
    assert feed(Gate(lambda pcm: None, level=speech.VOICE_LEVEL), room + voice(0.006, seconds=0.5)) == 0


def test_in_a_noisy_room_only_a_voice_clearly_above_it_counts():
    gate = Gate(lambda pcm: None)
    feed(gate, noise(0.007, seconds=10))
    assert 0.015 < gate.threshold < 0.02
    assert feed(gate, voice(0.012, seconds=0.5)) == 0
    assert feed(gate, voice(0.04, seconds=0.5)) > 0


def test_key_strikes_do_not_open_the_gate_however_loud():
    gate = Gate(lambda pcm: None)
    room = noise(0.0005, seconds=10)
    feed(gate, room)
    assert feed(gate, strikes(noise(0.0005, seconds=10, seed=2), peak=0.5)) == 0
    assert gate.openings == 0


def write_recording(path, pcm):
    with wave.open(str(path), "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(16_000)
        recording.writeframes(pcm)


def test_a_recording_plays_at_the_microphones_pace_and_its_speech_end_is_found(tmp_path):
    path = tmp_path / "words.wav"
    write_recording(path, VOICE * 4 + SILENCE * 2)
    assert speech_end(path) == 0.2
    chunks: list[tuple[bytes, float]] = []
    started = play_file(path, lambda chunk, at: chunks.append((chunk, at)), silence_before=0.1, silence_after=0.1)
    spoken = [at for chunk, at in chunks if chunk == VOICE]
    assert len(chunks) == 10 and chunks[0][0] == SILENCE, "the room before the recording"
    assert round(spoken[0] - started, 3) == 0.05 and round(chunks[-1][1] - started, 3) == 0.4


def test_the_gate_keeps_the_first_word_of_a_recording_because_the_room_comes_before_it(tmp_path):
    """A gate that hears a voice first takes it for the room, as it would take "Write" in "Write [pause] Hi Peter"."""
    path = tmp_path / "words.wav"
    write_recording(path, VOICE * 4 + SILENCE * 2)
    for before, kept in ((0.0, False), (0.3, True)):
        gate = Gate(lambda pcm: None)
        play_file(path, gate.feed, silence_before=before, silence_after=0.0)
        assert (gate.sent > 0) is kept, f"{before} s of room before the word"


class FakeSocket:
    def __init__(self, events):
        self.events = [json.dumps(event) for event in events]

    def __iter__(self):
        return iter(self.events)


def test_scribe_events_become_partial_and_committed_words(monkeypatch):
    heard = []
    monkeypatch.setattr(speech.threading, "Thread", lambda **kwargs: type("T", (), {"start": lambda self: None})())
    scribe = Scribe("key", on_heard=heard.append, language="cs,en", keyterms=("Hyprland",))
    scribe._read(
        FakeSocket([
            {"message_type": "partial_transcript", "text": "Otevři"},
            {"message_type": "partial_transcript", "text": " "},
            {"message_type": "committed_transcript", "text": "Otevři terminál."},
            {"message_type": "partial_transcript", "text": "Stůj"},
            {"message_type": "rate_limited"},
        ])
    )
    assert [(h.text, h.final, h.segment) for h in heard] == [
        ("Otevři", False, 0),
        ("Otevři terminál.", True, 0),
        ("Stůj", False, 1),
        ("(speech recognition: rate_limited)", False, -1),
    ]
    for part in ("language_code=cs", "secondary_languages=en", "keyterms=Hyprland", "commit_strategy=vad"):
        assert part in scribe._uri


def test_without_a_language_scribe_finds_it(monkeypatch):
    monkeypatch.setattr(speech.threading, "Thread", lambda **kwargs: type("T", (), {"start": lambda self: None})())
    scribe = Scribe("key", on_heard=lambda heard: None)
    assert "language_code" not in scribe._uri and "secondary_languages" not in scribe._uri


def test_the_gates_loudness_is_zero_in_a_quiet_room_and_follows_the_voice_against_his_recent_loudest():
    gate = Gate(lambda pcm: None)
    for chunk in noise(0.0004, seconds=1.0):
        gate.feed(chunk, 0.0)
    assert gate.loudness == 0.0
    levels = []
    for level in (0.006, 0.02, 0.01, 0.006, 0.02):
        for chunk in voice(level, seconds=0.1):
            gate.feed(chunk, 0.0)
            levels.append(gate.loudness)
    assert 0.0 < levels[0] < 0.7, "a soft first sound is below his loudest"
    assert levels[-1] > 0.95 and levels[-1] > levels[0], "and a chunk as loud as his recent loudest is full"
    loud = voice(0.3, seconds=0.1)
    for chunk in loud:
        gate.feed(chunk, 0.0)
    for chunk in voice(0.02, seconds=0.1):
        gate.feed(chunk, 0.0)
    assert 0.0 < gate.loudness < 0.9, "after a much louder sound the same voice counts as softer"
