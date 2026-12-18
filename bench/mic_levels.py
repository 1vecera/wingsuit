"""Measure what the voice gate sees: mic_levels.py record SECONDS OUT.wav | levels FILE.wav ... | clatter OUT.wav BASE.wav

`record` listens to the default PipeWire source through wingsuit's own Microphone for SECONDS and keeps the audio.
`levels` reads 16 kHz mono recordings. Both print, for 50 ms chunks as the gate takes them, the level percentiles
as a share of full scale, how many chunks reach VOICE_LEVEL, how often the gate opens and how much audio it would
send to Scribe. `clatter` mixes typing-like key strikes into BASE and writes OUT, for a replay through the gate.
Only levels are computed; no recording is played or transcribed here.
"""

import sys
import time
import wave
from array import array
from math import sqrt
from pathlib import Path

import numpy as np

from wingsuit.speech import CHUNK_BYTES, CHUNK_MS, RATE, VOICE_LEVEL, Gate, Microphone


def main() -> None:
    action, *rest = sys.argv[1:]
    if action == "record":
        record(float(rest[0]), Path(rest[1]))
    elif action == "levels":
        for path in rest:
            report(path, read(Path(path)))
    elif action == "clatter":
        write(Path(rest[0]), add_clatter(read(Path(rest[1]))))


def record(seconds: float, out: Path) -> None:
    """Keep SECONDS of the microphone, as wingsuit live hears it, and report on it."""
    chunks: list[bytes] = []
    microphone = Microphone(lambda chunk, at: chunks.append(chunk))
    time.sleep(seconds)
    microphone.close()
    pcm = b"".join(chunks)
    write(out, pcm)
    print(f"{len(chunks)} chunks of {CHUNK_MS} ms in {seconds:.1f} s from the default source")
    report(str(out), pcm)


def report(name: str, pcm: bytes) -> None:
    """Print the gate's view of `pcm`."""
    levels = np.array([level(pcm[i : i + CHUNK_BYTES]) for i in range(0, len(pcm) - CHUNK_BYTES + 1, CHUNK_BYTES)])
    percentiles = " ".join(f"p{p}={np.percentile(levels, p):.4f}" for p in (10, 50, 90, 99))
    fixed, adaptive = gate_counts(pcm, level=VOICE_LEVEL), gate_counts(pcm, level=None)
    print(
        f"{Path(name).name}: {len(levels) * CHUNK_MS / 1000:.1f} s, {percentiles} max={levels.max():.4f} | "
        f"fixed {VOICE_LEVEL}: opened {fixed.openings}x, {fixed.sent * CHUNK_MS / 1000:.1f} s sent | "
        f"adaptive: room {adaptive.room:.4f}, voice from {adaptive.threshold:.4f}, opened {adaptive.openings}x, "
        f"{adaptive.sent * CHUNK_MS / 1000:.1f} s sent"
    )


def gate_counts(pcm: bytes, *, level: float | None) -> Gate:
    """Feed `pcm` through a gate with a fixed `level`, or one that learns the room, and return it with its counts."""
    gate = Gate(lambda chunk: None, level=level)
    for index in range(0, len(pcm) - CHUNK_BYTES + 1, CHUNK_BYTES):
        gate.feed(pcm[index : index + CHUNK_BYTES], index / (RATE * 2))
    return gate


def add_clatter(pcm: bytes, *, peak: float = 0.25, rate: float = 7.0, seed: int = 3) -> bytes:
    """Mix in key strikes at `rate` a second: a sharp click of decaying noise, peaking near `peak` of full scale."""
    samples = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
    rng = np.random.default_rng(seed)
    at = 0.0
    while at < len(samples) / RATE:
        at += rng.exponential(1 / rate)
        start = int(at * RATE)
        length = int(RATE * rng.uniform(0.008, 0.02))
        click = rng.normal(0, 1, length) * np.exp(-np.arange(length) / (length / 4)) * peak * rng.uniform(0.4, 1.0) / 3
        samples[start : start + length] += click[: max(0, len(samples) - start)]
    return (np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes()


def level(chunk: bytes) -> float:
    samples = array("h", chunk)
    return sqrt(sum(sample * sample for sample in samples) / max(1, len(samples))) / 32768


def read(path: Path) -> bytes:
    with wave.open(str(path)) as recording:
        if (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) != (RATE, 1, 2):
            raise SystemExit(f"{path} is not 16 kHz mono 16-bit")
        return recording.readframes(recording.getnframes())


def write(path: Path, pcm: bytes) -> None:
    with wave.open(str(path), "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(RATE)
        recording.writeframes(pcm)


if __name__ == "__main__":
    main()
