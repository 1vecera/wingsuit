"""Keep a record of one live session on this computer, for tuning: every transcript, decision and action, and his voice.

Each line is one JSON event with the seconds since the session began. `AudioRecord` keeps the microphone's audio
beside it while speech is heard, with a short margin, and not the silence between; an `audio` event in the record
says where each kept stretch begins in the session and in the WAV file. Both files are the user's alone (mode 600, in
a folder of mode 700 under XDG_STATE_HOME) and are never sent anywhere. Only the newest 2 GB of audio is kept; older
audio files go, the text records stay.
"""

import json
import os
import struct
import threading
import time
from collections import deque
from pathlib import Path

__all__ = ["KEEP_AUDIO_BYTES", "AudioRecord", "Record", "prune_audio", "record_folder"]

RATE, WIDTH = 16_000, 2
BEFORE = 0.5
"""Seconds kept before the first voiced chunk of a stretch, as the gate's own pre-roll carries the start of a word."""
AFTER = 1.0
"""Seconds kept after the last voiced chunk; Smart Turn hears the start of the silence that follows words."""
KEEP_AUDIO_BYTES = 2 * 1024**3
"""The most audio kept in the folder, newest first: about 18 hours of speech at 115 MB an hour."""


def record_folder() -> Path:
    """Return the folder that keeps the live sessions' records."""
    state = os.environ.get("XDG_STATE_HOME") or os.path.expanduser("~/.local/state")
    return Path(state) / "wingsuit" / "live"


class Record:
    """One session's record, written as it happens, one JSON line per event."""

    def __init__(self, folder: Path | None = None, *, clock: object = time.monotonic) -> None:
        """Open a new file named by the local time in `folder`, readable by its owner only."""
        folder = folder or record_folder()
        folder.mkdir(parents=True, exist_ok=True)
        folder.chmod(0o700)
        name = time.strftime("%Y-%m-%dT%H-%M-%S") + ".jsonl"
        self.path = folder / name
        descriptor = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        self._file = os.fdopen(descriptor, "a", encoding="utf-8")
        self._clock = clock
        self._started = clock()
        self._lock = threading.Lock()

    def seconds(self, moment: float) -> float:
        """Return a moment of the record's clock as seconds since the session began."""
        return round(moment - self._started, 3)

    def write(self, event: str, **fields: object) -> None:
        """Add one event with its fields."""
        line = json.dumps({"t": round(self._clock() - self._started, 3), "event": event, **fields}, ensure_ascii=False, default=str)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()

    def close(self) -> None:
        """Close the file."""
        with self._lock:
            self._file.close()


class AudioRecord:
    """The microphone's audio while speech is heard, in a WAV file beside the session's record.

    Chunks come with the moment each ended and whether the gate heard a voice in it. A stretch begins BEFORE s ahead
    of a voice and ends AFTER s past the last one; when it ends, an `audio` event gives its start in the session
    (`at`), its place in the file (`offset`) and its length, all in seconds, so that the silence between stretches
    can be put back.
    """

    def __init__(self, path: Path, record: Record, *, chunk_seconds: float = 0.05) -> None:
        """Open `path`, readable by its owner only, and write a WAV header that each stretch brings up to date."""
        descriptor = os.open(path, os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o600)
        self.path, self._file, self._record = path, os.fdopen(descriptor, "r+b"), record
        self._chunk = chunk_seconds
        self._before: deque[tuple[float, bytes]] = deque(maxlen=max(1, round(BEFORE / chunk_seconds)))
        self._start: float | None = None
        """When the current stretch began, or None between stretches."""
        self._until = 0.0
        self._offset = self._written = 0
        self._lock = threading.Lock()
        self._header()

    def add(self, pcm: bytes, at: float, voiced: bool) -> None:
        """Take one chunk of 16-bit mono PCM that ended at `at`; keep it when it is near a voice."""
        with self._lock:
            if self._file.closed:
                return
            if voiced and self._start is None:
                earlier = list(self._before)
                self._before.clear()
                self._start = (earlier[0][0] if earlier else at) - self._chunk
                self._offset = self._written
                for _, chunk in earlier:
                    self._keep(chunk)
            if self._start is None:
                self._before.append((at, pcm))
                return
            self._keep(pcm)
            if voiced:
                self._until = at + AFTER
            elif at >= self._until:
                self._end()

    def close(self) -> None:
        """End the current stretch and close the file."""
        with self._lock:
            if self._file.closed:
                return
            if self._start is not None:
                self._end()
            self._file.close()

    def _keep(self, pcm: bytes) -> None:
        self._file.seek(0, os.SEEK_END)
        self._file.write(pcm)
        self._written += len(pcm)

    def _end(self) -> None:
        start, self._start = self._start, None
        seconds = (self._written - self._offset) / (RATE * WIDTH)
        self._header()
        self._record.write(
            "audio", at=self._record.seconds(start), offset=round(self._offset / (RATE * WIDTH), 3), seconds=round(seconds, 3)
        )

    def _header(self) -> None:
        """Write the 44-byte header of a 16 kHz mono 16-bit WAV file for the audio written so far."""
        self._file.seek(0)
        self._file.write(
            b"RIFF" + struct.pack("<I", 36 + self._written) + b"WAVEfmt "
            + struct.pack("<IHHIIHH", 16, 1, 1, RATE, RATE * WIDTH, WIDTH, 8 * WIDTH)
            + b"data" + struct.pack("<I", self._written)
        )
        self._file.flush()


def prune_audio(folder: Path, *, keep: int = KEEP_AUDIO_BYTES, current: Path | None = None) -> tuple[int, int]:
    """Delete the oldest audio files in `folder` beyond the newest `keep` bytes; return how many went, and their bytes.

    Only `.wav` files go, never `current`: the text records stay.
    """
    files = sorted(folder.glob("*.wav"), key=lambda path: path.stat().st_mtime, reverse=True)
    total = removed = freed = 0
    for path in files:
        size = path.stat().st_size
        total += size
        if total > keep and path != current:
            path.unlink(missing_ok=True)
            removed, freed = removed + 1, freed + size
    return removed, freed
