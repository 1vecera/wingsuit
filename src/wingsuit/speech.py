"""Hear the user live: microphone audio, or a recording in its place, streamed to ElevenLabs Scribe Realtime.

Scribe answers while the user speaks: a partial transcript that may still change, then a committed one once his voice
settles. Each becomes a `Heard` with the moment it arrived. Audio goes out in 50 ms chunks, and only while there is a
voice or shortly after it, so a quiet room costs nothing; the half second before the voice goes out with it.
"""

import base64
import json
import os
import queue
import shutil
import subprocess
import threading
import time
import urllib.parse
import wave
from array import array
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from math import log, sqrt
from pathlib import Path

from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import ClientConnection, connect

__all__ = ["CHUNK_BYTES", "Gate", "Heard", "Microphone", "Scribe", "Tail", "check_scribe", "play_file", "speech_end"]

RATE, WIDTH = 16_000, 2
CHUNK_MS = 50
CHUNK_BYTES = RATE * WIDTH * CHUNK_MS // 1000
ENDPOINT = "wss://api.elevenlabs.io/v1/speech-to-text/realtime"
HOST = "api.elevenlabs.io"
MICROPHONE_START = 2.0
"""Seconds a microphone has to deliver its first audio."""
SILENT_CHUNKS = 60
"""Chunks of pure zeros, 3 s, after which the microphone counts as muted."""
USER_AGENT = "wingsuit/0.1"
VOICE_LEVEL = 0.012
"""A fixed root mean square level, as a share of full scale, that marks the end of speech in a recording."""
ROOM_RATIO, LEAST_VOICE = 2.5, 0.003
"""How far above the room's own level a chunk must be to count as voice, and the lowest level that ever counts.

Measured on a laptop microphone: speech in real recordings sits at 0.005 to 0.02 over a room at 0.0002 to
0.0007, while the room itself reached 0.006 to 0.009 with the fans busy, so no one fixed level suits both.
"""
ROOM_CHUNKS, ROOM_SHARE = 400, 0.1
"""The room's level is the share ROOM_SHARE of the last ROOM_CHUNKS chunks (20 s) that were quietest."""
SLICES, EVENNESS = 5, 4.0
"""Slices of 10 ms in a chunk, and how many times louder than the middle slice the loudest may be.

A voice fills its chunk evenly: in real recordings the loudest slice of a speech chunk is 1.2 times the middle one
at the median and within 4 times in 97 %. A key strike is one sharp slice, 15 to 65 times the middle one.
"""
LOUDEST, PEAK_DECAY = 3.0, 0.97
"""For the panel's light: the fewest times above the level a voice must reach that counts as his loudest, and the
share of his recent peak kept per chunk, which halves it in 1.1 s. A laptop microphone hears speech at 1.7 to
7 times that level, a recording of a voice made for the bench at 30 times or more, so the light follows how loud he is
against how loud he just was."""
OPEN_CHUNKS = 3
"""Voice chunks in a row that open the gate: a syllable lasts 150 ms or more, a burst of key strikes less."""
PREROLL_CHUNKS, HANGOVER_CHUNKS = 10, 30
"""Chunks sent from before the voice began, and chunks of silence still sent after it ended."""


@dataclass(frozen=True, kw_only=True)
class Heard:
    """What Scribe heard so far of one stretch of speech, and when its answer arrived."""

    text: str
    final: bool
    """Scribe committed this text: the voice settled and the words will not change."""
    at: float
    """time.monotonic() when the answer arrived."""
    segment: int
    """Counts the committed stretches of speech since the start."""


class Scribe:
    """One Scribe Realtime session at a time, opened again when the service closes it; audio waits while it opens."""

    def __init__(
        self,
        key: str,
        *,
        on_heard: Callable[[Heard], None],
        model: str = "scribe_v2_realtime",
        language: str = "",
        commit: str = "vad",
        silence: float = 0.4,
        keyterms: tuple[str, ...] = (),
    ) -> None:
        """Prepare a session; `commit` is `vad` or `turn_prediction`.

        `language` is empty to let Scribe find it, or codes such as `cs,en`: the main language and others it may
        hear. `silence` is the seconds of silence after which `vad` commits. `keyterms` biases recognition towards
        names such as the programs on this computer, at a premium of a fifth.
        """
        uri = _make_uri(model=model, language=language, commit=commit, silence=silence, keyterms=keyterms)
        self._uri, self._key, self._on_heard = uri, key, on_heard
        self._audio: queue.Queue[bytes | None] = queue.Queue(maxsize=400)
        self._segment = 0
        self._closing = False
        self.connected = threading.Event()
        self.opened_ms: list[float] = []
        """Milliseconds each session took to open, for the record."""
        threading.Thread(target=self._run, name="scribe", daemon=True).start()

    def send(self, pcm: bytes) -> None:
        """Queue one chunk of PCM audio; it goes out as soon as a session is open."""
        try:
            self._audio.put_nowait(pcm)
        except queue.Full:
            self._audio.get_nowait()
            self._audio.put_nowait(pcm)

    def close(self) -> None:
        """End the session."""
        self._closing = True
        self._audio.put(None)

    def _run(self) -> None:
        """Open a session, stream audio and read answers until it closes; then open the next once audio waits."""
        carried: bytes | None = None
        while not self._closing:
            first = carried or self._audio.get()
            carried = None
            if first is None:
                return
            started = time.monotonic()
            try:
                with connect(
                    self._uri,
                    additional_headers={"xi-api-key": self._key, "User-Agent": USER_AGENT},
                    open_timeout=10,
                    close_timeout=1,
                    max_size=1 << 20,
                ) as socket:
                    started_event = json.loads(socket.recv(timeout=10))
                    if started_event.get("message_type") != "session_started":
                        raise RuntimeError(f"Scribe did not start: {started_event.get('message_type')}")
                    self.opened_ms.append((time.monotonic() - started) * 1000)
                    self.connected.set()
                    reader = threading.Thread(target=self._read, args=(socket,), name="scribe-read", daemon=True)
                    reader.start()
                    carried = self._stream(socket, first)
            except Exception as error:  # noqa: BLE001 - any failure of the service ends this session only
                self._on_heard(Heard(text=f"(speech recognition: {type(error).__name__})", final=False, at=time.monotonic(), segment=-1))
                time.sleep(0.5)
            finally:
                self.connected.clear()

    def _stream(self, socket: ClientConnection, first: bytes) -> bytes | None:
        """Send audio until `close`; return the chunk that a session closed by the service could not take."""
        chunk: bytes | None = first
        while chunk is not None:
            event = {"message_type": "input_audio_chunk", "audio_base_64": base64.b64encode(chunk).decode()}
            try:
                socket.send(json.dumps(event))
            except ConnectionClosed:
                return chunk
            chunk = self._audio.get()
        socket.close()
        return None

    def _read(self, socket: ClientConnection) -> None:
        """Turn Scribe's events into `Heard` until the session closes."""
        try:
            for raw in socket:
                event = json.loads(raw)
                kind = event.get("message_type", "")
                if kind == "partial_transcript" and event.get("text", "").strip():
                    self._on_heard(Heard(text=event["text"].strip(), final=False, at=time.monotonic(), segment=self._segment))
                elif kind == "committed_transcript":
                    # An empty commit takes back the partial words of its stretch, which were not said.
                    text = event.get("text", "").strip()
                    self._on_heard(Heard(text=text, final=True, at=time.monotonic(), segment=self._segment))
                    self._segment += 1
                elif kind.endswith("error") or kind in ("rate_limited", "quota_exceeded"):
                    self._on_heard(Heard(text=f"(speech recognition: {kind})", final=False, at=time.monotonic(), segment=-1))
        except Exception:  # noqa: BLE001, S110 - a closed session ends the reading; `_run` opens the next
            pass


def check_scribe(key: str, *, model: str = "scribe_v2_realtime", language: str = "") -> str:
    """Open one Scribe session and close it at once; return an empty string, or a line that says what to do.

    It costs a fraction of a second at the start, and finds a wrong key or a missing network before the first word.
    """
    uri = _make_uri(model=model, language=language, commit="vad", silence=0.4, keyterms=())
    try:
        with connect(
            uri, additional_headers={"xi-api-key": key, "User-Agent": USER_AGENT}, open_timeout=8, close_timeout=1
        ) as socket:
            started = json.loads(socket.recv(timeout=8))
    except InvalidStatus as error:
        status = error.response.status_code
        if status in (401, 403):
            return f"ElevenLabs refused the key (HTTP {status}): check ELEVENLABS_API_KEY or ELEVEN_LABS_STT_TOKEN"
        return f"ElevenLabs refused the speech session (HTTP {status}); try again in a minute"
    except (OSError, TimeoutError) as error:
        return f"cannot reach {HOST} for speech recognition ({type(error).__name__}): check the network"
    except Exception as error:  # noqa: BLE001 - any other failure is told in one line, not as a traceback
        return f"speech recognition did not start ({type(error).__name__}: {error}); try again in a minute"
    kind = started.get("message_type", "")
    if kind == "session_started":
        return ""
    said = started.get("message") or started.get("error") or kind
    if "auth" in kind or "key" in str(said).lower():
        return f"ElevenLabs refused the key ({said}): check ELEVENLABS_API_KEY or ELEVEN_LABS_STT_TOKEN"
    return f"ElevenLabs did not start speech recognition ({said})"


def _make_uri(*, model: str, language: str, commit: str, silence: float, keyterms: tuple[str, ...]) -> str:
    """Return Scribe Realtime's address with the session's settings in its query."""
    query = [("model_id", model), ("audio_format", f"pcm_{RATE}"), ("commit_strategy", commit)]
    if commit == "vad":
        query.append(("vad_silence_threshold_secs", str(silence)))
    codes = [code for code in language.split(",") if code]
    query += [("language_code", codes[0])] if codes else []
    query += [("secondary_languages", code) for code in codes[1:]]
    if model.startswith("scribe_v3"):
        query.append(("multilang_mode", "true"))
    query += [("keyterms", term) for term in keyterms]
    return f"{ENDPOINT}?{urllib.parse.urlencode(query)}"


class Gate:
    """Pass audio on only around a voice: the pre-roll before it, the voice, and a short hangover after it.

    A chunk is voice when it is clearly louder than the room and stays loud through most of its 50 ms, which a key
    strike does not, and the gate opens after OPEN_CHUNKS of them in a row; the pre-roll still carries the start.
    Once open, any voice chunk keeps it open. The room's level is learnt as it goes, unless `level` fixes the level a
    voice must reach.
    """

    def __init__(self, send: Callable[[bytes], None], *, level: float | None = None) -> None:
        self._send, self._level = send, level
        self._before: deque[bytes] = deque(maxlen=PREROLL_CHUNKS)
        self._quiet = HANGOVER_CHUNKS
        self._levels: deque[float] = deque(maxlen=ROOM_CHUNKS)
        self._run = 0
        """Voice chunks in a row so far."""
        self._peak = 0.0
        """His recent loudest chunk, fading."""
        self.voice_at: float | None = None
        """time.monotonic() at the end of the last chunk that had a voice."""
        self.sent = self.openings = 0
        """Chunks passed on, and stretches of them, for the record."""

    @property
    def room(self) -> float:
        """Return the room's own level as heard so far: the quietest tenth of the last 20 s, or 0 before any audio."""
        if not self._levels:
            return 0.0
        ordered = sorted(self._levels)
        return ordered[int(len(ordered) * ROOM_SHARE)]

    @property
    def threshold(self) -> float:
        """Return the level a voice must reach now."""
        return self._level if self._level is not None else max(LEAST_VOICE, ROOM_RATIO * self.room)

    @property
    def loudness(self) -> float:
        """Return how loud the last chunk was, from 0 at the level a voice must reach to 1 at his recent loudest."""
        threshold = max(self.threshold, 1e-9)
        if not self._levels or self._levels[-1] <= threshold:
            return 0.0
        return min(1.0, log(self._levels[-1] / threshold) / log(max(LOUDEST, self._peak / threshold)))

    def feed(self, pcm: bytes, at: float) -> None:
        """Take one chunk captured until `at` and pass it on when it is near a voice."""
        samples = array("h", pcm)
        self._levels.append(_level(samples))
        self._peak = max(self._peak * PEAK_DECAY, self._levels[-1])
        voiced = self._is_voice(samples)
        self._run = self._run + 1 if voiced else 0
        closed = self._quiet >= HANGOVER_CHUNKS
        if voiced and not (closed and self._run < OPEN_CHUNKS):
            self.voice_at = at
            if closed:
                self.openings += 1
                for earlier in self._before:
                    self._pass(earlier)
                self._before.clear()
            self._quiet = 0
        else:
            self._quiet += 1
        if self._quiet <= HANGOVER_CHUNKS:
            self._pass(pcm)
        else:
            self._before.append(pcm)

    def _is_voice(self, samples: array) -> bool:
        """Say whether a chunk is loud enough through most of its slices, and evenly so, as a voice is."""
        threshold = self.threshold
        if self._levels[-1] < threshold:
            return False
        size = max(1, len(samples) // SLICES)
        slices = sorted(_level(samples[i : i + size]) for i in range(0, size * SLICES, size))
        middle = slices[SLICES // 2]
        return middle >= threshold and slices[-1] <= EVENNESS * middle

    def _pass(self, pcm: bytes) -> None:
        self.sent += 1
        self._send(pcm)


class Tail:
    """The last seconds of the audio that went to Scribe, for a model that hears the end of his words."""

    def __init__(self, seconds: float) -> None:
        self._chunks: deque[bytes] = deque(maxlen=max(1, round(seconds * 1000 / CHUNK_MS)))
        self._lock = threading.Lock()

    def add(self, pcm: bytes) -> None:
        """Keep one chunk, dropping the oldest."""
        with self._lock:
            self._chunks.append(pcm)

    def audio(self) -> bytes:
        """Return the kept audio as 16 kHz 16-bit mono PCM."""
        with self._lock:
            return b"".join(self._chunks)


class Microphone:
    """The default PipeWire source, read by `pw-record` as 16 kHz mono 16-bit chunks of 50 ms."""

    def __init__(
        self,
        on_chunk: Callable[[bytes, float], None],
        target: str | None = None,
        *,
        on_muted: Callable[[], None] = lambda: None,
    ) -> None:
        """Start recording and return once audio arrives; `on_chunk` gets each chunk and its moment on a reader thread.

        `on_muted` hears once that the microphone has sent nothing but zeros for 3 s. Raise OSError with a line that
        says what to do when there is no pw-record or no audio comes.
        """
        if not shutil.which("pw-record"):
            raise OSError("wingsuit live listens through pw-record, from PipeWire's tools: install them, or use --play")
        command = ["pw-record", "--rate", str(RATE), "--channels", "1", "--format", "s16", "--latency", f"{CHUNK_MS}ms"]
        command += [f"--target={target}"] if target else []
        # Without --raw, pw-record writes a Sun AU stream to stdout: a header and big-endian samples, which read as
        # full-scale noise here and keep the gate open.
        self._process = subprocess.Popen(
            [*command, "--raw", "-"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0
        )
        self._on_chunk, self._on_muted = on_chunk, on_muted
        self._first = threading.Event()
        self._said: deque[str] = deque(maxlen=5)
        """pw-record's last lines on stderr, read as they come so that its pipe never fills."""
        self.ended = threading.Event()
        """Set when the recording stops by itself, as when the microphone goes away."""
        threading.Thread(target=self._read, name="microphone", daemon=True).start()
        self._complaints = threading.Thread(target=self._read_complaints, name="microphone-stderr", daemon=True)
        self._complaints.start()
        deadline = time.monotonic() + MICROPHONE_START
        while not self._first.wait(0.05) and not self.ended.is_set() and time.monotonic() < deadline:
            pass
        if not self._first.is_set():
            self.close()
            self._complaints.join(timeout=1)
            said = [line for line in self._said if line]
            raise OSError(
                "the microphone sends no audio"
                + (f" ({said[-1]})" if said else "")
                + ": check that one is connected and PipeWire runs, with `wpctl status`"
            )

    def close(self) -> None:
        """Stop recording."""
        if self._process.poll() is None:
            self._process.terminate()
            self._process.wait(timeout=2)

    def _read_complaints(self) -> None:
        for line in self._process.stderr:
            self._said.append(line.decode(errors="replace").strip())

    def _read(self) -> None:
        pending, zeros = b"", 0
        while piece := self._process.stdout.read(CHUNK_BYTES):
            pending += piece
            while len(pending) >= CHUNK_BYTES:
                chunk, pending = pending[:CHUNK_BYTES], pending[CHUNK_BYTES:]
                self._first.set()
                zeros = zeros + 1 if not any(chunk) else 0
                if zeros == SILENT_CHUNKS:
                    self._on_muted()
                self._on_chunk(chunk, time.monotonic())
        self.ended.set()


def _level(samples: array) -> float:
    """Return the root mean square of 16-bit samples as a share of full scale."""
    return sqrt(sum(sample * sample for sample in samples) / max(1, len(samples))) / 32768


def play_file(
    path: Path, on_chunk: Callable[[bytes, float], None], *, silence_before: float = 1.0, silence_after: float = 1.5
) -> float:
    """Feed a WAV recording in place of the microphone, each chunk when a microphone would have delivered it.

    Return the time.monotonic() moment the recording started, which is when its first sample was spoken. The
    recording must be 16 kHz mono 16-bit; `silence_before` seconds of silence come before it, as a microphone hears
    the room before he speaks, so that the gate knows the room and keeps the first word, and `silence_after` follow it.
    """
    with wave.open(str(path)) as recording:
        if (recording.getframerate(), recording.getnchannels(), recording.getsampwidth()) != (RATE, 1, WIDTH):
            raise ValueError(f"{path} is not 16 kHz mono 16-bit")
        pcm = recording.readframes(recording.getnframes())
    lead = int(silence_before * RATE) * WIDTH
    pcm = b"\0" * lead + pcm + b"\0" * int(silence_after * RATE * WIDTH)
    started = time.monotonic()
    for index in range(0, len(pcm), CHUNK_BYTES):
        chunk = pcm[index : index + CHUNK_BYTES]
        due = started + (index + len(chunk)) / (RATE * WIDTH)
        time.sleep(max(0.0, due - time.monotonic()))
        on_chunk(chunk, due)
    return started + lead / (RATE * WIDTH)


def speech_end(path: Path, *, level: float = VOICE_LEVEL) -> float:
    """Return the seconds from the start of a WAV recording to the end of its last 10 ms with a voice."""
    with wave.open(str(path)) as recording:
        samples = array("h", recording.readframes(recording.getnframes()))
    window = RATE // 100
    last = 0
    for start in range(0, len(samples), window):
        piece = samples[start : start + window]
        if sqrt(sum(sample * sample for sample in piece) / max(1, len(piece))) / 32768 >= level:
            last = start + len(piece)
    return last / RATE


def read_key() -> str:
    """Return the Scribe key from ELEVENLABS_API_KEY or ELEVEN_LABS_STT_TOKEN, or an empty string."""
    return os.environ.get("ELEVENLABS_API_KEY") or os.environ.get("ELEVEN_LABS_STT_TOKEN") or ""
