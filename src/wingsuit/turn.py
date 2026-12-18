"""Hear from the sound of his voice whether he has finished, with Smart Turn v3.2 on the CPU.

Smart Turn (Pipecat, BSD 2-clause) is a Whisper Tiny encoder with a small head that reads up to the last 8 s of one
turn's audio and gives the probability that the speaker has finished. Its authors run it during silence on the whole
turn so far, the audio at the end of 8 s with zeros before it. Wingsuit keeps the last seconds of the microphone,
voice and silence alike, in `TurnAudio`, and `SmartTurn` turns them into Whisper's log-mel features and asks the
int8 ONNX model, which takes about 10 to 30 ms. The weights, 8.7 MB, are fetched once from a pinned revision on
Hugging Face and checked against their SHA-256 before use.
"""

import hashlib
import os
import threading
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

__all__ = ["MODEL_NAME", "HeardTurn", "SmartTurn", "TurnAudio", "log_mel", "model_path"]

RATE = 16_000
SECONDS = 8
"""Seconds of audio the model reads; a longer turn keeps its end, a shorter one gets zeros before it."""
MODEL_NAME = "smart-turn-v3.2-cpu.onnx"
REVISION = "f766f81d3cfdf7737ac64aad813d91bbfd56bf93"
URL = f"https://huggingface.co/pipecat-ai/smart-turn-v3/resolve/{REVISION}/{MODEL_NAME}"
SHA256 = "2bb026316b14a660486a75b1733cd3fbab8c2fd0314dc9af7be49f8cca967e4f"
N_FFT, HOP, MELS = 400, 160, 80
KEPT = 12.0
"""Seconds of the microphone `TurnAudio` keeps."""
THREADS = 2
"""CPU threads per call: 23 ms on an i7-12700H, against 43 ms on one and 16 ms on four."""
PREROLL = 0.2
"""Seconds of the room kept before the turn's first voice."""


def model_path() -> Path:
    """Return where the weights are kept: in wingsuit's folder under XDG_CACHE_HOME."""
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.expanduser("~/.cache")
    return Path(cache) / "wingsuit" / MODEL_NAME


def fetch_model(path: Path | None = None, *, url: str = URL, sha256: str = SHA256, timeout: float = 30.0) -> Path:
    """Return the weights' path, downloading them first when they are missing; raise OSError when that fails.

    The download goes to a temporary file beside the target and is renamed into place only when its SHA-256 matches.
    """
    path = path or model_path()
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".part")
    digest = hashlib.sha256()
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response, partial.open("wb") as out:
            while block := response.read(1 << 16):
                digest.update(block)
                out.write(block)
    except OSError:
        partial.unlink(missing_ok=True)
        raise
    if digest.hexdigest() != sha256:
        partial.unlink(missing_ok=True)
        raise OSError(f"the end-of-turn model from {url} does not match its checksum")
    partial.rename(path)
    return path


def _hertz_to_mel(hertz: np.ndarray) -> np.ndarray:
    """Convert to the Slaney mel scale: linear below 1 kHz, logarithmic above."""
    mel = 3.0 * hertz / 200.0
    above = hertz >= 1000.0
    return np.where(above, 15.0 + np.log(np.maximum(hertz, 1e-10) / 1000.0) * (27.0 / np.log(6.4)), mel)


def _mel_to_hertz(mel: np.ndarray) -> np.ndarray:
    hertz = 200.0 * mel / 3.0
    return np.where(mel >= 15.0, 1000.0 * np.exp(np.log(6.4) / 27.0 * (mel - 15.0)), hertz)


def _mel_filters() -> np.ndarray:
    """Return Whisper's 80 Slaney-normalised triangular mel filters over the 201 bins of a 400-point FFT."""
    fft_freqs = np.linspace(0, RATE // 2, 1 + N_FFT // 2)
    mels = np.linspace(_hertz_to_mel(np.array(0.0)), _hertz_to_mel(np.array(RATE / 2)), MELS + 2)
    freqs = _mel_to_hertz(mels)
    widths = np.diff(freqs)
    slopes = freqs[None, :] - fft_freqs[:, None]
    down, up = -slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:]
    filters = np.maximum(0.0, np.minimum(down, up))
    return filters * (2.0 / (freqs[2 : MELS + 2] - freqs[:MELS]))[None, :]


FILTERS = _mel_filters()
WINDOW = np.hanning(N_FFT + 1)[:-1]


def log_mel(audio: np.ndarray) -> np.ndarray:
    """Return Whisper's log-mel features of the last 8 s of `audio`, as Smart Turn's authors prepare them.

    The audio, floats at 16 kHz, gets zeros before it up to 8 s, is scaled to zero mean and unit variance over the
    whole 8 s, framed with a periodic Hann window of 400 samples every 160, and its power spectrum goes through the
    mel filters; the log10, floored at 8 below its peak, is shifted and scaled as Whisper's encoder expects.
    """
    samples = SECONDS * RATE
    audio = np.asarray(audio, dtype=np.float32)[-samples:]
    audio = np.concatenate([np.zeros(samples - len(audio), dtype=np.float32), audio])
    audio = (audio - audio.mean()) / np.sqrt(audio.var() + 1e-7)
    padded = np.pad(audio.astype(np.float64), N_FFT // 2, mode="reflect")
    count = 1 + (len(padded) - N_FFT) // HOP
    frames = np.lib.stride_tricks.as_strided(
        padded, shape=(count, N_FFT), strides=(padded.strides[0] * HOP, padded.strides[0])
    )
    power = np.abs(np.fft.rfft(frames * WINDOW, axis=1)) ** 2
    mel = np.maximum(FILTERS.T @ power.T, 1e-10)
    spectrum = np.log10(mel)[:, :-1]
    spectrum = np.maximum(spectrum, spectrum.max() - 8.0)
    return ((spectrum + 4.0) / 4.0).astype(np.float32)


class SmartTurn:
    """Smart Turn v3.2 in ONNX Runtime on two CPU threads: the probability that a turn's audio is complete."""

    def __init__(self, path: Path | None = None) -> None:
        """Load the weights from `path`, fetching them first when they are missing; raise OSError when that fails."""
        import onnxruntime  # loaded only when the model is used, as it takes a moment

        options = onnxruntime.SessionOptions()
        options.execution_mode = onnxruntime.ExecutionMode.ORT_SEQUENTIAL
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = THREADS
        options.graph_optimization_level = onnxruntime.GraphOptimizationLevel.ORT_ENABLE_ALL
        options.log_severity_level = 3
        self._session = onnxruntime.InferenceSession(
            str(fetch_model(path)), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._lock = threading.Lock()

    def probability(self, audio: np.ndarray) -> float:
        """Return the probability that the speaker in `audio`, floats at 16 kHz ending now, has finished his turn."""
        features = log_mel(audio)[None, :, :]
        with self._lock:
            output = self._session.run(None, {"input_features": features})
        return float(np.asarray(output[0]).reshape(-1)[0])


class TurnAudio:
    """The last seconds of the microphone, voice and silence alike, with when each 50 ms chunk ended and if it was voice.

    The gate passes Scribe only the audio around a voice; Smart Turn needs the silence too, as its authors trained it.
    """

    def __init__(self, seconds: float = KEPT, *, chunk_seconds: float = 0.05) -> None:
        self._chunks: deque[tuple[float, bool, bytes]] = deque(maxlen=max(1, round(seconds / chunk_seconds)))
        self._chunk = chunk_seconds
        self._lock = threading.Lock()

    def add(self, pcm: bytes, at: float, voiced: bool) -> None:
        """Keep one chunk of 16-bit mono PCM that ended at `at`, and whether the gate heard a voice in it."""
        with self._lock:
            self._chunks.append((at, voiced, pcm))

    def first_voice(self, after: float) -> float | None:
        """Return when the first voiced chunk that ended after `after` began, or None."""
        with self._lock:
            return next((at - self._chunk for at, voiced, _ in self._chunks if voiced and at > after), None)

    def since(self, start: float, until: float | None = None) -> np.ndarray:
        """Return the audio of the chunks that end after `start` and by `until`, as floats in -1 to 1."""
        with self._lock:
            pcm = b"".join(chunk for at, _, chunk in self._chunks if at > start and (until is None or at <= until))
        return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0


class HeardTurn:
    """Smart Turn on the audio of the turn so far: from just before its first voice to now, the silence included."""

    def __init__(self, audio: TurnAudio, model: SmartTurn) -> None:
        self._audio, self._model = audio, model

    def probability(self, since: float) -> float | None:
        """Return the probability that the turn whose first voice came after `since` is over, or None without one."""
        start = self._audio.first_voice(since)
        if start is None:
            return None
        return self._model.probability(self._audio.since(start - PREROLL))
