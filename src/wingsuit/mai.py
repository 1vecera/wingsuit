"""Hear the user live through Microsoft's MAI-Transcribe-2-Streaming, as `speech.Scribe` does through ElevenLabs.

The service speaks through Microsoft's Speech SDK, which cuts what it hears into phrases by its own silence
detection. Each phrase is one stretch of speech here: a partial transcript that may still change, then a committed
one. That cut never ends a request; `live.Live` decides that by Gemini and Smart Turn, and joins every stretch it
heard, so `silence` only sets how soon a stretch is committed. The SDK's own end of speech is thus not the user's end
of turn. Audio comes from the same `speech.Gate` as for Scribe, and the connection is opened before the first word,
so that the first request does not wait for it.
"""

import os
import queue
import threading
import time
from collections.abc import Callable
from typing import Any

from wingsuit.speech import Heard

__all__ = ["MODEL", "REGION", "Mai", "check_mai", "read_azure_key"]

MODEL = "mai-transcribe-2-streaming"
REGION = "swedencentral"
"""A region that serves the model; Mluva's benchmark ran there."""
KEY_NAMES = ("AZURE_SPEECH_KEY", "SPEECH_STUDIO_KEY")
"""The environment variables the key may be in, in this order."""
OPEN_TIMEOUT = 10.0
"""Seconds a session may take to open before it counts as failed."""
USER_AGENT = "wingsuit/0.1"
SEGMENTATION = "Speech_SegmentationSilenceTimeoutMs"


def read_azure_key() -> str:
    """Return the Azure Speech key from AZURE_SPEECH_KEY or SPEECH_STUDIO_KEY, or an empty string."""
    return next((os.environ[name].strip() for name in KEY_NAMES if os.environ.get(name, "").strip()), "")


def language_of(codes: str) -> str:
    """Return the language to tell the service for `--language`: its code when there is one, else none, which is
    automatic.

    The service knows languages by their bare codes, `en`, and treats a locale such as `en-US` as no language at all:
    it then guessed Dutch and German for Czech-accented English on the bench. It takes one language, so several, as
    in `cs,en`, are left to it to tell apart.
    """
    wanted = [code.split("-")[0] for code in codes.split(",") if code]
    return wanted[0] if len(wanted) == 1 else ""


class Mai:
    """One MAI-Transcribe-2-Streaming session at a time, opened again when it fails; audio waits while it opens.

    It has the interface of `speech.Scribe`: `send` takes 16 kHz mono 16-bit chunks, `close` ends it, `connected` is
    set while a session is open and `opened_ms` holds how long each took to open.
    """

    def __init__(
        self,
        key: str,
        *,
        on_heard: Callable[[Heard], None],
        region: str = REGION,
        language: str = "en",
        silence: float = 0.3,
    ) -> None:
        """Prepare a session in `region`; `silence` is the seconds of silence after which a stretch is committed.

        `language` is a code such as `en`, which is told to the service; several, such as `cs,en`, are left to it
        to tell apart.
        """
        self._key, self._region, self._on_heard = key, region, on_heard
        self._language = language_of(language)
        self._silence = silence
        self._audio: queue.Queue[bytes | None] = queue.Queue(maxsize=400)
        self._segment = 0
        self._partial = False
        """A partial of the current stretch was shown, so that a stretch with no words must take it back."""
        self._words = ""
        """The latest partial of the current stretch."""
        self._lock = threading.Lock()
        self._closing = False
        self._failed = threading.Event()
        self.connected = threading.Event()
        self.opened_ms: list[float] = []
        """Milliseconds each session took to open, for the record."""
        threading.Thread(target=self._run, name="mai", daemon=True).start()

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
        """Open a session, stream audio into it and open the next when it fails, until `close`."""
        carried: bytes | None = None
        while not self._closing:
            try:
                recognizer, push = self._open()
            except Exception as error:  # noqa: BLE001 - any failure of the service ends this session only
                self._note(f"(speech recognition: {type(error).__name__})")
                time.sleep(0.5)
                continue
            try:
                carried = self._stream(push, carried)
            finally:
                self.connected.clear()
                self._shut(recognizer, push)
                if not self._closing:
                    self._commit_pending()

    def _open(self) -> tuple[Any, Any]:
        """Return a recognizer that is listening and the stream that feeds it, once the connection is up."""
        import azure.cognitiveservices.speech as sdk

        started = time.monotonic()
        config = sdk.SpeechConfig(subscription=self._key, region=self._region)
        config.model = MODEL
        config.set_property(sdk.PropertyId.Speech_SegmentationSilenceTimeoutMs, str(round(self._silence * 1000)))
        push = sdk.audio.PushAudioInputStream(sdk.audio.AudioStreamFormat(16_000, 16, 1))
        if self._language:
            config.speech_recognition_language = self._language
        recognizer = sdk.SpeechRecognizer(speech_config=config, audio_config=sdk.audio.AudioConfig(stream=push))
        self._failed.clear()
        recognizer.recognizing.connect(self._on_recognizing)
        recognizer.recognized.connect(self._on_recognized)
        recognizer.canceled.connect(self._on_canceled)
        recognizer.session_stopped.connect(lambda event: self._failed.set())
        opened = threading.Event()
        connection = sdk.Connection.from_recognizer(recognizer)
        connection.connected.connect(lambda event: opened.set())
        connection.open(True)
        recognizer.start_continuous_recognition_async().get()
        if not opened.wait(OPEN_TIMEOUT):
            self._shut(recognizer, push)
            raise TimeoutError("the speech session did not open")
        self.opened_ms.append((time.monotonic() - started) * 1000)
        self.connected.set()
        return recognizer, push

    def _stream(self, push: Any, carried: bytes | None) -> bytes | None:
        """Send audio until `close` or until the session fails; return the chunk that a failed session could not take."""
        chunk = carried or self._audio.get()
        while chunk is not None:
            if self._failed.is_set():
                return chunk
            push.write(chunk)
            chunk = self._audio.get()
        return None

    def _shut(self, recognizer: Any, push: Any) -> None:
        try:
            push.close()
            recognizer.stop_continuous_recognition_async().get()
        except Exception:  # noqa: BLE001, S110 - a session that is already gone has nothing left to stop
            pass

    def _commit_pending(self) -> None:
        """Commit the words of a stretch that a failed session left open, so that nothing waits for them for good."""
        with self._lock:
            words, segment, shown = self._words, self._segment, self._partial
            if shown:
                self._segment, self._partial, self._words = segment + 1, False, ""
        if shown:
            self._on_heard(Heard(text=words, final=True, at=time.monotonic(), segment=segment))

    def _note(self, text: str) -> None:
        self._on_heard(Heard(text=text, final=False, at=time.monotonic(), segment=-1))

    def _on_recognizing(self, event: Any) -> None:
        """Pass on the words so far of the current stretch."""
        text = event.result.text.strip()
        if not text:
            return
        with self._lock:
            self._partial, self._words = True, text
            segment = self._segment
        self._on_heard(Heard(text=text, final=False, at=time.monotonic(), segment=segment))

    def _on_recognized(self, event: Any) -> None:
        """Commit the current stretch with its words; a stretch with none takes back what it showed."""
        text = event.result.text.strip() if event.result.reason.name == "RecognizedSpeech" else ""
        with self._lock:
            shown, segment = self._partial, self._segment
            if text or shown:
                self._segment, self._partial, self._words = segment + 1, False, ""
        if text or shown:
            self._on_heard(Heard(text=text, final=True, at=time.monotonic(), segment=segment))

    def _on_canceled(self, event: Any) -> None:
        """Say what went wrong, as one line for the record, and have the session opened again."""
        if event.reason.name == "Error":
            self._note(f"(speech recognition: {event.error_code.name})")
        self._failed.set()


def check_mai(key: str, *, region: str = REGION) -> str:
    """Open one session and close it at once; return an empty string, or a line that says what to do.

    It costs a fraction of a second at the start, and finds a wrong key, a wrong region or a missing network before
    the first word.
    """
    try:
        import azure.cognitiveservices.speech as sdk
    except ImportError:
        return (
            "MAI-Transcribe-2 needs Microsoft's Speech SDK: install wingsuit with its `mai` extra "
            "(`uv sync --extra mai`), or use a Scribe model"
        )
    problem: list[str] = []
    opened = threading.Event()
    config = sdk.SpeechConfig(subscription=key, region=region)
    config.model = MODEL
    push = sdk.audio.PushAudioInputStream(sdk.audio.AudioStreamFormat(16_000, 16, 1))
    recognizer = sdk.SpeechRecognizer(speech_config=config, audio_config=sdk.audio.AudioConfig(stream=push))
    connection = sdk.Connection.from_recognizer(recognizer)
    connection.connected.connect(lambda event: opened.set())
    recognizer.canceled.connect(lambda event: (problem.append(event.error_code.name), opened.set()))
    try:
        connection.open(True)
        recognizer.start_continuous_recognition_async().get()
        opened.wait(8)
        if not opened.is_set():
            return f"cannot reach Azure speech in {region} (no answer in 8 s): check the network"
        push.write(b"\0" * 3200)
        time.sleep(0.3)
    except Exception as error:  # noqa: BLE001 - any failure is told in one line, not as a traceback
        return f"Azure speech did not start ({type(error).__name__}); try again in a minute"
    finally:
        push.close()
        try:
            recognizer.stop_continuous_recognition_async().get()
        except Exception:  # noqa: BLE001, S110
            pass
    if problem:
        if "Authentication" in problem[0]:
            return "Azure refused the speech key: check AZURE_SPEECH_KEY and the region"
        return f"Azure did not start speech recognition ({problem[0]}); try again in a minute"
    return ""
