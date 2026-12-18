"""Ask Gemini Decision 2 many closed questions about one shared input at once, and get calibrated probabilities back.

The Decisions API writes no text. Each question is a yes or no (`noul`), a choice among 2 to 255 options or a score
on ordered levels, and each answer carries its probabilities and a confidence. All questions share one input of text
and audio and are answered in one pass, so asking twenty costs little more time than asking one. Only input tokens are
billed, $0.10 per million on the paid tier. Plain HTTPS over one kept-open connection is all it needs.
"""

import base64
import http.client
import io
import json
import os
import shutil
import socket
import ssl
import subprocess
import threading
import time
import wave
from dataclasses import dataclass

__all__ = [
    "PRICE_PER_TOKEN",
    "Answer",
    "Decided",
    "DecisionError",
    "GeminiDecisions",
    "audio_block",
    "check_decisions",
    "choice",
    "find_key",
    "text_block",
    "yes_no",
]

HOST = "generativelanguage.googleapis.com"
PATH = "/v1beta/decisions"
MODEL = "gemini-decision-2"
KEY_REFERENCE = "WINGSUIT_GEMINI_KEY_REF"
"""The environment variable that may hold a 1Password reference (`op://vault/item/field`) to the key, which is read
with `op` when GEMINI_API_KEY is not set."""
PRICE_PER_TOKEN = 0.10 / 1_000_000
"""Dollars per input token on the paid tier; output tokens are always 0. The free tier costs nothing, and Google may
use what it is sent."""
TIMEOUT = 2.5
"""Seconds a request may take before it counts as failed; answers come in 0.1 to 0.8 s. A spoken stop waits on it."""
NO_KEY = (
    "Gemini Decision 2 decides what you mean, and wingsuit found no key for it: set GEMINI_API_KEY, or set "
    "WINGSUIT_GEMINI_KEY_REF to the key's 1Password reference and approve 1Password when it asks"
)
OP_WAIT = 60.0
"""Seconds `op` may wait for the user to approve in the 1Password app."""
OFFLINE = f"cannot reach {HOST}, where Gemini Decision 2 decides what you mean: check the network"


class DecisionError(RuntimeError):
    """A request failed; the message says why in one line."""


@dataclass(frozen=True, kw_only=True)
class Answer:
    """One question's answer: the top value, the probability of each option, and how sure the model is."""

    value: float | str
    """The probability of yes for a yes or no question, the chosen option's key for a choice, the expected level for a
    score."""
    probabilities: dict[str, float]
    """Each option's probability; for a yes or no question, `yes` and `no`."""
    confidence: float

    @property
    def yes(self) -> float:
        """Return the probability of yes of a yes or no question."""
        return float(self.value)

    def ranked(self) -> list[tuple[str, float]]:
        """Return the options, most probable first."""
        return sorted(self.probabilities.items(), key=lambda item: -item[1])


@dataclass(frozen=True, kw_only=True)
class Decided:
    """The answers to one request, with what it cost."""

    answers: dict[str, Answer]
    tokens: int
    """Input tokens billed."""
    audio_tokens: int = 0
    ms: float = 0.0
    """Milliseconds from sending the request to reading the whole answer."""


def yes_no(instructions: str, *, yes: str = "", no: str = "") -> dict:
    """Return a yes or no question; `yes` and `no` say what each answer means when the question alone may not."""
    question: dict = {"type": "noul", "instructions": instructions}
    if yes or no:
        question["criteria"] = {"true_description": yes, "false_description": no}
    return question


def choice(instructions: str, options: dict[str, str]) -> dict:
    """Return a question that picks one of 2 to 255 `options`, each a key and when it applies ("" when the key says)."""
    return {"type": "choice", "instructions": instructions, "criteria": options}


def text_block(text: str) -> dict:
    """Return a block of text for the shared input."""
    return {"type": "text", "text": text}


def audio_block(pcm: bytes, *, rate: int = 16_000) -> dict:
    """Return a block of 16-bit mono PCM audio for the shared input, as an inline WAV file."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as recording:
        recording.setnchannels(1)
        recording.setsampwidth(2)
        recording.setframerate(rate)
        recording.writeframes(pcm)
    return {"type": "audio", "data": base64.b64encode(buffer.getvalue()).decode(), "mime_type": "audio/wav"}


class GeminiDecisions:
    """Gemini Decision 2 over one kept-open HTTPS connection, which saves the TLS handshake on every request."""

    name = "Gemini Decision 2"

    def __init__(self, key: str, *, model: str = MODEL, timeout: float = TIMEOUT) -> None:
        self._key, self._model, self._timeout = key, model, timeout
        self._lock = threading.Lock()
        self._context = ssl.create_default_context()
        self._connection: http.client.HTTPSConnection | None = None

    def decide(self, content: list[dict], questions: dict[str, dict]) -> Decided:
        """Ask `questions` about the shared input `content`; raise DecisionError with a plain reason when it fails."""
        body = json.dumps({"model": self._model, "input": content, "questions": questions})
        headers = {"x-goog-api-key": self._key, "Content-Type": "application/json", "User-Agent": "wingsuit/0.1"}
        with self._lock:
            started = time.monotonic()
            status, answer = self._post(body, headers)
            ms = (time.monotonic() - started) * 1000
        if status != http.client.OK:
            raise DecisionError(_explain(status, answer))
        return _read(json.loads(answer), ms=ms)

    def close(self) -> None:
        """Close the connection."""
        with self._lock:
            if self._connection:
                self._connection.close()
                self._connection = None

    def _post(self, body: str, headers: dict[str, str]) -> tuple[int, bytes]:
        """Send the request on the open connection, or on a new one when the old one was closed meanwhile."""
        for attempt in range(2):
            fresh = self._connection is None
            if fresh:
                self._connection = http.client.HTTPSConnection(HOST, timeout=self._timeout, context=self._context)
            try:
                self._connection.request("POST", PATH, body, headers)
                response = self._connection.getresponse()
                return response.status, response.read()
            except (OSError, http.client.HTTPException) as error:
                self._connection.close()
                self._connection = None
                # A connection the server closed while idle fails at once and is worth one fresh try; a timeout is not.
                if fresh or attempt or isinstance(error, TimeoutError):
                    reason = "it did not answer in time" if isinstance(error, TimeoutError) else type(error).__name__
                    raise DecisionError(f"{OFFLINE} ({reason})") from None
        raise DecisionError(OFFLINE)


def _read(answer: dict, *, ms: float) -> Decided:
    """Turn the API's answer into `Decided`."""
    answers = {}
    for key, raw in answer.get("answers", {}).items():
        if raw.get("type") == "noul":
            yes = float(raw["noul"])
            answers[key] = Answer(value=yes, probabilities={"yes": yes, "no": 1 - yes}, confidence=raw["confidence"])
        else:
            value = raw.get("choice", raw.get("score", ""))
            probabilities = {str(k): float(v) for k, v in raw.get("probabilities", {}).items()}
            answers[key] = Answer(value=value, probabilities=probabilities, confidence=float(raw.get("confidence", 0)))
    usage = answer.get("usage", {})
    audio = sum(part.get("tokens", 0) for part in usage.get("input_tokens_by_modality", []) if part.get("modality") == "audio")
    return Decided(answers=answers, tokens=int(usage.get("total_input_tokens", 0)), audio_tokens=audio, ms=ms)


def _explain(status: int, answer: bytes) -> str:
    """Say in one line why the API refused a request."""
    try:
        error = json.loads(answer).get("error", {})
        said = str(error.get("message") or error.get("status") or "")[:200]
    except (ValueError, AttributeError):
        said = answer[:200].decode(errors="replace")
    if status in (401, 403) or "API key" in said:
        return f"Google refused the Gemini key (HTTP {status}): check GEMINI_API_KEY"
    if status == 429:
        return f"Gemini Decision 2 is over its rate limit (HTTP 429): {said}"
    return f"Gemini Decision 2 refused the request (HTTP {status}): {said}"


def find_key(*, run: object = subprocess.run) -> tuple[str, str]:
    """Return the Gemini key and '', or '' and a line that says what to do when there is none.

    The key comes from GEMINI_API_KEY, else from 1Password through `op` once, when KEY_REFERENCE names the item, which
    may ask the user to approve in the 1Password app. A refused or dismissed approval is not asked again. The key is
    never printed or written anywhere; it stays in this process.
    """
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if key:
        return _checked(key)
    reference = os.environ.get(KEY_REFERENCE, "").strip()
    if not reference:
        return "", NO_KEY
    if not shutil.which("op"):
        return "", f"{NO_KEY} (there is no `op` command)"
    try:
        done = run(["op", "read", reference], capture_output=True, text=True, timeout=OP_WAIT, check=False)
    except subprocess.TimeoutExpired:
        return "", f"{NO_KEY} (1Password did not answer in {OP_WAIT:.0f} s)"
    except (OSError, subprocess.SubprocessError) as error:
        return "", f"{NO_KEY} ({type(error).__name__})"
    if done.returncode == 0 and done.stdout.strip():
        return _checked(done.stdout.strip())
    said = (done.stderr or "").strip().splitlines()[-1:] or ["no answer"]
    return "", f"{NO_KEY} (1Password: {said[0].rsplit(': ', 1)[-1][:160]})"


def _checked(key: str) -> tuple[str, str]:
    """Return the key, or '' and why when it holds spaces or control characters, which would end up in an error."""
    if any(character.isspace() or not character.isprintable() for character in key):
        return "", "the Gemini key holds spaces or line breaks: copy it again, as one word"
    return key, ""


def check_decisions(decisions: GeminiDecisions) -> str:
    """Ask one tiny question; return '' when the model answers, or a line that says what to do."""
    try:
        decisions.decide([text_block("ok")], {"ready": yes_no("Is this text the word ok?")})
    except DecisionError as error:
        return str(error)
    except (socket.gaierror, OSError) as error:
        return f"{OFFLINE} ({type(error).__name__})"
    except Exception as error:  # noqa: BLE001 - its text may hold the key, so only its kind is told
        return f"the decision model failed at the start ({type(error).__name__})"
    return ""
