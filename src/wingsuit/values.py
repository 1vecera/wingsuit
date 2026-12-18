"""Write the values the decision model cannot: a search phrase, a web address he spells out, text he asks to have typed.

The decision model only answers closed questions. When it is sure what he wants but the value is not a run of his
own words as he said them, Claude Opus on low effort writes it from his words, as one line. A warm `claude -p` process
waits for each value, and a fresh one is started after it, so no value sees the ones before.
"""

import threading
from collections.abc import Sequence

from wingsuit.driver import Brain, Claude
from wingsuit.settings import CLAUDE

__all__ = ["PROMPT", "ClaudeWriter"]

PROMPT = """You write one value for a voice assistant on a Linux desktop, from what the user said aloud.
The words come from speech recognition: they may hold small errors, fillers, restarts and repeated words.
Answer with the value alone, on one line: no quotes, no comment, no markdown."""
WANTS = {
    "search": "Write the phrase to search for, as he would type it into a search box.",
    "open address": "Write the web address he means, such as www.seznam.cz or github.com/hyprwm, without spaces.",
    "type": "Write the text he wants typed, as he wants it to read, in his language, with punctuation and without "
    "the words that ask for it. Leave out his fillers, restarts and repeated words.",
    "open file": "Write the name of the file or folder he means, as it would be written on disk, without a path.",
}


class ClaudeWriter:
    """Claude on the user's subscription, one warm process per value."""

    def __init__(self, *, model: str = "opus", effort: str = "low", command: Sequence[str] = CLAUDE) -> None:
        self._model, self._effort, self._command = model, effort, command
        self._spare: Brain | None = None
        self._ready = threading.Event()
        self._warm()

    def write(self, words: str, kind: str, before: str = "") -> str:
        """Return the value of `kind` that `words` ask for: `search`, `open address`, `type` or `open file`.

        `before` is what he said just before, which already ran; the words may go on with it, as "for the weekend"
        goes on with "search for weather in Prague".
        """
        self._ready.wait(timeout=30)
        brain, self._spare = self._spare, None
        self._warm()
        if brain is None:
            raise RuntimeError("Claude did not start")
        try:
            said = f"He said: “{words}”\n"
            if before:
                said += f"Just before, he had said “{before}”, which already ran; use it only if these words go on with it.\n"
            lines = [line.strip() for line in brain.lines(f"{said}{WANTS[kind]}") if line.strip()]
        finally:
            threading.Thread(target=brain.close, name="writer-close", daemon=True).start()
        return " ".join(lines) if kind == "type" else (lines[0] if lines else "")

    def close(self) -> None:
        """Close the spare process."""
        self._ready.wait(timeout=10)
        if self._spare:
            self._spare.close()

    def _warm(self) -> None:
        self._ready.clear()

        def make() -> None:
            try:
                self._spare = Claude(PROMPT, model=self._model, effort=self._effort, command=self._command)
            except Exception:  # noqa: BLE001 - write() says Claude did not start
                self._spare = None
            finally:
                self._ready.set()

        threading.Thread(target=make, name="writer-warm", daemon=True).start()
