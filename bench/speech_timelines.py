"""Hear each bench recording once through the gate and one speech provider, and keep what came back when.

`uv run python bench/speech_timelines.py PROVIDER OUT.json [--workers N] [--silence S] [--no-keyterms] [NAME ...]`

PROVIDER is `scribe` (scribe_v3_live) or `mai` (MAI-Transcribe-2-Streaming). Each recording of `tmp/utterances` plays in
real time as `wingsuit live` hears the microphone, through the same gate, English, a commit after `--silence` seconds
(0.3) of silence. For each recording it writes every transcript with the seconds since the recording began, when the
gate last heard a voice, where the speech really ends and how many seconds of audio went to the service; the format
`decide_timelines.py` writes, plus those seconds and `opened_ms`, so that `decide_replay.py` replays either file.
`--workers N` plays N recordings at a time, each with its own session; one by default, as one session is how it runs.
Needs ELEVENLABS_API_KEY or ELEVEN_LABS_STT_TOKEN for scribe, and the Azure key (see `wingsuit.mai`) for mai.
"""

import argparse
import json
import threading
import time
from pathlib import Path

from wingsuit.mai import Mai, read_azure_key
from wingsuit.speech import CHUNK_MS, Gate, Heard, Scribe, play_file, read_key, speech_end

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "tmp/utterances"
KEYTERMS = ("Hyprland", "Omarchy", "GitHub", "YouTube", "Wikipedia", "Chromium", "Firefox", "Seznam")
AFTER = 5.0
"""Seconds of silence heard after each recording, so that the replays can ask while a silence lasts."""
LEAD = 1.0
"""Seconds of silence before each recording, as the microphone hears the room before he speaks."""


def open_provider(provider: str, on_heard, *, silence: float, keyterms: tuple[str, ...]):
    """Return the speech provider `provider`, ready for chunks, as `wingsuit live` makes it."""
    if provider == "scribe":
        return Scribe(
            read_key(), on_heard=on_heard, model="scribe_v3_live", language="en", commit="vad", silence=silence,
            keyterms=keyterms,
        )
    return Mai(read_azure_key(), on_heard=on_heard, language="en", silence=silence)


def capture(provider: str, names: list[str], *, silence: float, keyterms: tuple[str, ...]) -> list[dict]:
    """Play the recordings `names` one after another through one gate and one session."""
    rows: list[dict] = []
    events: list[tuple[float, Heard]] = []
    service = open_provider(
        provider, lambda heard: events.append((time.monotonic(), heard)), silence=silence, keyterms=keyterms
    )
    gate = Gate(service.send)
    for name in names:
        path = AUDIO / f"{name}.wav"
        voices: list[tuple[float, float]] = []
        first, sent = len(events), gate.sent
        holder: dict[str, float] = {}

        def feed(pcm: bytes, at: float, voices=voices, holder=holder) -> None:
            before = gate.voice_at
            gate.feed(pcm, at)
            if gate.voice_at != before and gate.voice_at is not None:
                voices.append((round(at - holder["started"], 3), round(gate.voice_at - holder["started"], 3)))

        holder["started"] = time.monotonic() + LEAD
        started = play_file(path, feed, silence_before=LEAD, silence_after=AFTER)
        heard = [
            {"t": round(at - started, 3), "text": h.text, "final": h.final, "segment": h.segment}
            for at, h in events[first:]
            if h.segment >= 0
        ]
        notes = [h.text for _, h in events[first:] if h.segment < 0]
        rows.append(
            {
                "name": name,
                "end": round(speech_end(path), 3),
                "heard": heard,
                "voices": voices,
                "sent_s": round((gate.sent - sent) * CHUNK_MS / 1000, 2),
                "notes": notes,
            }
        )
        last = heard[-1]["text"] if heard else ""
        print(f"{name}: end {rows[-1]['end']:.2f} s, {len(heard)} transcripts: {last}", flush=True)
    rows[0]["opened_ms"] = [round(ms) for ms in service.opened_ms]
    service.close()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("provider", choices=("scribe", "mai"))
    parser.add_argument("out", type=Path)
    parser.add_argument("names", nargs="*")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--silence", type=float, default=0.3)
    parser.add_argument("--no-keyterms", action="store_true")
    arguments = parser.parse_args()
    names = arguments.names or sorted(path.stem for path in AUDIO.glob("*.wav") if path.stem != "idle")
    terms = () if arguments.no_keyterms else KEYTERMS
    shares = [names[i :: arguments.workers] for i in range(arguments.workers)]
    results: list[list[dict]] = [[] for _ in shares]
    threads = [
        threading.Thread(
            target=lambda i=i: results[i].extend(capture(arguments.provider, shares[i], silence=arguments.silence, keyterms=terms))
        )
        for i in range(len(shares))
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    rows = sorted((row for part in results for row in part), key=lambda row: row["name"])
    arguments.out.parent.mkdir(parents=True, exist_ok=True)
    arguments.out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
