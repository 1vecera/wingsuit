"""Hear each bench recording once through the gate and Scribe, and keep what came back when, for replays.

`uv run python bench/decide_timelines.py OUT.json [NAME ...]` plays each recording of `tmp/utterances` in real time, as
`wingsuit live` hears the microphone (English, scribe_v3_live, a commit after 0.3 s of silence), and writes for each:
every transcript with the seconds since the recording began, when the gate last heard a voice, and where the speech
really ends. Four recordings play at a time, each with its own Scribe session. Needs ELEVENLABS_API_KEY.
"""

import json
import sys
import threading
import time
from pathlib import Path

from wingsuit.speech import Gate, Heard, Scribe, play_file, read_key, speech_end

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "tmp/utterances"
KEYTERMS = ("Hyprland", "Omarchy", "GitHub", "YouTube", "Wikipedia", "Chromium", "Firefox", "Seznam")
AFTER = 5.0
"""Seconds of silence heard after each recording, so that the replays can ask while a silence lasts."""
LEAD = 1.0
"""Seconds of silence before each recording, as the microphone hears the room before he speaks."""
WORKERS = 4


def capture(names: list[str]) -> list[dict]:
    """Play the recordings `names` one after another through one gate and one Scribe session."""
    rows: list[dict] = []
    events: list[tuple[float, Heard]] = []
    scribe = Scribe(read_key(), on_heard=lambda heard: events.append((time.monotonic(), heard)), model="scribe_v3_live",
                    language="en", commit="vad", silence=0.3, keyterms=KEYTERMS)
    gate = Gate(scribe.send)
    for name in names:
        path = AUDIO / f"{name}.wav"
        voices: list[tuple[float, float]] = []
        first = len(events)
        holder: dict[str, float] = {}

        def feed(pcm: bytes, at: float, voices=voices, holder=holder) -> None:
            before = gate.voice_at
            gate.feed(pcm, at)
            if gate.voice_at != before and gate.voice_at is not None:
                voices.append((round(at - holder["started"], 3), round(gate.voice_at - holder["started"], 3)))

        holder["started"] = time.monotonic() + LEAD
        started = play_file(path, lambda pcm, at: feed(pcm, at), silence_before=LEAD, silence_after=AFTER)
        heard = [
            {"t": round(at - started, 3), "text": h.text, "final": h.final, "segment": h.segment}
            for at, h in events[first:]
            if h.segment >= 0
        ]
        rows.append({"name": name, "end": round(speech_end(path), 3), "heard": heard, "voices": voices})
        print(f"{name}: end {rows[-1]['end']:.2f} s, {len(heard)} transcripts: {heard[-1]['text'] if heard else ''}", flush=True)
    scribe.close()
    return rows


def main() -> None:
    out = Path(sys.argv[1])
    names = sys.argv[2:] or sorted(path.stem for path in AUDIO.glob("*.wav"))
    shares = [names[i::WORKERS] for i in range(WORKERS)]
    results: list[list[dict]] = [[] for _ in shares]
    threads = [threading.Thread(target=lambda i=i: results[i].extend(capture(shares[i]))) for i in range(len(shares))]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    rows = sorted((row for part in results for row in part), key=lambda row: row["name"])
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
