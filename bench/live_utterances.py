"""The spoken requests of the live bench, and how to render them as 16 kHz WAV files with macOS `say`.

`live_utterances.py render HOST DIR [NAME ...]` renders them on HOST over ssh into DIR here. Zuzana, a Czech voice,
reads the English, which gives it a Czech accent, as a Czech speaker's English has; Samantha and Daniel (a British voice) speak some of the rest.
`[[slnc N]]` is a pause of N ms inside the words. Real dictations, measured from their levels only, pause for
0.5 s at the median, 1.35 s at the 75th percentile and 3.5 s at the 90th, so the dictation here pauses 0.4 to 2.5 s
in the middle of sentences, with fillers, restarts and repeated words.

Groups, by the first letter of the name:
- `r`: the earlier fifteen requests, now in English;
- `d`: dictation and long requests, which must never be cut off, and `e` four of them in a clear voice;
- `x`: talk in the room that is not for the computer, which must start nothing;
- `s`: selecting things on the screen and windows;
- `c`: a request that sounds complete, a pause, then more of it ("Open the terminal. … And type l s."), which must
  not be acted on at the pause either.
"""

import subprocess
import sys
from pathlib import Path

UTTERANCES = [
    ("r01", "Zuzana", "Open the terminal."),
    ("r02", "Samantha", "Switch to the browser."),
    ("r03", "Zuzana", "Open Wikipedia."),
    ("r04", "Daniel", "Scroll down."),
    ("r05", "Samantha", "Search for weather in Prague."),
    ("r06", "Zuzana", "Open the file invoice."),
    ("r07", "Samantha", "Open GitHub and search for Hyprland."),
    ("r08", "Zuzana", "Switch to the terminal. [[slnc 1200]] No, the browser."),
    ("r09", "Samantha", "Open a new terminal."),
    ("r10", "Samantha", "Switch to the terminal."),
    ("r11", "Zuzana", "No, the other one."),
    ("r12", "Samantha", "Click the first link."),
    ("r13", "Zuzana", "Click the first link [[slnc 700]] stop."),
    ("r14", "Samantha", "What's the weather like in Brno tomorrow?"),
    ("r15", "Zuzana", "Play some music on YouTube."),
    ("d01", "Zuzana", ("Write [[slnc 900]] Hi Peter, [[slnc 1400]] I will be, um, [[slnc 800]] I will be a little bit "
     "late today because the, the train is [[slnc 1200]] is delayed again.")),
    ("d02", "Zuzana", ("Type the following. [[slnc 600]] We should, we should meet [[slnc 2000]] on Thursday or maybe "
     "Friday, [[slnc 700]] it depends on, uh, [[slnc 1500]] on when Martin is back from Brno.")),
    ("d03", "Zuzana", ("Write this down. [[slnc 800]] The recommender has three parts. [[slnc 1500]] First, uh, we "
     "collect what people watched [[slnc 1000]] in the last, the last thirty days. [[slnc 2300]] Then we, we score "
     "every title [[slnc 900]] against the profile of the user, [[slnc 1800]] and in the end we, um, we mix in some "
     "new titles so that [[slnc 1200]] so that the list does not get boring.")),
    ("d04", "Zuzana", ("Search for [[slnc 1100]] um [[slnc 700]] cheap flights from Prague to [[slnc 1600]] to Lisbon "
     "in, in March.")),
    ("d05", "Daniel", ("Open the, the, um [[slnc 1300]] the browser and then [[slnc 900]] and go to, uh, "
     "[[slnc 2500]] the Hyprland wiki.")),
    ("d06", "Zuzana", ("So I want to [[slnc 1000]] I want to write an email to Jana that [[slnc 1800]] that the meeting "
     "is moved to, uh, [[slnc 1200]] to Wednesday at ten.")),
    ("d07", "Zuzana", ("Type [[slnc 500]] okay so the result is that, that the model [[slnc 2200]] the new model is "
     "about, um, [[slnc 900]] five percent better [[slnc 1400]] on the, on the test set.")),
    ("d08", "Zuzana", "Open the address [[slnc 600]] w, w, w, [[slnc 400]] dot seznam [[slnc 500]] dot c, z."),
    ("d09", "Samantha", "Go to [[slnc 500]] g, i, t, h, u, b [[slnc 700]] dot com [[slnc 600]] slash hyprwm."),
    ("d10", "Zuzana", "Find me the, um, [[slnc 1500]] the file with the [[slnc 1100]] with the invoice."),
    ("e01", "Daniel", ("Write [[slnc 900]] Hi Peter, [[slnc 1400]] I will be, um, [[slnc 800]] I will be a little bit "
     "late today because the, the train is [[slnc 1200]] is delayed again.")),
    ("e03", "Samantha", ("Write this down. [[slnc 800]] The recommender has three parts. [[slnc 1500]] First, uh, we "
     "collect what people watched [[slnc 1000]] in the last, the last thirty days. [[slnc 2300]] Then we, we score "
     "every title [[slnc 900]] against the profile of the user, [[slnc 1800]] and in the end we, um, we mix in some "
     "new titles so that [[slnc 1200]] so that the list does not get boring.")),
    ("e06", "Moira", ("So I want to [[slnc 1000]] I want to write an email to Jana that [[slnc 1800]] that the meeting "
     "is moved to, uh, [[slnc 1200]] to Wednesday at ten.")),
    ("e07", "Daniel", ("Type [[slnc 500]] okay so the result is that, that the model [[slnc 2200]] the new model is "
     "about, um, [[slnc 900]] five percent better [[slnc 1400]] on the, on the test set.")),
    ("x01", "Samantha", "Honey, do you want some tea? I'm making some anyway."),
    ("x02", "Zuzana", "Yeah, yeah, I will call you back in, in five minutes, I'm just, I'm in the middle of something."),
    ("x03", "Zuzana", "Hmm, where did I put, [[slnc 800]] where did I put my keys?"),
    ("x04", "Daniel", "Can you pass me the charger, please?"),
    ("x05", "Zuzana", "It says here that the train leaves at, at six forty from the main station."),
    ("s01", "Zuzana", "Select the second result."),
    ("s02", "Samantha", "Select this paragraph."),
    ("s03", "Zuzana", "Switch to the other window."),
    ("s04", "Zuzana", "Select the, um, [[slnc 800]] the whole first paragraph and copy it."),
    ("c01", "Zuzana", "Open the terminal. [[slnc 800]] And type l s."),
    ("c02", "Samantha", "Open the terminal [[slnc 600]] and type l s."),
    ("c03", "Daniel", "Switch to the browser [[slnc 1000]] and search for Hyprland key bindings."),
    ("c04", "Zuzana", "Open Wikipedia. [[slnc 1200]] And find the page about Prague."),
    ("c05", "Samantha", "Search for weather in Prague [[slnc 1400]] for the weekend."),
    ("c06", "Daniel", "Open a new terminal [[slnc 900]] in the code folder."),
]
"""Name, voice and words of each request."""


def render(host: str, directory: Path, names: list[str]) -> None:
    """Render the utterances called `names`, or all, on `host` into `directory` as mono 16-bit 16 kHz WAV."""
    remote = "/tmp/wingsuit-utterances"
    commands = [f"rm -rf {remote} && mkdir -p {remote}"]
    for name, voice, words in UTTERANCES:
        if names and name not in names:
            continue
        quoted = words.replace("'", "'\\''")
        commands.append(f"say -v {voice} --data-format=LEI16@16000 -o {remote}/{name}.wav '{quoted}'")
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, " && ".join(commands)], check=True, timeout=300)
    directory.mkdir(parents=True, exist_ok=True)
    subprocess.run(["scp", "-q", f"{host}:{remote}/*.wav", str(directory)], check=True, timeout=120)
    subprocess.run(["ssh", "-o", "BatchMode=yes", host, f"rm -rf {remote}"], check=True, timeout=30)


if __name__ == "__main__" and sys.argv[1:2] == ["render"]:
    render(sys.argv[2], Path(sys.argv[3]), sys.argv[4:])
