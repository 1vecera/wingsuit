"""The `wingsuit` command: `wingsuit live` listens and acts on speech, `wingsuit "task"` does one task, and
`wingsuit replay FILE` shows a recorded live session again, and `wingsuit latency` says how long it took to act."""

import sys

from wingsuit import cli, latency, replay, voice

__all__ = ["main"]


def main(argv: list[str] | None = None) -> int:
    """Run `wingsuit live` when the first word is `live`, else do the task given in words."""
    arguments = sys.argv[1:] if argv is None else argv
    if arguments[:1] == ["live"]:
        return voice.main(arguments)
    if arguments[:1] == ["replay"]:
        return replay.main(arguments[1:])
    if arguments[:1] == ["latency"]:
        return latency.main(arguments[1:])
    return cli.main(arguments)
