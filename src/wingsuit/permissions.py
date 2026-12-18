"""Say how much wingsuit may do without asking: `auto` asks before anything that sends, buys, publishes or deletes,
and `bypass` never asks, or, with its countdown, only waits a few seconds in which the user can stop it.

Both modes stop the same way: Stop in the panel, Ctrl-C in the terminal, Esc twice and, in `wingsuit live`, a spoken stop.
"""

__all__ = ["BYPASS_ANSWER", "COUNTDOWN", "COUNTDOWN_ANSWER", "MODES", "NOTICES", "RULES", "notice", "rules"]

MODES = ("auto", "bypass")
COUNTDOWN = 3.0
"""Seconds that bypass mode waits before anything that sends, buys, publishes or deletes."""
RULES = {
    "auto": "",
    "bypass": """The user chose bypass mode, so nobody answers questions: never write confirm, and do what the task asks,
also when it sends, publishes, buys or deletes. Passwords and payment details are still not yours to enter: end with
done and say what the user has to enter.""",
}
"""What the planner hears in each mode, below its own prompt, when bypass mode has no countdown."""
COUNTED_RULE = """The user chose bypass mode, so nobody answers questions, but Wingsuit waits {seconds:g} s before
anything that sends, publishes, buys or deletes, in which the user can still stop it. Write confirm and a few words
on what is about to happen right before such a step, and nothing else is ever a question; the answer comes after the
{seconds:g} s, as yes unless the user stopped it, so then write the step. Do what the task asks otherwise, without
confirm. Passwords and payment details are still not yours to enter: end with done and say what the user has to enter."""
NOTICES = {
    "auto": "Auto mode: it asks before anything that sends, buys, publishes or deletes.",
    "bypass": "Bypass mode: it never asks, also before it sends, buys, publishes or deletes.",
}
"""The line each mode starts with, in the terminal, when bypass mode has no countdown."""
COUNTED_NOTICE = (
    "Bypass mode: it never asks; before it sends, buys, publishes or deletes it counts down {seconds:g} s, "
    "and Stop ends it."
)
BYPASS_ANSWER = "yes: the user chose bypass mode, so nobody was asked; go on"
"""What a planner that asks anyway hears in bypass mode without a countdown."""
COUNTDOWN_ANSWER = "yes: the user chose bypass mode, so nobody was asked; nobody stopped it in the countdown, go on"
"""What the planner hears when a countdown ran out without a Stop."""


def rules(mode: str, countdown: float = 0.0) -> str:
    """Return what the planner hears in `mode`, with a countdown of `countdown` seconds in bypass mode when it is above 0."""
    if mode == "bypass" and countdown > 0:
        return COUNTED_RULE.format(seconds=countdown)
    return RULES[mode]


def notice(mode: str, countdown: float = 0.0) -> str:
    """Return the line that says how `mode` starts, with its countdown in bypass mode when it is above 0."""
    if mode == "bypass" and countdown > 0:
        return COUNTED_NOTICE.format(seconds=countdown)
    return NOTICES[mode]
