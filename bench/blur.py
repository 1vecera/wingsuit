"""Ask the stage's Hyprland to blur what lies behind the panel, as the README tells a user to, and take it back.

`enable("rule+global")` turns Hyprland's blur on and adds the layer rule for the `wingsuit` namespace; `enable("rule")`
adds only the rule, which does nothing while blur is off. Both go to the Hyprland the environment names, so run them
inside a stage (`run.sh`), never on a real desktop. `disable()` switches the rule off again.
"""

import subprocess

RULE = (
    "wingsuit_blur = hl.layer_rule({name = 'wingsuit-blur', match = {namespace = '^wingsuit$'}, "
    "blur = true, ignore_alpha = 0.3})"
)
GLOBAL = "hl.config({decoration = {blur = {enabled = true, size = 6, passes = 3, new_optimizations = true}}})"
OFF = "if wingsuit_blur then wingsuit_blur:set_enabled(false) end; hl.config({decoration = {blur = {enabled = false}}})"


def enable(mode: str) -> None:
    """Add the rule, and with "rule+global" turn Hyprland's blur on; any other mode changes nothing."""
    if mode not in ("rule", "rule+global"):
        return
    subprocess.run(["hyprctl", "eval", RULE], check=True, capture_output=True)
    if mode == "rule+global":
        subprocess.run(["hyprctl", "eval", GLOBAL], check=True, capture_output=True)


def disable() -> None:
    """Switch the rule and the blur off."""
    subprocess.run(["hyprctl", "eval", OFF], check=False, capture_output=True)
