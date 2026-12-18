#!/usr/bin/env bash
# Start a private stage whose Hyprland is made like an Omarchy desktop (bench/real.lua): 3840x2400 at scale 2.
# STAGE=/tmp/x bench/real_up.sh; stop it with bench/live_down.sh. The host Hyprland is on wayland-2 of $STAGE.
# Chromium there takes the user's own flags but keeps passwords in its profile: the stage's private session bus starts a
# keyring nobody unlocks, and Chromium waits on it with an empty window, which an unlocked desktop never does.
cd "$(dirname "$0")"
: "${STAGE:?set STAGE to a private directory such as /tmp/wsreal}"
mkdir -p "$STAGE/cfg"
sed 's/^--password-store=.*/--password-store=basic/' ~/.config/chromium-flags.conf > "$STAGE/cfg/chromium-flags.conf" 2>/dev/null \
  || echo "--password-store=basic" > "$STAGE/cfg/chromium-flags.conf"
grep -q '^--password-store=' "$STAGE/cfg/chromium-flags.conf" || echo "--password-store=basic" >> "$STAGE/cfg/chromium-flags.conf"
export REAL_SCALE=${REAL_SCALE:-2}  # 1 for the same desktop at 1920x1200, scale 1
STAGE_OUTPUT=$((1920 * REAL_SCALE))x$((1200 * REAL_SCALE)) STAGE_BORDERLESS=1 HOST_CONFIG=real.lua exec ./live_up.sh
