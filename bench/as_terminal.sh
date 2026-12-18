#!/usr/bin/env bash
# Run a command as the user's terminal would, but on the stage: STAGE=/tmp/x bench/as_terminal.sh 'cd … && uv run wingsuit …'
# The user's terminal (inside a terminal multiplexer) has WAYLAND_DISPLAY and XDG_RUNTIME_DIR but no HYPRLAND_INSTANCE_SIGNATURE. Here
# both point at the stage, DISPLAY and the session bus are cut so nothing reaches the real session, and PipeWire stays
# the real one, which the stage has none of. Secrets already in the environment stay there, off the command line.
: "${STAGE:?set STAGE to the stage directory}"
case "$STAGE" in /tmp/*) ;; *) echo "refusing: STAGE must be under /tmp" >&2; exit 1 ;; esac
unset HYPRLAND_INSTANCE_SIGNATURE HYPRLAND_CMD DISPLAY SWAYSOCK AT_SPI_BUS_ADDRESS CLAUDECODE CLAUDE_CODE_ENTRYPOINT AI_AGENT
export PIPEWIRE_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
export XDG_RUNTIME_DIR="$STAGE" WAYLAND_DISPLAY=wayland-2 DBUS_SESSION_BUS_ADDRESS=unix:path=/nonexistent
exec bash -c "$1"
