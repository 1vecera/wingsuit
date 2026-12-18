#!/usr/bin/env bash
# Start a private stage for `wingsuit live` like up.sh, recording each process group in $STAGE/pids for live_down.sh.
# STAGE=/tmp/x bench/live_up.sh; the host Hyprland on wayland-2 stands in for the user's desktop.
# HOST_CONFIG names its config in bench/ (host.lua by default); bench/real_up.sh starts one like an Omarchy desktop.
set -u
cd "$(dirname "$0")"
: "${STAGE:?set STAGE to a private directory such as /tmp/wslive}"
mkdir -p "$STAGE"; : > "$STAGE/pids"
setsid ./stage.sh > "$STAGE/sway.log" 2>&1 & echo $! >> "$STAGE/pids"
sleep 2; . ./env.sh
setsid python3 wlproxy.py wayland-1 wayland-px > "$STAGE/proxy.log" 2>&1 & echo $! >> "$STAGE/pids"
sleep .5
WAYLAND_DISPLAY=wayland-1 setsid wtype -s 2000000 -k Shift_L > /dev/null 2>&1 & echo $! >> "$STAGE/pids"
WAYLAND_DISPLAY=wayland-px setsid dbus-run-session -- Hyprland --config "$PWD/${HOST_CONFIG:-host.lua}" > "$STAGE/hyprhost.log" 2>&1 &
echo $! >> "$STAGE/pids"
for _ in $(seq 40); do hyprctl instances -j 2>/dev/null | grep -q '"wayland-2"' && break; sleep .1; done
hyprctl instances
