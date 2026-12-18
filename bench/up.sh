#!/usr/bin/env bash
cd "$(dirname "$0")"; (setsid ./stage.sh > sway.log 2>&1 &); sleep 2; . ./env.sh
(setsid python3 wlproxy.py wayland-1 wayland-px > proxy.log 2>&1 &); sleep .5
(WAYLAND_DISPLAY=wayland-1 setsid wtype -s 2000000 -k Shift_L >/dev/null 2>&1 &)  # a keyboard on the seat, which agentdesk needs
(WAYLAND_DISPLAY=wayland-px setsid dbus-run-session -- Hyprland --config "$PWD/host.lua" > hyprhost.log 2>&1 &); sleep 4
hyprctl instances
