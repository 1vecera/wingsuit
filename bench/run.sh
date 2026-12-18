#!/usr/bin/env bash
# Run a bench script inside the private stage, as a client of its "host" Hyprland: STAGE=/tmp/x PORT=n ./run.sh script.py args
cd "$(dirname "$0")"; . ./env.sh
export HYPRLAND_INSTANCE_SIGNATURE=$(hyprctl instances -j | jq -r '.[] | select(.wl_socket == "wayland-2").instance')
export WAYLAND_DISPLAY=wayland-2 PYTHONPATH=../src
export PATH=$PATH:$HOME/.local/bin
exec ../.venv/bin/python "$@"
