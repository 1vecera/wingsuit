#!/usr/bin/env bash
# Stop a stage that live_up.sh started: the windows on its Hyprland by their process ids, then each recorded group.
set -u
cd "$(dirname "$0")"
: "${STAGE:?set STAGE to the stage directory}"
. ./env.sh
case "$XDG_RUNTIME_DIR" in /run/user/*) echo "refusing: that is the real session" >&2; exit 1 ;; esac
. ./hypr.sh 2>/dev/null && for pid in $(hyprctl clients -j 2>/dev/null | jq -r '.[].pid'); do kill "$pid" 2>/dev/null; done
sleep .5
tac "$STAGE/pids" 2>/dev/null | while read -r pid; do kill -- "-$pid" 2>/dev/null; done
sleep .5
tac "$STAGE/pids" 2>/dev/null | while read -r pid; do kill -9 -- "-$pid" 2>/dev/null; done
: > "$STAGE/pids"
