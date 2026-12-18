#!/usr/bin/env bash
# Hit each failure a first-time user can meet, on the stage, with the README's commands; print what each one says.
# STAGE=/tmp/x bench/first_time.sh [NAME ...], from an interactive shell that has the Scribe key, such as
# zsh -ic; it calls as_terminal.sh itself.
# Each scenario runs from the checkout as `uv run wingsuit …` and ends within a few seconds.
cd "$(dirname "$0")/.."
: "${STAGE:?set STAGE to the stage directory}"
CHECKOUT=$PWD
SPEECH=${SPEECH:-$CHECKOUT/tmp/utterances/u01.wav}
TASK='open the booking form'
NOCLAUDE=$STAGE/noclaude-bin NOPW=$STAGE/nopw-bin
mkdir -p "$NOCLAUDE" "$NOPW"
for tool in /usr/bin/*; do
  [ "${tool##*/}" = claude ] || ln -sf "$tool" "$NOCLAUDE/"
  [ "${tool##*/}" = pw-record ] || ln -sf "$tool" "$NOPW/"
done
ln -sf "$HOME/.local/bin/claude" "$NOPW/claude"

run() {  # NAME COMMAND...: print the scenario, the command as typed, its output and exit code
  local name=$1; shift
  printf '\n### %s\n$ %s\n' "$name" "$*"
  STAGE=$STAGE bench/as_terminal.sh "cd $CHECKOUT && $*" 2>&1 | tail -6
  printf '(exit %s)\n' "${PIPESTATUS[0]}"
}

want() { [ ${#NAMES[@]} -eq 0 ] || [[ " ${NAMES[*]} " == *" $1 "* ]]; }
NAMES=("$@")
want no-key && run no-key 'env -u ELEVENLABS_API_KEY -u ELEVEN_LABS_STT_TOKEN uv run wingsuit live --language cs,en'
want wrong-key && run wrong-key "ELEVENLABS_API_KEY=not-a-real-key timeout -s INT 20 uv run wingsuit live --language cs,en --play $SPEECH"
want no-microphone && run no-microphone 'PIPEWIRE_RUNTIME_DIR=/nonexistent timeout -s INT 10 uv run wingsuit live --language cs,en'
want no-pw-record && run no-pw-record "PATH=$NOPW timeout -s INT 10 uv run wingsuit live --language cs,en"
want not-hyprland && run not-hyprland 'WAYLAND_DISPLAY=wayland-1 timeout -s INT 10 uv run wingsuit live --language cs,en'
want no-wayland && run no-wayland "env -u WAYLAND_DISPLAY timeout 20 uv run wingsuit --no-check '$TASK'"
want no-planner && run no-planner "PATH=$NOCLAUDE timeout 20 uv run wingsuit --no-check '$TASK'"
want no-planner-live && run no-planner-live "PATH=$NOCLAUDE timeout -s INT 15 uv run wingsuit live --language cs,en --play $SPEECH"
want no-network && run no-network "unshare -rn timeout 60 uv run --offline wingsuit --no-check '$TASK'"
want no-network-live && run no-network-live "unshare -rn timeout -s INT 20 uv run --offline wingsuit live --language cs,en --play $SPEECH"
exit 0
