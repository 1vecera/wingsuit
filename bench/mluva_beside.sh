#!/usr/bin/env bash
# Show Mluva's own recording overlay on a stage, at the lower left, to compare wingsuit's panel with it:
# STAGE=/tmp/x MLUVA=/path/to/mluva bench/mluva_beside.sh "the words it hears"
# It runs from Mluva's checkout with Omarchy's installed shell modules, in a fixture under $STAGE, as Mluva's own
# overlay check does: their reads of the home folder go to a copy of the current theme, and nothing is installed.
set -u
cd "$(dirname "$0")"
: "${STAGE:?set STAGE to the stage directory}" "${MLUVA:?set MLUVA to a Mluva checkout}"
case "$STAGE" in /tmp/*) ;; *) echo "refusing: STAGE must be under /tmp" >&2; exit 1 ;; esac
fixture="$STAGE/mluva"
rm -rf "$fixture"; mkdir -p "$fixture/home/.local/state/omarchy/current/theme" "$fixture/cache"
cp -r "$MLUVA/linux/quickshell/mluva.dictation" "$fixture/"
for module in Commons Ui; do
  cp -r "/usr/share/omarchy/shell/$module" "$fixture/"
  sed -i 's/Quickshell.env("HOME")/Quickshell.env("FIXTURE_HOME")/g' "$fixture/$module"/*.qml
done
# Started with `quickshell -p`, Quickshell 0.3.2 gives a bare `Color` an empty object, while `Commons.Color` is the
# theme's; so the copies outside Commons name Omarchy's singletons by their module. The QML is otherwise unchanged.
sed -i -e 's/^import qs\.Commons$/import qs.Commons as Commons/' \
  -e 's/\(^\|[^.A-Za-z0-9_]\)\(Color\|Style\|Border\|Util\)\./\1Commons.\2./g' \
  "$fixture/Ui"/*.qml "$fixture/mluva.dictation"/*.qml
cp ~/.local/state/omarchy/current/theme/colors.toml ~/.local/state/omarchy/current/theme/shell.toml \
  "$fixture/home/.local/state/omarchy/current/theme/" 2>/dev/null
cat > "$fixture/shell.qml" <<'QML'
import QtQuick
import Quickshell
import qs.Commons
import "./mluva.dictation" as Mluva

ShellRoot {
    Mluva.RecordingOverlay {
        screen: Quickshell.screens[0]
        phase: "recording"
        elapsed: 7
        level: 0.45
        preview: Quickshell.env("MLUVA_PREVIEW")
        positionPreset: "bottom-left"
    }
}
QML
. ./env.sh
. ./hypr.sh
export FIXTURE_HOME="$fixture/home" XDG_CACHE_HOME="$fixture/cache" QT_QPA_PLATFORM=wayland MLUVA_PREVIEW="${1:-}"
setsid quickshell --no-color -p "$fixture/shell.qml" > "$fixture/quickshell.log" 2>&1 &
echo $! >> "$STAGE/pids"
echo "Mluva's overlay runs as process $!; its log is $fixture/quickshell.log"
