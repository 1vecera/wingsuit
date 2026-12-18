#!/usr/bin/env bash
# Film one task script on the agent desktop: filmed.sh OUT.mp4 script.py args
cd "$(dirname "$0")"; out=$1; shift; st=${STAGE:-/tmp/sdrt}/agentdesk/state.json
./run.sh -c 'import os,subprocess; subprocess.run(["python3","-B",os.path.expanduser("~/.local/share/omarchy-computer-use/bin/agentdesk"),"start"],check=True)' >/dev/null
sock=$(jq -r .socket "$st"); ./run.sh record.py "$sock" "$out" & sleep 1; rec=$!
./run.sh "$@"; sleep 1; kill -TERM $rec; wait $rec
