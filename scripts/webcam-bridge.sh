#!/usr/bin/env bash
# Start tools/webcam_bridge.py with Windows Python, serving on the Windows side
# of the WSL network, and print the URL to pass as --teleop / --source.
# Extra arguments go to the bridge (e.g. --camera 1).
set -euo pipefail
cd "$(dirname "$0")/.."
host=$(ip route show default | awk '{print $3; exit}')
echo "webcam stream: http://${host}:8090/stream"
exec py.exe "$(wslpath -w tools/webcam_bridge.py)" --host "$host" --port 8090 "$@"
