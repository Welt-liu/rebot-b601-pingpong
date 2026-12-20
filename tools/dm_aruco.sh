#!/usr/bin/env bash
# Camera side only. The original six-axis monitor publishes to a one-way socket.
set -euo pipefail
cd "$(dirname "$0")/.."
export REBOT_ARM=dm OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$PWD/tools:$PWD/source"
if [[ "${1:-}" == joint ]]; then
    shift
    exec .venv/bin/python -u -B tools/dm_aruco_joint.py "$@"
fi
exec .venv/bin/python -u -B tools/dm_aruco.py "$@"
