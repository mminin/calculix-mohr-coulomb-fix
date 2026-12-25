#!/bin/sh
# usage: resume.sh RUN_DIR JOB BINARY
# Inherit the original solver environment, including CCX_MC_TCUT_RATIO.
set -eu
exec python3 "$(dirname "$0")/resume.py" "$@"
