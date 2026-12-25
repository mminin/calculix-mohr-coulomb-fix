#!/bin/sh
# Regenerate 0024 safely, preserving earlier evidence. Optional first argument:
# revision whose committed generator produced the currently committed patch.
set -eu
exec python3 "$(dirname "$0")/regen_0024.py" "$@"
