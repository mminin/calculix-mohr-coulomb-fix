#!/bin/sh
# Checkpointed cases with an explicit verified binary and managed resumption.
# See run_cases.py --help for input/output paths and case selection.
set -eu
exec python3 "$(dirname "$0")/run_cases.py" "$@"
