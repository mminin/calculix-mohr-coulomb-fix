#!/bin/sh
# Invoked by upstream test/compare through test.sh. Record each solver's status;
# compare itself continues after solver failures and does not propagate them.
set -eu
status=0
if rm -f "$1.dat" "$1.frd" "$1.mtx"; then
    "$CCX_BINARY" "$@" || status=$?
else
    status=$?
fi
printf '%s %s\n' "$1" "$status" >> "$CCX_INVOCATIONS"
exit "$status"
