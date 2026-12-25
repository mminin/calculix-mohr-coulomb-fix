#!/bin/sh
# Run the benchmarks in benchmarks/ with the patched binary, and the negative controls
# with the stock binary if it was built (scripts/build.sh <target> --stock).
# Needs python3 with numpy. Extra arguments go to benchmarks/run.py, e.g. only=state,nlgeom.
set -eu
USAGE_EXTRA="[only=<name>,...]"
. "$(dirname "$0")/common.sh"
target_arg "$@"
shift

bin=$INSTALL/bin/ccx-$target-patched
[ -x "$bin" ] || { echo "$bin not found; run scripts/build.sh $target first" >&2; exit 1; }
set -- "patched=$bin" "$@"
[ -x "$INSTALL/bin/ccx-$target-stock" ] && set -- "$@" "stock=$INSTALL/bin/ccx-$target-stock"
python3 "$ROOT/benchmarks/run.py" "$WORK/$target/benchmarks" "$@"
