#!/bin/sh
# Check the patched binary against the independent reference in verify/
# (and the stock binary too, if it was built with scripts/build.sh <target> --stock).
# Needs python3 with numpy.
set -eu
USAGE_EXTRA=
. "$(dirname "$0")/common.sh"
target_arg "$@"

set -- "patched=$INSTALL/bin/ccx-$target-patched"
[ -x "$INSTALL/bin/ccx-$target-stock" ] && set -- "$@" "stock=$INSTALL/bin/ccx-$target-stock"
python3 "$ROOT/verify/element.py" "$WORK/$target/verify" "$@"
# Patch 0033 (CCX_MC_VISCOSITY): stress, state and tangent of the viscous mixture at 4,000 material points.
python3 "$ROOT/verify/check_viscosity_point.py" "$WORK/$target/patched/src" "$target" > "$WORK/$target/verify/viscosity-point.json"
echo "viscosity point check passed ($WORK/$target/verify/viscosity-point.json)"
