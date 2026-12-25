#!/bin/bash
# Plain --mt release-rule check, verify/issue029/release_mt/driver.sh with the targets run one after the
# other (4 SPOOLES threads each, 10-thread budget) and without its viscosity side check.
# usage: driver.sh SERIAL_DEFAULT_EXPORT   (completed serial default export of the same default series:
# its _work/<t>/patched/src, _work/SPOOLES.2.2 and _work/<t>/test-full-patched are the serial reference)
# Run from the mt export root with verify/issue029/release_mt/{run_target,post}.py copied there.
set -u
D=$(cd "$(dirname "$0")" && pwd); SER=$1; cd "$D"
step() { # step NAME LIMIT CMD...: timed phase, log NAME.log, line in phases.txt
  n=$1 l=$2; shift 2; s=$(date +%s.%N)
  timeout -k 10 "$l" "$@" > "$n.log" 2>&1; rc=$?
  echo "$n rc=$rc seconds=$(echo "$(date +%s.%N) - $s" | bc) limit=$l" >> phases.txt; return $rc; }
export JOBS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset CCX_MC_VISCOSITY
date -Is > started.txt
for t in 2.21 master; do
  [ -x _install/bin/ccx-$t-patched-mt ] || { step build-$t 900 sh scripts/build.sh $t --mt || exit 1; }
done
for t in 2.21 master; do
  step reordered-$t 900 sh verify/issue029/build_reordered.sh $t "$SER/_work" reordered || exit 1
  step seeds-$t 900 sh verify/issue029/build_reordered.sh $t "$SER/_work" seeds --seed-sweep || exit 1
done
step native-2.21 4500 python3 run_target.py 2.21
step native-master 4500 python3 run_target.py master
step post 4500 python3 post.py "$SER"
date -Is > finished.txt
