#!/bin/bash
# Forecast+MT (--forecast --mt) release-rule check, adapted from verify/issue029/release_mt/driver.sh.
# usage: driver.sh FORECAST_EXPORT   (completed serial --forecast export of the same commit: its
# _work/<t>/patched-forecast/src and _work/<t>/test-full-patched are the serial reference)
# Run from the fmt export root with run_target.py and post.py copied there. Targets run one
# after the other (4 SPOOLES threads each) to stay inside a 10-thread budget.
set -u
D=$(cd "$(dirname "$0")" && pwd); SER=$1; cd "$D"
step() { # step NAME LIMIT CMD...: timed phase, log NAME.log, line in phases.txt
  n=$1 l=$2; shift 2; s=$(date +%s.%N)
  timeout -k 10 "$l" "$@" > "$n.log" 2>&1; rc=$?
  echo "$n rc=$rc seconds=$(echo "$(date +%s.%N) - $s" | bc) limit=$l" >> phases.txt; return $rc; }
export JOBS=4 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset CCX_MC_VISCOSITY
date -Is > started.txt
step build-2.21 900 sh scripts/build.sh 2.21 --forecast --mt || exit 1
step build-master 900 sh scripts/build.sh master --forecast --mt || exit 1
# Serial elimination-order controls from the serial forecast source (build_reordered.sh reads <work>/<t>/patched/src)
mkdir -p rwork/2.21 rwork/master
ln -sfn "$SER/_work/SPOOLES.2.2" rwork/SPOOLES.2.2
for t in 2.21 master; do
  ln -sfn "$SER/_work/$t/patched-forecast" rwork/$t/patched
  step reordered-$t 900 sh verify/issue029/build_reordered.sh $t rwork reordered || exit 1
  step seeds-$t 900 sh verify/issue029/build_reordered.sh $t rwork seeds --seed-sweep || exit 1
done
step native-2.21 4500 python3 run_target.py 2.21
step native-master 4500 python3 run_target.py master
step post 4500 python3 post.py "$SER"
date -Is > finished.txt
