#!/bin/bash
# MT qualification of main 89dcbee (series 0001-0033, plain --mt, CCX_MC_VISCOSITY unset), buildhost, 2026-12-23.
# usage: driver.sh SERIAL_RELEASE_CHECK_DIR   (completed 7ee1bb9 serial release check of the same patch series)
set -u
D=$(cd "$(dirname "$0")" && pwd); SER=$1; cd "$D"
step() { # step NAME LIMIT CMD...: timed phase, log NAME.log, line in phases.txt
  n=$1 l=$2; shift 2; s=$(date +%s.%N)
  timeout -k 10 "$l" "$@" > "$n.log" 2>&1; rc=$?
  echo "$n rc=$rc seconds=$(echo "$(date +%s.%N) - $s" | bc) limit=$l" >> phases.txt; return $rc; }
export JOBS=8 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset CCX_MC_VISCOSITY
date -Is > started.txt
step build-2.21 900 sh scripts/build.sh 2.21 --mt || exit 1
step build-master 900 sh scripts/build.sh master --mt || exit 1
for t in 2.21 master; do
  step reordered-$t 900 sh verify/issue029/build_reordered.sh $t "$SER/_work" reordered || exit 1
  step seeds-$t 900 sh verify/issue029/build_reordered.sh $t "$SER/_work" seeds --seed-sweep || exit 1
done
( step native-2.21 3000 python3 run_target.py 2.21 ) & a=$!
( step native-master 3000 python3 run_target.py master ) & b=$!
wait $a; wait $b
# 0033 in MT: w500_d100 crop plus a hold step, CCX_MC_VISCOSITY=1e-4, MT (4 solver threads) against serial (series 7ee1bb9 = same patches)
mkdir -p visc && gunzip -c tests/data/issue049-w500-d100.inp.gz > visc/job.inp && python3 verify/issue049/add_hold_step.py visc/job.inp visc/hold.inp 100 1
for c in serial mt; do
  mkdir -p visc/$c && cp visc/hold.inp visc/$c/job.inp
  if [ $c = serial ]; then b=$SER/_install/bin/ccx-2.21-patched; n=1; else b=$D/_install/bin/ccx-2.21-patched-mt; n=4; fi
  sha256sum "$b" > visc/$c/binary.sha256
  ( cd visc/$c && step run 900 env -i PATH="$PATH" HOME="$HOME" OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 CCX_NPROC_EQUATION_SOLVER=$n \
      CCX_MC_TCUT_RATIO=.2840254 CCX_MC_VISCOSITY=1e-4 "$b" -i job ) &
  wait $!
done
step post 3000 python3 post.py "$SER"
date -Is > finished.txt
