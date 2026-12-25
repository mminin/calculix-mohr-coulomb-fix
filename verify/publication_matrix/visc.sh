#!/bin/bash
# 0033 viscosity benchmark (benchmarks/viscosity.py, added in 2972e6c) from a 3ff88fd export,
# on the default and forecast binaries of the 793d09f exports. One at a time, 1 thread, 300 s each.
BD=$HOME/work/calculix-mohr-coulomb-fix-build/793d09f-pubcheck
V=$BD/visc-src; mkdir -p $V && tar xf $BD/src-3ff88fd.tar -C $V
for c in default:default/_install/bin/ccx-2.21-patched:2.21 default:default/_install/bin/ccx-master-patched:master forecast:forecast/_install/bin/ccx-2.21-patched-forecast:2.21 forecast:forecast/_install/bin/ccx-master-patched-forecast:master; do
  IFS=: read v b t <<< "$c"; s=$(date +%s.%N)
  (cd $V && env -u CCX_MC_VISCOSITY OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 timeout -k 10 300 python3 benchmarks/run.py $BD/out/visc-$v-$t patched=$BD/$b only=viscosity > $BD/logs/viscosity-$v-$t.log 2>&1); rc=$?
  echo "$v $t rc=$rc seconds=$(echo "$(date +%s.%N) - $s" | bc) sha256=$(sha256sum $BD/$b | cut -c1-64) log_sha256=$(sha256sum $BD/logs/viscosity-$v-$t.log | cut -c1-64)" >> $BD/state/viscosity.txt
done
