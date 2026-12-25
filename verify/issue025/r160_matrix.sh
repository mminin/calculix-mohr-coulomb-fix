#!/bin/sh
# r160 reproducer, single-threaded with the state-logging build: stabilization
# variants. Summary to r160_matrix.txt.
R=$HOME/work/issue025_stabilize
out=$R/r160_matrix.txt; : > "$out"
for spec in "none|" "default|STABILIZE" "f1e-5|STABILIZE=1e-5" "f1e-3|STABILIZE=1e-3" \
            "tol0.01|STABILIZE, ALLSDTOL=0.01" "f1e-5adapt|STABILIZE=1e-5, ALLSDTOL"; do
  name=${spec%%|*}; params=${spec#*|}
  d=$R/r160diag/$name; rm -rf "$d"; mkdir -p "$d"; cd "$d" || exit 1
  if [ -n "$params" ]; then python3 "$R/variant.py" "$R/src/tests/data/issue020-r160.inp" job.inp "$params" > /dev/null
  else cp "$R/src/tests/data/issue020-r160.inp" job.inp; fi
  s=$(date +%s)
  env -u CCX_MC_TCUT OMP_NUM_THREADS=1 CCX_MC_TCUT_RATIO=0.2840254 timeout 30m "$R/bin/ccx-2.21-stabdiag" -i job > job.log 2>&1
  rc=$?; wall=$(( $(date +%s) - s ))
  last=$(grep -E '^ +1 +[0-9]+ +[0-9]+ ' job.sta | grep -v U | tail -1 | awk '{print $6}')
  lam=$(python3 -c "print(round(0.5726776862144468+float('${last:-0}'),6))")
  sw=$(python3 "$R/diag_switch.py" stabdiag.txt | tail -1)
  acc=$(python3 "$R/accepted_corrections.py" job.cvg job.sta)
  rat=$(tail -1 job.stab 2>/dev/null)
  echo "$name | params '$params' | rc $rc wall ${wall}s | lambda $lam | $sw | $acc | $rat" >> "$out"
done
cat "$out"
