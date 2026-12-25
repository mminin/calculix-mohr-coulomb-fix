#!/bin/bash
# Issue 027 acceptance reruns (2026-12-11), on buildhost: case A and the 015 deck through *STATIC, RELAXATION with
# the fixed 0024, release step split into 20 restartable steps of 0.05 (issue 028), one increment per step
# (initial increment raised 0.02 -> 0.05, the old runs' maximum), so a stop loses at most one increment (~5 h).
# Resume after a stop: verify/issue028/resume.sh DIR lc BINARY.
# usage: accept_runs.sh BINARY SPLIT_RELEASE_PY OUTDIR
set -u
B=$1; SPLIT=$2; A=$3
C=~/work/issue023_relaxation/cases
mkdir -p $A; sha256sum $B > $A/SHA256
for spec in A_W800_D50_k01_staged:0.2840254 issue015_assoc:0.2807956; do
  c=${spec%%:*}; r=${spec##*:}; d=$A/$c; mkdir -p $d
  sed 's/^0\.02, 1\., 1e-6, 0\.05$/0.05, 1., 1e-6, 0.05/' $C/$c/lc.inp > $d/full.inp
  [ "$(grep -c '^0\.05, 1\., 1e-6, 0\.05$' $d/full.inp)" = 1 ] || { echo "$c: card edit failed"; continue; }
  python3 $SPLIT $d/full.inp $d/lc.inp 20 || { echo "$c: split failed"; continue; }
  ( cd $d && s=$(date +%s); env -u CCX_MC_TCUT OMP_NUM_THREADS=4 CCX_MC_TCUT_RATIO=$r nice -n 10 $B lc > lc.log 2>&1
    echo "rc $? wall $(( $(date +%s) - s ))" > rc.txt ) &
done
wait
