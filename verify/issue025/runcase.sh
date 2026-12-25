#!/bin/sh
# One acceptance run. usage: runcase.sh NAME DECK RATIO "PARAMS" STEP [BIN] [CAP]
# Copies DECK with PARAMS added to the *STATIC line of STEP, runs it with the
# issue 020 environment, records rc/wall in rc.txt.
set -u
R=$HOME/work/issue025_stabilize
name=$1; deck=$2; ratio=$3; params=$4; step=$5
bin=${6:-$R/bin/ccx-2.21-stab}; cap=${7:-3h}
d=$R/runs/$name; mkdir -p "$d"; cd "$d" || exit 1
python3 "$R/variant.py" "$deck" job.inp "$params" "$step" > variant.txt 2>&1 || { echo "variant failed" > rc.txt; exit 1; }
s=$(date +%s)
env -u CCX_MC_TCUT OMP_NUM_THREADS=4 CCX_MC_TCUT_RATIO=$ratio timeout "$cap" nice -n 5 "$bin" -i job > job.log 2>&1
rc=$?
echo "rc $rc wall $(( $(date +%s) - s )) s bin $bin ratio $ratio params $params" > rc.txt
