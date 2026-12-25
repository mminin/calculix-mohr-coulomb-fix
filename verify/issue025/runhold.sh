#!/bin/sh
# Rerun an acceptance case with an unstabilized hold step appended.
# usage: runhold.sh NAME   (uses runs/NAME/job.inp, writes runs/NAME_hold)
set -u
R=$HOME/work/issue025_stabilize
name=$1; src=$R/runs/$name; d=$R/runs/${name}_hold
mkdir -p "$d"; cd "$d" || exit 1
python3 "$R/hold_step.py" "$src/job.inp" job.inp > variant.txt 2>&1 || { echo "hold deck failed" > rc.txt; exit 1; }
ratio=$(sed -n 's/.*ratio \([0-9.]*\).*/\1/p' "$src/rc.txt")
s=$(date +%s)
env -u CCX_MC_TCUT OMP_NUM_THREADS=4 CCX_MC_TCUT_RATIO=$ratio timeout 3h nice -n 5 "$R/bin/ccx-2.21-stab" -i job > job.log 2>&1
echo "rc $? wall $(( $(date +%s) - s )) s ratio $ratio" > rc.txt
