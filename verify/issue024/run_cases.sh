#!/bin/bash
# issue 024: case A-D load-control decks with *MOHR COULOMB, ECCENTRICITY=0.1 (2.21, 3 h cap)
R=~/work/riks_20261129/runs
B=~/work/issue024_abaqus/bin/ccx-2.21-0025
cd ~/work/issue024_abaqus/cases
for spec in A_W800_D50_k01_staged:0.2840254 B_W800_D100_k01_staged:0.2833651 C_W800_D200_k01_staged:0.2807956 D_W1000_D100_k01_eps-3e-4:0.2833651; do
  c=${spec%%:*}; r=${spec##*:}
  mkdir -p $c
  sed "s/^\*MOHR COULOMB$/*MOHR COULOMB, ECCENTRICITY=0.1/" $R/$c/lc.inp > $c/lc.inp
  ( cd $c && s=$(date +%s); env -u CCX_MC_TCUT OMP_NUM_THREADS=4 CCX_MC_TCUT_RATIO=$r timeout 3h $B lc > lc.log 2>&1; echo "rc $? wall $(( $(date +%s) - s ))" > rc.txt ) &
done
wait
