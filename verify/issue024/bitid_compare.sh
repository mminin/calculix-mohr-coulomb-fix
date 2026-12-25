#!/bin/bash
# flag-absent regression: through-0023 binary vs 0025 binary, byte comparison of dat/cvg/frd(no date)
B=~/work/issue022_hyperbolic/build2
cd ~/work/issue024_abaqus/bitid
for t in master 2.21; do
  for v in old new; do
    d=$t-$v; rm -rf $d; mkdir -p $d
    if [ $v = old ]; then bin=$B/_install/bin/ccx-$t-patched; else bin=~/work/issue024_abaqus/bin/ccx-$t-0025; fi
    cp $B/_work/$t/patched/test/mohr[1-6].inp $d/ 2>/dev/null
    cp ~/work/issue024_abaqus/repo/../../issue020_minimal/shrink/r160/job.inp $d/r160.inp
    (cd $d && for j in mohr1 mohr2 mohr3 mohr4 mohr5 mohr6; do env -u CCX_MC_TCUT -u CCX_MC_TCUT_RATIO OMP_NUM_THREADS=1 $bin $j > $j.log 2>&1; echo $? > $j.rc; done
     env -u CCX_MC_TCUT OMP_NUM_THREADS=4 CCX_MC_TCUT_RATIO=0.2840254 timeout 600 $bin r160 > r160.log 2>&1; echo $? > r160.rc)
  done
  for j in mohr1 mohr2 mohr3 mohr4 mohr5 mohr6 r160; do
    s=same
    cmp -s $t-old/$j.dat $t-new/$j.dat || s="dat-differs"
    cmp -s $t-old/$j.cvg $t-new/$j.cvg || s="$s cvg-differs"
    diff -q <(grep -v "^    1UDATE\|^    1UTIME" $t-old/$j.frd) <(grep -v "^    1UDATE\|^    1UTIME" $t-new/$j.frd) >/dev/null || s="$s frd-differs"
    echo "$t $j rc $(cat $t-old/$j.rc)/$(cat $t-new/$j.rc) $s"
  done
done
