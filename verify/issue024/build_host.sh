#!/bin/sh
# build one target from ./TARGET/src (flags as scripts/build.sh); usage: build.sh master|2.21
set -e
t=$1; SP=~/work/calculix-mohr-coulomb-fix-build/5a16868-without-0022/_work/SPOOLES.2.2
case $t in master) exe=CalculiX; cf=-fopenmp; ff="-cpp -fopenmp";; 2.21) exe=ccx_2.21; cf=""; ff="";; esac
make -C $t/src -j16 $exe CC=gcc FC=gfortran CFLAGS="-Wall -O2 -I $SP -DARCH=\"Linux\" -DSPOOLES -DARPACK -DMATRIXSTORAGE -DNETWORKOUT $cf" FFLAGS="-Wall -O2 -fallow-argument-mismatch $ff" LIBS="$SP/spooles.a -larpack -llapack -lblas -lpthread -lm -lc" > build-$t.log 2>&1 || { grep -n -i "error" build-$t.log | head -20; exit 1; }
mkdir -p bin; cp $t/src/$exe bin/ccx-$t-0025
echo built bin/ccx-$t-0025
