#!/bin/sh
# Rebuild the edited patched tree of one target (flags as scripts/build.sh).
# usage: mk.sh 2.21|master OUTPUT_BINARY
set -eu
t=$1; out=$2
W=$HOME/work/issue025_stabilize/src/_work
sp=$W/SPOOLES.2.2
case $t in
  master) exe=CalculiX; cflags="-fopenmp"; fflags="-cpp -fopenmp";;
  2.21) exe=ccx_2.21; cflags=""; fflags="";;
esac
make -C "$W/$t/patched/src" -j16 "$exe" CC=gcc FC=gfortran \
  CFLAGS="-Wall -O2 -I $sp -DARCH=\"Linux\" -DSPOOLES -DARPACK -DMATRIXSTORAGE -DNETWORKOUT $cflags" \
  FFLAGS="-Wall -O2 -fallow-argument-mismatch $fflags" \
  LIBS="$sp/spooles.a -larpack -llapack -lblas -lpthread -lm -lc" > "$W/$t/build-stab.log" 2>&1 \
  || { grep -n -i 'error' "$W/$t/build-stab.log" | head -30; exit 1; }
grep -n 'stabilize\|nonlingeo.c\|statics.f' "$W/$t/build-stab.log" | grep -i 'warning' | head -20 || true
install -D -m 755 "$W/$t/patched/src/$exe" "$out"
echo "built $out"
