#!/bin/sh
# Private relink: pinned objects + exact-derivative stress_sen_dv.c and
# modalstress_exact.c (candidate; exact branch only with MODALSTRESS_EXACT_DGDU=1).
# Usage: [EXTRA_CFLAGS=-fopenmp] build_exact.sh SRC OUT ARCHIVE MAINOBJ
# (2.21: ccx_2.21.a ccx_2.21.o; master: EXTRA_CFLAGS=-fopenmp, CalculiX.a CalculiX.o)
set -eu
SRC=$1 OUT=$2 AR=$3 MAINO=$4
SP=$(cd "$SRC/../../../SPOOLES.2.2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir "$OUT"
cp "$SRC/stress_sen_dv.c" "$OUT/stress_sen_dv.orig.c"
cp "$HERE/modalstress_exact.c" "$OUT/"
python3 "$HERE/exact_vm_patch.py" "$OUT/stress_sen_dv.orig.c" "$OUT/stress_sen_dv.c"
cp "$SRC/$AR" "$OUT/lib.a"; [ -z "$MAINO" ] || cp "$SRC/$MAINO" "$OUT/main.o"
cd "$OUT"
gcc -Wall -O2 -I "$SRC" -I "$SP" -DARCH="Linux" -DSPOOLES -DARPACK -DMATRIXSTORAGE \
    -DNETWORKOUT -DUSE_MT ${EXTRA_CFLAGS:-} -c stress_sen_dv.c 2>build.err
gcc -Wall -O2 -c modalstress_exact.c 2>>build.err
ar r lib.a stress_sen_dv.o modalstress_exact.o
gfortran -Wall -O2 -o ccx main.o lib.a "$SP/MT/src/spoolesMT.a" "$SP/spooles.a" \
    -larpack -llapack -lblas -lpthread -lm -lc -fopenmp
rm lib.a
diff stress_sen_dv.orig.c stress_sen_dv.c > candidate.diff || true
sha256sum "$SRC/stress_sen_dv.c" "$SRC/$AR" stress_sen_dv.c modalstress_exact.c ccx > fingerprints.sha256
