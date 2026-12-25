#!/bin/sh
# Serial control solvers for assess_differences.py: the ordinary patched source
# with other SPOOLES elimination-order constants and nothing else changed.
# Usage: build_reordered.sh master|2.21 BUILT_WORK_DIR NEW_OUTPUT_DIR [--seed-sweep]
# BUILT_WORK_DIR holds <target>/patched/src and SPOOLES.2.2 from build.sh.
set -eu
[ $# = 3 ] || { [ $# = 4 ] && [ "$4" = --seed-sweep ]; } || {
    sed -n 2,6p "$0" >&2; exit 2; }
target=$1 work=$(cd "$2" && pwd)
mkdir -p "$3"; out=$(cd "$3" && pwd)
case $target in
    master) exe=CalculiX cflags=-fopenmp fflags="-cpp -fopenmp" ;;
    2.21) exe=ccx_2.21 cflags= fflags= ;;
    *) echo "unknown target $target" >&2; exit 2 ;;
esac
lib=$work/SPOOLES.2.2
# name seed maxdomainsize maxzeros maxsize; base repeats the shipped constants
{
    if [ "${4-}" = --seed-sweep ]; then
        # A fixed, predeclared seed sweep, not adaptive selection for an MT
        # result. All other ordering constants match the serial baseline.
        for seed in 0 1 2 3 4 5 6 7; do
            echo "seed$seed $seed 800 1000 64"
        done
    else
        cat <<LIST
base 7892713 800 1000 64
seed 1234567 800 1000 64
dom200 424243 200 1000 64
dom50 777 50 1000 64
front16 99991 800 0 16
LIST
    fi
} | while read -r name seed domain zeros size; do
    tree=$out/src-$target-$name
    rm -rf "$tree"; cp -a "$work/$target/patched/src" "$tree"
    sed -i -E "s/^(#define RNDSEED[[:space:]]+).*/\1$seed/
s/^(#define TUNE_MAXDOMAINSIZE[[:space:]]+).*/\1$domain/
s/^(#define TUNE_MAXZEROS[[:space:]]+).*/\1$zeros/
s/^(#define TUNE_MAXSIZE[[:space:]]+).*/\1$size/" "$tree/spooles.c"
    make -C "$tree" "$exe" CC=gcc FC=gfortran \
        CFLAGS="-Wall -O2 -I $lib -DARCH=\"Linux\" -DSPOOLES -DARPACK -DMATRIXSTORAGE -DNETWORKOUT $cflags" \
        FFLAGS="-Wall -O2 -fallow-argument-mismatch $fflags" \
        LIBS="$lib/spooles.a -larpack -llapack -lblas -lpthread -lm -lc" > "$out/build-$target-$name.log" 2>&1
    cp "$tree/$exe" "$out/ccx-$target-$name"
    rm -rf "$tree"
done
