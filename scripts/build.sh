#!/bin/sh
# Build the patched CalculiX (and, with --stock, the unpatched one for comparison).
# Binaries go to _install/bin/ccx-<target>-patched and ccx-<target>-stock; nothing
# is installed system-wide. JOBS sets make's parallelism (default: all cores).
# --mt (issue 029): SPOOLES's multithreaded factorisation (-DUSE_MT, spoolesMT.a);
# candidate 0027 retains serial triangular solves, and patches/spooles fixes lost
# updates between threads in a private SPOOLES copy used by MT builds only.
# Candidate 0030 uses LAPACK QZ and an eigenpair residual guard for Coriolis
# complex frequencies; the legacy correction solver amplifies MT roundoff.
# installs ccx-<target>-patched-mt instead; threads from CCX_NPROC_EQUATION_SOLVER,
# else OMP_NUM_THREADS. Stock remains the ordinary serial reference.
# Full experimental qualification is required; the default build is unchanged.
set -eu
USAGE_EXTRA="[--stock] [--mt] [--forecast]"
. "$(dirname "$0")/common.sh"
target_arg "$@"
shift
with_stock=no
with_mt=no
with_forecast=no
for a in "$@"; do
    case $a in
        --stock) with_stock=yes ;;
        --mt) with_mt=yes ;;
        --forecast) with_forecast=yes ;;
        *) echo "usage: $(basename "$0") master|2.21 $USAGE_EXTRA" >&2; exit 2 ;;
    esac
done
JOBS=${JOBS:-$(nproc)}

set -- "$target"
[ "$with_forecast" = yes ] && set -- "$@" --forecast
[ "$with_mt" = yes ] && set -- "$@" --mt
selected_patches=$(python3 "$ROOT/scripts/patch_series.py" "$@")

sh "$ROOT/scripts/fetch.sh" "$target"

spooles=$WORK/SPOOLES.2.2
if [ ! -f "$spooles/spooles.a" ]; then
    echo "building SPOOLES (log: $WORK/build-spooles.log)"
    make -C "$spooles" CC=gcc lib > "$WORK/build-spooles.log" 2>&1
fi
mtdef=""
mtlib=""
suffix=""
if [ "$with_forecast" = yes ]; then
    suffix="-forecast"
fi
if [ $with_mt = yes ]; then
    # MT builds link a private, patched SPOOLES: the pinned library loses updates
    # shared between threads (issue 029). Other builds keep the pinned library.
    listfix=$ROOT/patches/spooles/0001-lock-shared-list-handoffs.patch
    [ -f "$listfix" ] || { echo "missing required MT patch $listfix" >&2; exit 1; }
    mtspooles=$WORK/SPOOLES.2.2-mt
    if [ ! -f "$mtspooles/MT/src/spoolesMT.a" ] || ! cmp -s "$listfix" "$mtspooles/applied.patch"; then
        echo "building SPOOLES MT (log: $WORK/build-spooles-mt.log)"
        rm -rf "$mtspooles"
        cp -a "$spooles/." "$mtspooles/"
        find "$mtspooles" \( -name '*.o' -o -name '*.a' \) -exec rm -f {} +
        patch -s -p1 --fuzz=0 -d "$mtspooles" < "$listfix"
        { make -C "$mtspooles" CC=gcc lib && make -C "$mtspooles/MT" CC=gcc lib; } \
            > "$WORK/build-spooles-mt.log" 2>&1
        cp "$listfix" "$mtspooles/applied.patch"
    fi
    mtdef="-DUSE_MT"
    mtlib="$mtspooles/MT/src/spoolesMT.a $mtspooles/spooles.a"
    suffix="$suffix-mt"
fi

# Upstream's own Makefile flags, with -O2 instead of -g, -fallow-argument-mismatch
# for gfortran >= 10, and the system ARPACK/LAPACK/BLAS instead of hand-built ones.
case $target in
    master)
        exe=CalculiX
        cflags="-fopenmp"
        fflags="-cpp -fopenmp" ;;
    2.21)
        exe=ccx_2.21
        cflags=""
        fflags="" ;;
esac

build() {
    name=$1
    build_suffix=$suffix
    build_mtdef=$mtdef
    build_mtlib=$mtlib
    # Stock is the ordinary upstream reference for every experimental variant.
    if [ "$name" = stock ]; then
        build_suffix=""
        build_mtdef=""
        build_mtlib=""
    fi
    tree=$WORK/$target/$name$build_suffix
    log=$WORK/$target/build-$name$build_suffix.log
    rm -rf "$tree"
    mkdir -p "$tree"
    cp -a "$WORK/$target/upstream/." "$tree/"
    if [ "$name" = patched ]; then
        while IFS= read -r p; do
            patch -s -p1 -d "$tree" < "$p"
        done <<EOF
$selected_patches
EOF
    fi
    echo "building $target $name$build_suffix (log: $log)"
    make -C "$tree/src" -j"$JOBS" "$exe" CC=gcc FC=gfortran \
        CFLAGS="-Wall -O2 -I $spooles -DARCH=\"Linux\" -DSPOOLES -DARPACK -DMATRIXSTORAGE -DNETWORKOUT $build_mtdef $cflags" \
        FFLAGS="-Wall -O2 -fallow-argument-mismatch $fflags" \
        LIBS="$build_mtlib $spooles/spooles.a -larpack -llapack -lblas -lpthread -lm -lc" \
        > "$log" 2>&1 || { tail -20 "$log"; echo "build failed, see $log" >&2; exit 1; }
    install -D -m 755 "$tree/src/$exe" "$INSTALL/bin/ccx-$target-$name$build_suffix"
    echo "  -> $INSTALL/bin/ccx-$target-$name$build_suffix"
}

build patched
[ $with_stock = yes ] && build stock
exit 0
