#!/bin/sh
# Run CalculiX's own regression suite (test/compare).
# Default: the Mohr-Coulomb examples (mohr*.inp, a few seconds), patched binary
# against the references.
# --full: every example, with the patched and the stock binary (build with --stock).
# Unpatched CalculiX already deviates from some of its own references, so the full
# run compares the two binaries' output example by example. Specific temperature
# projection corrections must also pass upstream's numerical references; other
# non-Mohr outputs must match. Single-threaded as upstream runs it; takes a while.
set -eu
USAGE_EXTRA="[--full|--full-patched]"
. "$(dirname "$0")/common.sh"
target_arg "$@"
mode=quick
native_only=no
case "${2:-}" in
    '') ;;
    --full) mode=full ;;
    --full-patched) mode=full; native_only=yes ;;
    *) echo "usage: $(basename "$0") master|2.21 $USAGE_EXTRA" >&2; exit 2 ;;
esac

# prereq SOURCE FILE DEST...: some upstream examples read a file that another example writes
# (see the header of each deck). Run SOURCE with the binary under test in a private directory,
# so stock and patched never share restart files, and copy its FILE to each DEST.
prereq() {
    src=$1 file=$2; shift 2
    [ -f "$src.inp" ] || return 0
    p=$run/_prereq/$src
    rm -rf "$p"
    mkdir -p "$p"
    cp "$src.inp" "$p/"
    # axrad2 reads its view factors; written by the same deck with *VIEWFACTOR,WRITE
    [ "$src" = axrad2 ] && sed -i 's/^\*VIEWFACTOR,READ/*VIEWFACTOR,WRITE/' "$p/$src.inp"
    if ! (cd "$p" && OMP_NUM_THREADS=1 "$bin" "$src" > ccx.log 2>&1); then
        echo "FAILED: prerequisite $src exited nonzero ($p)" >&2; return 1
    fi
    [ -s "$p/$file" ] || { echo "FAILED: prerequisite $src did not write $file ($p)" >&2; return 1; }
    for dest; do cp "$p/$file" "$dest"; done
    echo "$src $file -> $*" >> prerequisites.txt
}

# expected_exit JOB: the exit code scripts/expected-exits.txt allows for JOB on this target, or 0
expected_exit() {
    awk -v t="$target" -v j="$1" '$1 !~ /^#/ && $1 == t && $2 == j { print $3; found = 1 } END { if (!found) print 0 }' \
        "$ROOT/scripts/expected-exits.txt"
}

# suite TAG: run the suite with ccx-<target>-TAG in _work/<target>/test-<mode>-TAG
suite() {
    bin=$INSTALL/bin/ccx-$target-$1
    run=$WORK/$target/test-$mode-$1
    rm -rf "$run"
    cp -a "$WORK/$target/patched/test" "$run"
    cd "$run"
    # Keep supporting meshes for *USE REFINED MESH, but exclude mesh-only files
    # from compare's standalone analysis list. Previously run trees can inherit
    # extra generated inputs that a clean input glob would never include.
    : > excluded-refinements.txt
    for input in *.rfn.inp; do
        [ -f "$input" ] || continue
        scan_status=0
        grep -Eiq '^[[:space:]]*\*STEP([[:space:],]|$)' "$input" || scan_status=$?
        case "$scan_status" in
            0) ;;
            1) printf '%s\n' "$input" >> excluded-refinements.txt ;;
            *) echo "FAILED: cannot inspect refinement input $input"; return 1 ;;
        esac
    done
    if [ $mode = quick ]; then
        for f in *.inp; do
            case $f in mohr*.inp) ;; *) rm -f "$f" ;; esac
        done
    fi
    export CCX_CHECKED=$ROOT/scripts/ccx-checked.sh CCX_BINARY=$bin
    export CCX_INVOCATIONS=$run/solver-status.txt
    : > "$CCX_INVOCATIONS"
    : > prerequisites.txt
    prereq axrad2 axrad2.vwf axrad2.vwf || return 1
    prereq beamhtfc beamhtfc.rout beamhtfc2.rin || return 1
    prereq beamwrite beamwrite.rout beamread.rin beamread4.rin || return 1
    prereq beamwrite2 beamwrite2.rout beamread2.rin || return 1
    prereq beamwrite3 beamwrite3.rout beamread3.rin || return 1
    python3 "$ROOT/scripts/prepare_compare.py" compare compare.local || return 1
    echo "running $(ls *.inp | wc -l) examples with ccx-$target-$1 in $run"
    if ! sh ./compare.local > compare.out 2>&1; then
        echo "FAILED: upstream comparison script failed (see $run/compare.out)" >&2
        return 1
    fi
    # compare always leaves an error.<pid> file; it is empty when everything agrees
    cat error.* > deviations.txt 2>/dev/null || true
    [ -s "$CCX_INVOCATIONS" ] || {
        echo "FAILED: no solver invocations recorded ($run)" >&2; return 1; }
    failed=no
    while read -r job status; do
        want=$(expected_exit "$job")
        if [ "$status" -ne "$want" ]; then
            echo "FAILED: $job: solver exit $status, expected $want ($run)" >&2
            failed=yes
        elif [ "$want" -ne 0 ]; then
            echo "$job: exit $status as expected (scripts/expected-exits.txt)" >> expected.txt
        fi
        # compare expects a .dat for every job, and .frd where a reference exists.
        # Some examples legitimately have no .frd; do not require it unconditionally.
        for ext in dat frd; do
            if [ "$ext" = dat ] || [ -f "$job.$ext.ref" ]; then
                if [ ! -f "$job.$ext" ]; then
                    echo "FAILED: missing $job.$ext ($run)" >&2
                    failed=yes
                elif [ -s "$job.$ext.ref" ] && [ ! -s "$job.$ext" ]; then
                    echo "FAILED: empty $job.$ext with nonempty reference ($run)" >&2
                    failed=yes
                fi
            fi
        done
    done < "$CCX_INVOCATIONS"
    [ "$failed" = no ]
}

for tag in patched $([ $mode = full ] && [ "$native_only" = no ] && echo stock); do
    [ -x "$INSTALL/bin/ccx-$target-$tag" ] || {
        echo "ccx-$target-$tag not found; run scripts/build.sh $target$([ $tag = stock ] && echo ' --stock')" >&2
        exit 1; }
done

if [ $mode = quick ]; then
    suite patched
    if [ -s deviations.txt ]; then
        cat deviations.txt
        echo "FAILED: the examples above differ from their references ($run)"
        exit 1
    fi
    echo "OK: all Mohr-Coulomb examples agree with their references"
    exit 0
fi

if [ "$native_only" = yes ]; then
    suite patched
    n=$(wc -l < "$WORK/$target/test-full-patched/solver-status.txt")
    echo "OK: $n native examples; numerical output comparison is still required"
    exit 0
fi

( suite patched ) & patched_pid=$!
( suite stock ) & stock_pid=$!
failed=no
wait "$patched_pid" || failed=yes
wait "$stock_pid" || failed=yes
[ "$failed" = no ] || exit 1
p=$WORK/$target/test-full-patched
s=$WORK/$target/test-full-stock
differ=
# Compare the jobs actually run by compare, excluding its deliberately skipped
# refinement inputs. Both binaries must have executed the same jobs successfully.
cmp -s "$p/solver-status.txt" "$s/solver-status.txt" || {
    echo "FAILED: stock and patched ran different jobs" >&2; exit 1; }
while read -r j status; do
    for ext in dat frd; do
        # .frd header records (1U...) carry the date and time of the run
        if [ ! -f "$p/$j.$ext" ] && [ ! -f "$s/$j.$ext" ]; then
            continue  # optional output absent for both successful runs
        fi
        if [ ! -f "$p/$j.$ext" ] || [ ! -f "$s/$j.$ext" ]; then
            differ="$differ $j.$ext"
            continue
        fi
        a=$(sed '/^ *1U/d' "$p/$j.$ext" | md5sum)
        b=$(sed '/^ *1U/d' "$s/$j.$ext" | md5sum)
        [ "$a" = "$b" ] || differ="$differ $j.$ext"
    done
done < "$p/solver-status.txt"
n=$(wc -l < "$p/solver-status.txt")
echo "deviations from the references: stock $(grep -c '^deviation\|does not exist\|same size' "$s/deviations.txt"), patched $(grep -c '^deviation\|does not exist\|same size' "$p/deviations.txt") (see deviations.txt in each run directory)"
echo "outputs that differ between stock and patched:${differ:- none}"
for d in $differ; do
    case $d in
        mohr*) ;;
        acou3.dat|acou4.dat|acou4.frd|acou5.frd|beam20t.dat|ring1.dat|segmenttemp.dat|segmentlintemp.frd|segmenttemp.frd|submodeltwobeam.frd|submodeltwobeamnlgeom.frd|thermomech.dat|thermomech.frd|thermomech2.dat)
            python3 "$ROOT/scripts/check_temperature_output.py" "$p" "$d" || exit 1 ;;
        *) echo "FAILED: $d is not a Mohr-Coulomb example or a qualified temperature correction"; exit 1 ;;
    esac
done
echo "OK: $n examples; non-Mohr changes are qualified temperature corrections only"
