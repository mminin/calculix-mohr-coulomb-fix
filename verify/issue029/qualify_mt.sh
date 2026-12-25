#!/bin/bash
# Issue 029 qualification of build.sh --mt (2026-12-11), on buildhost, in an exported tree without 0022:
# builds the -mt binary for both targets, tests it under the patched name (the suites call ccx-<target>-patched)
# with 4 SPOOLES threads, against a stock binary built in the same tree. The suites take their decks from
# _work/<target>/{patched,stock}/test, so the regular --stock build runs first (12-11: without it they found no decks).
# The full suite compares stock and patched outputs byte for byte, so round-off from the threaded factorisation
# shows up there as differences to qualify by tolerance.  usage: qualify_mt.sh EXPORT_DIR
set -u
Q=$1
cd $Q
export CCX_NPROC_EQUATION_SOLVER=4
for t in 2.21 master; do
  sh scripts/build.sh $t --stock > build-$t.log 2>&1; echo "rc $?" >> build-$t.log
  sh scripts/build.sh $t --mt > build-$t-mt.log 2>&1; echo "rc $?" >> build-$t-mt.log
  cp -p _install/bin/ccx-$t-patched _install/bin/ccx-$t-patched-nomt || continue
  cp -p _install/bin/ccx-$t-patched-mt _install/bin/ccx-$t-patched || continue
  nice -n 10 sh scripts/test.sh $t > quick-$t.log 2>&1; echo "rc $?" >> quick-$t.log
  nice -n 10 sh scripts/verify.sh $t > verify-$t.log 2>&1; echo "rc $?" >> verify-$t.log
  nice -n 10 sh scripts/test.sh $t --full > full-$t.log 2>&1; echo "rc $?" >> full-$t.log
done
echo DONE > qualify.done
