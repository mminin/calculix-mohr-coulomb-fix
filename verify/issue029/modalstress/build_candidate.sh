#!/bin/sh
# Private diagnostic build (cccf7ef trial, superseded by build_exact.sh):
# recompile objectivemain_se.c from the pinned 8616cd1 2.21 MT source as-is
# (control) and with the MODALSTRESS displacement FD step scaled to the mode
# (candidate), relink against the pinned objects. Writes only under OUT.
# The earlier base-state rebinding trial (vold1=v) was REFUTED (bit-identical
# output) and is no longer applied here; see 029-modalstress-fd-step.json.
set -eu
SRC=$1   # .../candidate-8616cd1-mt/_work/2.21/patched-mt/src
OUT=$2   # new directory inside the worktree
SP=$(cd "$SRC/../../../SPOOLES.2.2" && pwd)
mkdir "$OUT"
cp "$SRC/objectivemain_se.c" "$OUT/objectivemain_se.orig.c"
# Edits are confined to the MODALSTRESS block (it follows the "copy the
# displacements from field z" comment).
python3 - "$OUT/objectivemain_se.orig.c" "$OUT/objectivemain_se.fix.c" <<'PY'
import sys
s = open(sys.argv[1]).read()
# Candidate (step scaling). The MODALSTRESS dgdu finite difference uses the
# fixed absolute step dispmin=1e-8 although the mass-normalized modes of
# sens_modalstress reach max|u| 4.7e3..7.1e3 (relative step ~1.5e-12);
# scale it to sqrt(DBL_EPSILON)*max|mode|. MODALSTRESS_DIAG_STEP_FACTOR
# (default 1) exists only for the step-convergence control.
anchor = s.index('copy the displacements from field z')
cut = s.index('SFREE(inum);SFREE(stn);SFREE(filabl);', anchor) + 38
head, block, tail = s[:anchor], s[anchor:cut], s[cut:]
assert 'MODALSTRESS' in s[s.rfind('strcmp1', 0, anchor):anchor]
edits = [('SFREE(v);SFREE(fn);SFREE(eei);',
          '{double vmax=0.,fac=1.;char *env=getenv("MODALSTRESS_DIAG_STEP_FACTOR");'
          'if(env)fac=atof(env);for(i=0;i<mt**nk;i++){if(fabs(v[i])>vmax)vmax=fabs(v[i]);}'
          'if(vmax>0.)dispmin=fac*sqrt(DBL_EPSILON)*vmax;'
          'printf(" MODALSTRESS displacement step %e\\n",dispmin);}'
          'SFREE(v);SFREE(fn);SFREE(eei);'),
         ('SFREE(inum);SFREE(stn);SFREE(filabl);', 'SFREE(inum);SFREE(stn);SFREE(filabl);dispmin=1.e-8;')]
for old, new in edits:
    assert block.count(old) == 1, old
    block = block.replace(old, new)
open(sys.argv[2], 'w').write('#include <float.h>\n#include <math.h>\n#include <stdlib.h>\n' + head + block + tail)
PY
for kind in orig fix; do
  mkdir "$OUT/$kind"
  cp "$OUT/objectivemain_se.$kind.c" "$OUT/$kind/objectivemain_se.c"
  cp "$SRC/ccx_2.21.a" "$SRC/ccx_2.21.o" "$OUT/$kind/"
  (cd "$OUT/$kind" &&
   gcc -Wall -O2 -I "$SRC" -I "$SP" -DARCH="Linux" -DSPOOLES -DARPACK -DMATRIXSTORAGE \
       -DNETWORKOUT -DUSE_MT -c objectivemain_se.c 2>build.err &&
   ar r ccx_2.21.a objectivemain_se.o &&
   gfortran -Wall -O2 -o ccx ccx_2.21.o ccx_2.21.a "$SP/MT/src/spoolesMT.a" "$SP/spooles.a" \
       -larpack -llapack -lblas -lpthread -lm -lc -fopenmp)
  rm "$OUT/$kind/ccx_2.21.a"
done
diff "$OUT/objectivemain_se.orig.c" "$OUT/objectivemain_se.fix.c" > "$OUT/candidate.diff" || true
sha256sum "$SRC/objectivemain_se.c" "$SRC/ccx_2.21.a" "$SRC/ccx_2.21.o" "$OUT"/objectivemain_se.*.c "$OUT"/*/ccx > "$OUT/fingerprints.sha256"
