"""Issue 011: a real Newton solve through a valid apex return (patch 0004).

One homogeneous C3D8, associated intact-rock material, with yy free in parallel
with a grounded spring. The other affine strains are prescribed. Exact target:
0.9 of apex stress, then three interior apex states with increasing plastic
strain. The spring removes the perfect-plastic zero-stiffness mechanism.
With 0001-0003 the run stops at first yield; with 0004 all four steps complete.
This does not test the separate inadmissible three-plane return of issue 012.

Isolated negative control:
python3 benchmarks/apex_stiffness.py WORK patched=FIXED before=BINARY_WITH_0001_0002_0003
The normal benchmark runner checks the fixed solver; fully stock is not used
here because its material-assignment bug also affects the grounded spring.
"""
import os
import sys

import numpy as np

from common import FAILING, MohrCoulomb, Outcome, nonconvergence, read_dat, run_ccx, stage
from edge import NODES

E, NU, PHI, C = 3e10, .25, 67.2773, 1854586.
SPRING = 10*E
TOL = 1e-5


def reference():
    mat = MohrCoulomb(E, NU, PHI, PHI, C)
    apex = 2*C*np.sqrt(mat.k)/(mat.k-1)
    dm = np.sqrt(2*(mat.m**2+1)/3)
    multipliers = np.array([2e-5, 1e-5, 5e-6])/dm
    flows = np.array([[mat.m, 0, -1.], [0, mat.m, -1.], [mat.m, -1., 0]])
    elastic = mat.Cp @ np.full(3, apex)
    strain = np.array([elastic*.9] + [elastic + scale*(multipliers@flows) for scale in (.1, 1., 2.)])
    stress = np.zeros((4, 6)); stress[0, :3] = .9*apex; stress[1:, :3] = apex
    peeq = dm*multipliers.sum()*np.array([0., .1, 1., 2.])
    return strain, stress, peeq


def deck():
    strain, stress, _ = reference()
    lines = ["*NODE,NSET=Nall"] + [f"{i},{x},{y},{z}" for i, (x, y, z) in enumerate(NODES, 1)]
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=Eall", "1,1,2,3,4,5,6,7,8",
              "*ELEMENT,TYPE=SPRING1,ELSET=Surroundings", "2,4", "*SPRING,ELSET=Surroundings", "2", str(SPRING),
              "*MATERIAL,NAME=MC", "*ELASTIC", f"{E},{NU}", "*MOHR COULOMB", f"{PHI},{PHI}",
              "*MOHR COULOMB HARDENING", f"{C},0.", "*SOLID SECTION,ELSET=Eall,MATERIAL=MC", "*EQUATION"]
    for dependent, terms in ((3, (2, 4)), (6, (2, 5)), (8, (4, 5)), (7, (2, 4, 5))):
        for dof in (1, 2, 3):
            lines += [str(1+len(terms)), f"{dependent},{dof},1.," + ",".join(f"{node},{dof},-1." for node in terms)]
    lines += ["*BOUNDARY", "1,1,3,0.", "2,2,3,0.", "4,1,1,0.", "4,3,3,0.", "5,1,2,0."]
    for eps, sig in zip(strain, stress):
        lines += ["*STEP,INC=100", "*STATIC,DIRECT", "1.,1.", "*BOUNDARY",
                  f"2,1,1,{eps[0]:.12e}", f"5,3,3,{eps[2]:.12e}",
                  "*CLOAD", f"4,2,{sig[1]+SPRING*eps[1]:.12e}",
                  "*EL PRINT,ELSET=Eall", "S,PEEQ", "*END STEP"]
    return lines


def attempt(root, tag, binary):
    d = stage(root, "apex_spring", tag, deck())
    rc = run_ccx(binary, d, timeout=60)
    dat = os.path.join(d, "job.dat")
    s, p = read_dat(dat) if os.path.exists(dat) else (np.zeros((0, 6)), np.zeros(0))
    return rc, s, p, d


def run(root, patched, stock=None, *, before=None):
    _, stress, peeq = reference()
    rc, s, p, d = attempt(root, "patched", patched)
    complete = rc == 0 and s.shape == stress.shape and p.shape == peeq.shape and np.isfinite(s).all() and np.isfinite(p).all()
    ds = np.abs(s-stress).max()/C if complete else np.inf
    dp = (np.abs(p-peeq)/np.maximum(peeq, 1e-12)).max() if complete else np.inf
    passed = complete and ds <= TOL and dp <= TOL
    out = [Outcome("apex_stiffness/spring", "pass" if passed else "fail",
                   f"exit {rc}, {len(s)}/4 stress records; stress/c {ds:.2e}, PEEQ {dp:.2e} (limit {TOL:g}); see {d}")]
    if before:
        rc, s, p, d = attempt(root, "before", before)
        # A failed executable or broken deck is not a negative control. The
        # pre-fix solver must correctly finish the elastic preload first.
        preload = (len(s) > 0 and s.shape == (len(s), 6) and p.shape == (len(s),)
                   and np.isfinite(s).all() and np.isfinite(p).all() and p[0] == 0
                   and np.abs(s[0]-stress[0]).max()/C <= TOL)
        stopped = rc == 201 and s.shape == (1, 6) and preload and nonconvergence(d, rc)
        out.append(Outcome("apex_stiffness/spring", "ctrl" if stopped else "noctrl",
                           f"comparison: exit {rc}, {len(s)}/4 stress records; "
                           f"{'stops at first yield' if stopped else 'did not show the bug'}; see {d}"))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = dict(a.split("=", 1) for a in sys.argv[2:])
    if "patched" not in args or set(args) - {"patched", "before"}:
        sys.exit(__doc__)
    outcomes = run(sys.argv[1], args["patched"], before=args.get("before"))
    for outcome in outcomes:
        print(f"{outcome.status:7s} {outcome.check} {outcome.detail}")
    sys.exit(1 if any(o.status in FAILING for o in outcomes) else 0)
