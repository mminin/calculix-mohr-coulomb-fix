"""Is the Newton direction a descent direction where Armijo stalls? (#20 on the #49 reduced model) 2026-12-22.

Runs Armijo-damped Newton on a captured increment until it stalls, then at that iterate q:
  - directional test: with dq = K^-1 r, a consistent tangent and a continuous residual give
    r(q + e dq) = (1 - e) r(q) + o(e); report |r(q+e dq) - (1-e) r(q)| / (e |r(q)|) for e = 1e-1 .. 1e-9
  - which integration points cause the mismatch: per point, the stress change (s(q+e dq) - s(q))/e against the
    point tangent applied to the strain change, at small e; their yield-state codes (hypotheses.surfaces).
usage (repo root): direction_check.py SNAPSHOT INPUT.inp OUT.json
"""
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent/'issue020'))
from newton_direction import FrozenOperator, native_material
from check_root import LIB, RATIO, deck_loads, newton, solve
from hypotheses import surfaces

NAMES = {0: 'elastic', 1: 'mc', 3: 'mc-edge', 5: 'mc-edge', 7: 'mc-apex', 8: 'cutoff', 9: 'mc+cutoff',
         16: 'cutoff2', 24: 'cutoff-edge', 25: 'mc+cutoff-edge'}


def tangent_action(tangent, tensor_strain):
    """Apply the native engineering-strain tangent to a tensor-strain increment."""
    engineering_strain = tensor_strain.copy()
    engineering_strain[..., 3:] *= 2
    return np.einsum('...ij,...j->...i', tangent, engineering_strain)


def main():
    snap, inp, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    with native_material(LIB, RATIO) as update:
        op = FrozenOperator(snap, update)
        lam0, dlam, lam1 = np.fromfile(snap/'load_fraction.bin')
        g, c = deck_loads(op, inp); op.external = lam1*g+(1-lam1)*c
        ok, q, rows, why = newton(op, np.zeros(op.n), 80, linesearch=True)
        r, K, s, st = op.evaluate(q)
        dq = solve(K, r); nr = np.linalg.norm(r)
        test = []
        for k in range(1, 10):
            e = 10.**-k
            r2, _, s2, st2 = op.evaluate(q+e*dq)
            test.append(dict(eps=e, mismatch=float(np.linalg.norm(r2-(1-e)*r)/(e*nr)),
                             merit_ratio=float((r2@r2)/(r@r))))
        # per-point check at e = 1e-7
        e = 1e-7
        r2, _, s2, st2 = op.evaluate(q+e*dq)
        def lift(v):
            loc = np.zeros(op.eq.shape); loc[op.active] = v[op.eq[op.active]]
            return np.einsum('egai,ei->ega', op.B, loc)*[1., 1., .5]   # tensor strain xx, yy, xy
        strain = op.strain.copy(); strain[:, :, [0, 1, 3]] += lift(q)
        T = op.update(op.constants, op.cohesion, strain, op.history)[2]   # point tangent the solver used at q
        de6 = np.zeros(strain.shape); de6[:, :, [0, 1, 3]] = lift(dq)
        pred = tangent_action(T, de6)
        actual = (s2-s)/e
        err = np.linalg.norm(actual-pred, axis=-1)/np.maximum(np.linalg.norm(pred, axis=-1), 1e-30)
        code = surfaces(op, s, st, RATIO); code2 = surfaces(op, s2, st2, RATIO)
        bad = np.argwhere(err > 1e-3)
        bycode = {}
        for el, gp in bad:
            key = f"{NAMES.get(int(code[el, gp]), int(code[el, gp]))}->{NAMES.get(int(code2[el, gp]), int(code2[el, gp]))}"
            bycode[key] = bycode.get(key, 0)+1
        worst = np.dstack(np.unravel_index(np.argsort(-err, axis=None)[:15], err.shape))[0]
        rep = dict(armijo=dict(converged=ok, stop=why, iterations=len(rows)-1, res_inf_N=rows[-5:]),
                   directional_test=test, points=int(err.size), points_mismatch_above_1e3=int(len(bad)),
                   mismatch_by_state=bycode,
                   worst=[dict(element=int(op.elements[el]+1), point=int(gp+1), rel_error=float(err[el, gp]),
                               state=NAMES.get(int(code[el, gp]), int(code[el, gp])),
                               stress=[float(x) for x in s[el, gp]]) for el, gp in worst])
    out.write_text(json.dumps(rep, indent=1, default=float)+'\n')
    print(json.dumps({k: rep[k] for k in ('armijo', 'directional_test', 'points_mismatch_above_1e3', 'mismatch_by_state')}, indent=1))


if __name__ == '__main__':
    main()
