"""Why full case A stalls at release .529 (issue #49): frozen replay of the captured increment 15, about a minute.

From the accepted displacement, plain Newton at the captured load with only psi or the viscous weight changed, and the
smallest in-plane acoustic-tensor determinant of every yielding point slot (negative = lost ellipticity).
Viscous weight w: Duvaut-Lions mixture of trial (w) and rate-independent (1-w) response, as patch 0033 with w=tau/(tau+dt).
usage (repo root): stall_cause.py SNAPSHOT INPUT.inp OUT.json
"""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.sparse.linalg import splu

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent/'issue020')]
from check_root import LIB, RATIO, TOL, deck_loads, elastic_matrix
from newton_direction import FrozenOperator, native_material

CASES = [(15., 0.), (30., 0.), (45., 0.), (68.7171, 0.), (15., .01), (15., .1)]


def solve(K, r):
    """Minimum-degree ordering: about 0.6 s for 42,376 equations (the scipy default is far slower)."""
    lu = splu(K.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01, options=dict(SymmetricMode=True))
    x = lu.solve(r); return x+lu.solve(r-K@x)


def case(snapshot, inp, psi, w, maxit=25):
    snapshot = Path(snapshot)
    with native_material(LIB, RATIO) as base:
        op = FrozenOperator(snapshot, base); m, s = op.snapshot.meta, op.snapshot
        gravity, cload = deck_loads(op, inp); lam = np.fromfile(snapshot/'load_fraction.bin')[2]
        op.external = lam*gravity+(1-lam)*cload
        op.constants = op.constants.copy(); op.constants[3] = (1+np.sin(np.radians(psi)))/(1-np.sin(np.radians(psi)))
        Dt = elastic_matrix(op); Ds = Dt.copy(); Ds[3:, 3:] *= 2
        def update(c, co, e, h):
            sg, st, T = base(c, co, e, h)
            return (1-w)*sg+w*((e-h[..., 1:7])@Ds), (1-w)*st+w*h, (1-w)*T+w*Dt
        if w: op.update = update
        shape = (m['nk'], m['mt']); dofs = s.read('nactdof', shape, s.integer)[:, 1:3]
        q = np.zeros(op.n); q[dofs[dofs > 0]-1] = (s.read('vini', shape)-s.read('vold', shape))[:, 1:3][dofs > 0]
        rows = []; elliptic = None
        for it in range(maxit+1):
            r, K, _, st = op.evaluate(q); rows.append(float(abs(r).max()))
            if rows[-1] < TOL or it == maxit: break
            if it == 3 and not w:
                local = np.zeros(op.eq.shape); local[op.active] = q[op.eq[op.active]]; e = op.strain.copy()
                e[:, :, [0, 1, 3]] += np.einsum('egai,ei->ega', op.B, local)*[1., 1., .5]
                y = st[..., 0] > op.history[..., 0]+1e-15
                C = base(op.constants, op.cohesion, e, op.history)[2][y][:, [0, 1, 3]][:, :, [0, 1, 3]]
                a = np.linspace(0, np.pi, 181); N = np.zeros((181, 3, 2))
                N[:, 0, 0] = N[:, 2, 1] = np.cos(a); N[:, 1, 1] = N[:, 2, 0] = np.sin(a)
                G = op.constants[0]/2/(1+op.constants[1])
                d = np.linalg.det(np.einsum('tai,pab,tbj->ptij', N, C, N)).min(1)/G**2
                elliptic = dict(yielding_slots=int(y.sum()), lost_ellipticity=int((d < -1e-9).sum()), min_det_over_G2=float(d.min()))
            q = q+solve(K, r)
    return dict(psi=psi, viscous_weight=w, converged=rows[-1] < TOL, iterations=len(rows)-1, residual_max_N=rows, acoustic_tensor=elliptic)


if __name__ == '__main__':
    if sys.argv[1] == '--case':
        json.dump(case(sys.argv[2], sys.argv[3], float(sys.argv[4]), float(sys.argv[5])), open(sys.argv[6], 'w')); sys.exit()
    out = Path(sys.argv[3]); parts = [out.with_suffix(f'.part{i}') for i in range(len(CASES))]
    runs = [subprocess.Popen([sys.executable, __file__, '--case', *sys.argv[1:3], *map(str, c), str(p)],
                             env={**os.environ, 'OPENBLAS_NUM_THREADS': '1'}, stdout=subprocess.DEVNULL) for c, p in zip(CASES, parts)]
    if any([r.wait() for r in runs]): sys.exit('a case failed to run')
    rep = dict(snapshot=sys.argv[1], cases=[json.loads(p.read_text()) for p in parts]); [p.unlink() for p in parts]
    out.write_text(json.dumps(rep, indent=1)+'\n')
    for c in rep['cases']: print(c['psi'], c['viscous_weight'], c['converged'], c['iterations'], '%.2g N' % c['residual_max_N'][-1], c['acoustic_tensor'])
