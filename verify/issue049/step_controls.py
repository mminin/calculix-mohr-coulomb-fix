"""Newton step-length controls on a captured cycling increment (#20, using the #49 reduced model). 2026-12-22.

Every variant uses CalculiX's direction (full tangent solve) and the same frozen-state residual as check_root.py;
only the step length changes. Variants:
  full          alpha = 1 (CalculiX)
  relax:A       alpha = A every iteration
  rise:A        alpha = A when the residual rose against the previous iterate, else 1 (no backtracking)
  cap:C         scale the step so its largest component is at most C times the largest component of the
                increment's extrapolated displacement (vold - vini)
  cycle:A       alpha = 1 until the residual repeats a recent value to 1e-6 relative, then alpha = A from there on
  armijo        Armijo backtracking on |r|^2 (halving, up to 30 times)
  edgearmijo:D  edge:D with Armijo backtracking
  edge:D        full steps; points whose plastic strain increment in this increment is below D get the elastic
                tangent in the iteration matrix (stress return and residual unchanged, so the answer is unchanged)
usage (repo root): step_controls.py SNAPSHOT INPUT.inp OUT.json VARIANT [VARIANT ...]
"""
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from newton_direction import FrozenOperator, native_material
from check_root import LIB, RATIO, TOL, deck_loads, elastic_matrix, solve


def run(op, variant, scale, maxit=80):
    kind, _, par = variant.partition(':'); par = float(par) if par else 1.
    native = op.update
    if kind in ('edge', 'edgearmijo'):
        D = elastic_matrix(op)

        def update(constants, cohesion, strain, history):
            stress, state, tangent = native(constants, cohesion, strain, history)
            inc = state[..., 0]-history[..., 0]
            mask = (inc > 0) & (inc < par)
            tangent = tangent.copy(); tangent[mask] = D
            return stress, state, tangent
        op.update = update
    try:
        return _run(op, kind, par, variant, scale, maxit)
    finally:
        op.update = native


def _run(op, kind, par, variant, scale, maxit):
    q = np.zeros(op.n); rows = []; damped = False
    r, K, s, st = op.evaluate(q)
    for it in range(maxit+1):
        res = float(np.max(abs(r))); rows.append(res)
        if res < TOL:
            return dict(variant=variant, converged=True, iterations=it, res_inf_N=rows)
        if it == maxit or not np.isfinite(res) or res > 1e20:
            break
        dq = solve(K, r); a = 1.
        if kind == 'relax':
            a = par
        elif kind == 'rise' and len(rows) > 1 and rows[-1] > rows[-2]:
            a = par
        elif kind == 'cap':
            a = min(1., par*scale/max(np.max(abs(dq)), 1e-300))
        elif kind == 'cycle':
            if not damped and any(abs(res-x) <= 1e-6*res for x in rows[-11:-1]):
                damped = True
            a = par if damped else 1.
        if kind in ('armijo', 'edgearmijo'):
            merit = float(r@r)
            for k in range(31):
                a = 2.**-k; r2, K2, s2, st2 = op.evaluate(q+a*dq)
                if float(r2@r2) <= (1-1e-4*a)*merit:
                    break
            else:
                return dict(variant=variant, converged=False, iterations=it, stop='no Armijo step', res_inf_N=rows)
            q = q+a*dq; r, K, s, st = r2, K2, s2, st2
            continue
        try:
            q = q+a*dq; r, K, s, st = op.evaluate(q)
        except ValueError as e:
            return dict(variant=variant, converged=False, iterations=it, stop=f'material cutback: {e}', res_inf_N=rows)
    return dict(variant=variant, converged=False, iterations=len(rows)-1, res_inf_N=rows)


def main():
    snap, inp, out, variants = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), sys.argv[4:]
    with native_material(LIB, RATIO) as update:
        op = FrozenOperator(snap, update)
        m = op.snapshot.meta
        vini = np.fromfile(snap/'vini.bin').reshape(m['nk'], m['mt']); vold = op.snapshot.read('vold', (m['nk'], m['mt']))
        scale = float(np.max(abs(vold-vini)))
        lam0, dlam, lam1 = np.fromfile(snap/'load_fraction.bin')
        g, c = deck_loads(op, inp); op.external = lam1*g+(1-lam1)*c
        results = []
        for v in variants:
            t = time.monotonic(); res = run(op, v, scale); res['seconds'] = round(time.monotonic()-t, 1)
            res['res_inf_N'] = [float('%.4g' % x) for x in res['res_inf_N']]
            results.append(res)
            print(f"{v:12s} {'converged' if res['converged'] else 'FAILED':9s} {res['iterations']:3d} it  "
                  f"last {res['res_inf_N'][-1]:.3g} N  {res['seconds']} s", flush=True)
    out.write_text(json.dumps(dict(snapshot=str(snap), release=[lam0, lam1], displacement_scale_m=scale,
                                   tolerance_N=TOL, results=results), indent=1, default=float)+'\n')


if __name__ == '__main__':
    main()
