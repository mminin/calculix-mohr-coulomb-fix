"""Test three explanations of the held-crop Newton failure (issue 020), 2026-12-22.

H1 active-set chatter: points flip between elastic and yield surfaces (notably the MC/tension-cutoff
   corner) from iteration to iteration and Newton cannot settle.
H2 near loss of uniqueness: with phi 68.7 deg and psi 15 deg the discrete problem is close to singular or
   unstable at the solution, so a solution may not be unique.
H3 path/basin: a regular solution exists, but Newton from the start does not reach it.

Everything runs on the pinned 180-element held-load crop with accepted history frozen, using the native
CalculiX material routine (same harness as flow_seed.py). One cutoff ratio per process (the native routine
caches it). Usage:
  hypotheses.py SNAPSHOT --input HELD_JOB.inp --library POINT.so --cutoff-ratio R --root ROOT.npz --output OUT.json
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time
import warnings

import numpy as np
from scipy.sparse.linalg import MatrixRankWarning, spsolve

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from newton_direction import FrozenOperator, native_material
from flow_seed import coefficient

TOL = .01   # N, the flow_seed force tolerance


def surfaces(op, stress, state, ratio):
    """Bit code per point: 1 major MC plane, 2 second MC plane (k p1 - p0), 4 third (k p2 - p1),
    8 cutoff on p2, 16 cutoff on p1; 0 = elastic (no PEEQ increase)."""
    t = np.zeros((*stress.shape[:-1], 3, 3))
    t[..., 0, 0], t[..., 1, 1], t[..., 2, 2] = np.moveaxis(stress[..., :3], -1, 0)
    for comp, i, j in ((3, 0, 1), (4, 0, 2), (5, 1, 2)):
        t[..., i, j] = t[..., j, i] = stress[..., comp]
    p = np.linalg.eigvalsh(t)                      # ascending, tension positive
    k, c = op.constants[2], op.cohesion
    tol = 1e-6*c
    f = [k*p[..., 2]-p[..., 0]-2*c*math.sqrt(k), k*p[..., 1]-p[..., 0]-2*c*math.sqrt(k),
         k*p[..., 2]-p[..., 1]-2*c*math.sqrt(k), p[..., 2]-ratio*c, p[..., 1]-ratio*c]
    code = sum((fi > -tol).astype(int) << b for b, fi in enumerate(f))
    plastic = state[..., 0] > op.history[..., 0]+1e-15
    return np.where(plastic, code, 0)


def label_counts(code):
    names = {0: 'elastic', 1: 'mc-plane', 3: 'mc-edge', 5: 'mc-edge', 7: 'mc-apex-like',
             8: 'cutoff', 9: 'mc+cutoff corner', 24: 'cutoff edge', 25: 'mc+cutoff corner+'}
    out = {}
    for v, n in zip(*np.unique(code, return_counts=True)):
        key = names.get(int(v), f'code{int(v)}')
        out[key] = out.get(key, 0)+int(n)
    return out


def newton(op, q0, ratio, maxit=60, linesearch=True, track=True):
    """CalculiX-like full Newton (optionally Armijo backtracking, never accepting a material cutback)."""
    q = q0.copy(); rows = []; prev = None
    try:
        r, K, s, st = op.evaluate(q)
    except ValueError as e:
        return dict(converged=False, stop=f'start invalid: {e}', iterations=rows), q
    for it in range(maxit+1):
        row = dict(it=it, res_inf=float(np.max(abs(r))))
        if track:
            code = surfaces(op, s, st, ratio)
            row['plastic'] = int(np.sum(code > 0)); row['flips'] = None if prev is None else int(np.sum(code != prev))
            row['flips_plastic_elastic'] = None if prev is None else int(np.sum((code > 0) != (prev > 0)))
            prev = code
        rows.append(row)
        if row['res_inf'] < TOL:
            return dict(converged=True, iterations=rows, n_it=it), q
        if it == maxit:
            break
        with warnings.catch_warnings():
            warnings.simplefilter('error', MatrixRankWarning)
            try:
                dq = spsolve(K, r)
            except MatrixRankWarning:
                return dict(converged=False, stop='singular tangent', iterations=rows), q
        merit = float(r@r)
        for trial in range(24 if linesearch else 1):
            a = 2.**-trial
            try:
                r2, K2, s2, st2 = op.evaluate(q+a*dq)
            except ValueError as e:
                if not linesearch:
                    return dict(converged=False, stop=f'material cutback: {e}', iterations=rows), q
                continue
            if not linesearch or float(r2@r2) <= (1-1e-4*a)*merit:
                q = q+a*dq; r, K, s, st = r2, K2, s2, st2; row['alpha'] = a
                break
        else:
            return dict(converged=False, stop='no Armijo step', iterations=rows), q
    return dict(converged=False, stop=f'{maxit} iterations', iterations=rows), q


def summary(res):
    it = res['iterations']
    out = dict(converged=res['converged'], stop=res.get('stop'), n_iterations=len(it)-1,
               final_res_inf=it[-1]['res_inf'], res_inf_trace=[round(x['res_inf'], 4) for x in it][:61])
    if 'flips' in it[-1]:
        f = [x['flips'] for x in it[1:]]
        out.update(flips_trace=f, flips_plastic_elastic_trace=[x['flips_plastic_elastic'] for x in it[1:]],
                   plastic_trace=[x['plastic'] for x in it])
    a = [x.get('alpha') for x in it[:-1]]
    if any(v is not None and v < 1 for v in a):
        out['alpha_trace'] = a
    return out


def continuation(op, ratio, start, target, q0=None):
    """Lower the flow coefficient from start to target dilation (degrees), Newton at each stage."""
    orig = op.constants[3]; q = np.zeros(op.n) if q0 is None else q0.copy(); cur = start; inc = 1.
    op.constants[3] = coefficient(start) if start < 89 else op.constants[2]
    res, q1 = newton(op, q, ratio, linesearch=True, track=False)
    if not res['converged']:
        op.constants[3] = orig
        return None, f'no root at start {start}'
    q = q1
    while cur > target+1e-12:
        a = max(target, cur-inc)
        op.constants[3] = coefficient(a)
        res, q1 = newton(op, q, ratio, linesearch=True, track=False)
        if res['converged']:
            q, cur, inc = q1, a, min(5., 2*inc)
        else:
            inc /= 2
            if inc < 1/256:
                op.constants[3] = orig
                return None, f'stalled at {cur}'
    op.constants[3] = orig
    return q, 'ok'


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('snapshot', type=Path); ap.add_argument('--library', type=Path, required=True)
    ap.add_argument('--cutoff-ratio', type=float, required=True); ap.add_argument('--root', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--parts', default='sweep,root,basin,unique')
    a = ap.parse_args(); parts = a.parts.split(',')
    t0 = time.monotonic(); rep = dict(cutoff_ratio=a.cutoff_ratio)
    with native_material(a.library, a.cutoff_ratio) as update:
        op = FrozenOperator(a.snapshot, update)
        k = op.constants[2]; psi0 = op.constants[3]
        phi = math.degrees(math.asin((k-1)/(k+1))); rep['phi_deg'] = phi
        rep['psi_deg'] = math.degrees(math.asin((psi0-1)/(psi0+1)))
        r0, _, s0, st0 = op.evaluate(np.zeros(op.n))
        rep['start'] = dict(res_inf=float(np.max(abs(r0))), surfaces=label_counts(surfaces(op, s0, st0, a.cutoff_ratio)))

        if 'sweep' in parts:        # H3 threshold + H1 flips: direct Newton from the start, per dilation angle
            rep['sweep'] = {}
            for psi in (15, 17.5, 20, 22.5, 25, 27.5, 30, 35, 40, 50, 60, round(phi, 3)):
                op.constants[3] = coefficient(psi) if psi < phi-1e-6 else k
                for ls in (False, True):
                    res, q = newton(op, np.zeros(op.n), a.cutoff_ratio, linesearch=ls)
                    rep['sweep'][f'psi{psi}_{"armijo" if ls else "plain"}'] = summary(res)
            op.constants[3] = psi0

        root = None
        if 'root' in parts or 'basin' in parts or 'unique' in parts:
            if a.root:
                root = np.load(a.root)['correction']
            else:
                root, why = continuation(op, a.cutoff_ratio, 30., rep['psi_deg'])
                rep['root_source'] = why
            if root is not None:
                r, K, s, st = op.evaluate(root)
                rep['root'] = dict(res_inf=float(np.max(abs(r))), surfaces=label_counts(surfaces(op, s, st, a.cutoff_ratio)),
                                   norm=float(np.linalg.norm(root)), max_abs=float(np.max(abs(root))))
                if 'root' in parts:     # H2: tangent at the solution
                    Kd = K.toarray(); Ks = (Kd+Kd.T)/2
                    ev = np.linalg.eigvals(Kd); evs = np.linalg.eigvalsh(Ks)
                    sv = np.linalg.svd(Kd, compute_uv=False)
                    _, Ke, _, _ = op.evaluate(np.zeros(op.n))   # compare: tangent at start
                    sv0 = np.linalg.svd(Ke.toarray(), compute_uv=False)
                    op.constants[3] = k                            # associated tangent at the same displacement
                    _, Ka, _, _ = op.evaluate(root); op.constants[3] = psi0
                    sva = np.linalg.svd(Ka.toarray(), compute_uv=False)
                    rep['root']['tangent'] = dict(
                        n=int(op.n), asym_rel=float(np.linalg.norm(Kd-Kd.T)/np.linalg.norm(Kd)),
                        min_real_eig=float(np.min(ev.real)), n_eig_real_negative=int(np.sum(ev.real < 0)),
                        n_complex=int(np.sum(abs(ev.imag) > 1e-9*np.max(abs(ev)))),
                        sym_part_min_eig=float(evs[0]), sym_part_n_negative=int(np.sum(evs < 0)),
                        sym_part_lowest5=[float(x) for x in evs[:5]],
                        smallest_sv=[float(x) for x in sv[-5:]], largest_sv=float(sv[0]),
                        cond=float(sv[0]/sv[-1]), cond_at_start=float(sv0[0]/sv0[-1]),
                        smallest_sv_at_start=float(sv0[-1]), smallest_sv_associated_same_point=float(sva[-1]))
                if 'basin' in parts:    # H3: Newton from points on the line start -> root, and random kicks
                    rep['basin'] = {}
                    for t in (.01, .03, .1, .2, .3, .5, .7, .9, 1.):
                        for ls in (False, True):
                            res, q = newton(op, (1-t)*root, a.cutoff_ratio, linesearch=ls)
                            sm = summary(res); sm['back_to_root'] = float(np.max(abs(q-root))) if res['converged'] else None
                            rep['basin'][f't{t}_{"armijo" if ls else "plain"}'] = sm
                    rng = np.random.default_rng(1)
                    for eps in (1e-3, 1e-2, 1e-1, .3):
                        for j in range(3):
                            d = rng.normal(size=op.n); d *= eps*np.max(abs(root))/np.max(abs(d))
                            res, q = newton(op, root+d, a.cutoff_ratio, linesearch=False)
                            sm = summary(res); sm['back_to_root'] = float(np.max(abs(q-root))) if res['converged'] else None
                            rep['basin'][f'random{eps}_{j}'] = sm
                if 'unique' in parts:   # H2: does the 15 deg solution depend on the path?
                    rep['unique'] = {}
                    for start in (round(phi, 3), 50., 40., 30., 25., 20.):
                        q, why = continuation(op, a.cutoff_ratio, start, rep['psi_deg'])
                        d = None if q is None else float(np.max(abs(q-root)))
                        rep['unique'][f'from{start}'] = dict(status=why, max_diff_to_root=d,
                                                            rel=None if d is None else d/float(np.max(abs(root))))
    rep['seconds'] = time.monotonic()-t0
    a.output.write_text(json.dumps(rep, indent=1, default=float)+'\n')
    print(json.dumps({k: v for k, v in rep.items() if k not in ('sweep', 'basin')}, indent=1, default=float)[:4000])


if __name__ == '__main__':
    main()
