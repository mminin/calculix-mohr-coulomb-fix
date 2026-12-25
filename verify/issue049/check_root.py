"""Reduced-model checks for issue #49: same Newton failure, and not a collapse. 2026-12-22.

Works on a native capture (verify/newton_snapshot.py) of the first iteration of the failing increment, with the
accepted history frozen at the increment start, and the native CalculiX material routine (same harness as #20).
External force is built independently from the input deck (gravity ramp UP, CLOAD ramp DOWN) and checked
against the captured external force.

1. replay: the assembled residual and tangent at the captured state match native.
2. plain Newton (full steps, as CalculiX) towards the increment's target release, recording residual traces and
   any exact repetition (cycle period).
3. root: load continuation in substeps from the increment start to the target, plain Newton in each substep.
   If it reaches the target, a balanced state exists there.
4. stiffness: smallest singular value of the tangent at that state, against the elastic tangent of the same mesh.
usage (repo root): check_root.py SNAPSHOT INPUT.inp OUT.json [--maxit 80]
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import time
import warnings

import numpy as np
from scipy.sparse.linalg import LinearOperator, MatrixRankWarning, eigsh, splu, spsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent/'issue020'))
from newton_direction import FrozenOperator, assemble_stiffness, native_material
from frozen_loads import gravity_forces

LIB = '_work/publication/8616cd1-default-2.21-point.so'
RATIO = .2840254
TOL = .01   # N, max nodal force residual (as #20)


def deck_loads(op, inp):
    s, m = op.snapshot, op.snapshot.meta
    co = s.read('co', (m['nk'], 3)); dofs = s.read('nactdof', (m['nk'], m['mt']), s.integer)
    roots = {}
    for node, axis in zip(*np.where(dofs[:, 1:3] > 0)):
        roots[(*co[node, :2], axis+1)] = int(dofs[node, axis+1]-1)
    lines = Path(inp).read_text().split('\n')
    nodes = {}; i = next(k for k, l in enumerate(lines) if l.upper().startswith('*NODE'))+1
    while not lines[i].startswith('*') or lines[i].startswith('**'):
        if lines[i].strip() and not lines[i].startswith('**'):
            f = lines[i].split(','); nodes[int(f[0])] = (float(f[1]), float(f[2]))
        i += 1
    k = next(j for j, l in enumerate(lines) if l.upper().startswith('*CLOAD, AMPLITUDE=DOWN'))+1
    cload = np.zeros(op.n)
    while not lines[k].startswith('*'):
        if lines[k].strip():
            f = lines[k].split(','); eq = roots.get((*nodes[int(f[0])], int(f[1])))
            if eq is not None: cload[eq] += float(f[2])
        k += 1
    gravity = gravity_forces(op.eq, op.volume, 3100., 1.62*np.array([0., -1.]), op.n)
    return gravity, cload


def solve(K, r):
    with warnings.catch_warnings():
        warnings.simplefilter('error', MatrixRankWarning)
        return spsolve(K.tocsc(), r)


def newton(op, q, maxit, linesearch=False):
    """Full Newton steps (as CalculiX); with linesearch, Armijo backtracking on |r|^2 (diagnostic only)."""
    rows = []
    try:
        r, K, s, st = op.evaluate(q)
    except ValueError as e:
        return False, q, rows, f'material cutback: {e}'
    for it in range(maxit+1):
        res = float(np.max(abs(r))); rows.append(res)
        if res < TOL:
            return True, q, rows, 'converged'
        if it == maxit or not np.isfinite(res) or res > 1e20:
            return False, q, rows, f'{it} iterations'
        try:
            dq = solve(K, r)
        except MatrixRankWarning:
            return False, q, rows, 'singular tangent'
        merit = float(r@r)
        for k in range(30 if linesearch else 1):
            al = 2.**-k
            try:
                r2, K2, s2, st2 = op.evaluate(q+al*dq)
            except ValueError as e:
                if linesearch: continue
                return False, q, rows, f'material cutback: {e}'
            if not linesearch or float(r2@r2) <= (1-1e-4*al)*merit:
                break
        else:
            return False, q, rows, 'no Armijo step'
        q = q+al*dq; r, K, s, st = r2, K2, s2, st2
    return False, q, rows, f'{maxit} iterations'


def period(rows, tail=20):
    """Smallest p with the last `tail` residuals repeating with period p to 1e-9 relative."""
    x = np.array(rows[-tail-12:])
    for p in range(1, 11):
        a, b = x[p:], x[:-p]
        if len(a) >= tail and np.all(abs(a-b) <= 1e-9*np.maximum(abs(a), 1e-30)):
            return p
    return None


def smallest_sv(K):
    lu = splu(K.tocsc())
    A = LinearOperator(K.shape, matvec=lambda x: lu.solve(lu.solve(x, trans='T')), dtype=float)
    w = eigsh(A, k=1, which='LM', return_eigenvectors=False, tol=1e-8)
    return float(1/np.sqrt(w[0]))


def elastic_matrix(op):
    """Isotropic tangent for engineering shear, as used by op.matrix()."""
    E, nu = op.constants[:2]
    G = E/(2*(1+nu))
    D = np.zeros((6, 6))
    D[:3, :3] = E*nu/((1+nu)*(1-2*nu))
    D[np.arange(3), np.arange(3)] += 2*G
    D[3:, 3:] = G*np.eye(3)
    return D


def main():
    p = argparse.ArgumentParser()
    p.add_argument('snapshot'); p.add_argument('input'); p.add_argument('output', type=Path)
    p.add_argument('--maxit', type=int, default=80)
    p.add_argument('--accept', action='store_true', help='accept each converged substep (update history), '
                   'i.e. follow the incremental plastic path instead of one frozen increment')
    p.add_argument('--linesearch', action='store_true', help='Armijo backtracking (full increment and substeps)')
    p.add_argument('--skip-full', action='store_true', help='skip the full-increment plain Newton')
    p.add_argument('--only-full', action='store_true', help='only checks 1-2 (seconds): replay and plain Newton')
    p.add_argument('--from-accepted', action='store_true', help='start Newton from the accepted displacement '
                   '(vini.bin) instead of CalculiX\'s extrapolated first iterate (vold)')
    a = p.parse_args()
    t0 = time.monotonic()
    snap = Path(a.snapshot)
    if a.from_accepted:
        tmp = Path(tempfile.mkdtemp(prefix='from-accepted-'))
        for f in snap.iterdir():
            if f.is_file(): (tmp/f.name).symlink_to(f.resolve())
        (tmp/'vold.bin').unlink(); (tmp/'vold.bin').symlink_to((snap/'vini.bin').resolve())
        snap = tmp
    with native_material(LIB, RATIO) as update:
        op = FrozenOperator(snap, update)
        lam0, dlam, lam1 = np.fromfile(Path(a.snapshot)/'load_fraction.bin')
        gravity, cload = deck_loads(op, a.input)
        ext = lambda lam: lam*gravity+(1-lam)*cload
        rep = dict(snapshot=a.snapshot, start='accepted displacement' if a.from_accepted else 'extrapolated first iterate', input=a.input, release_start=lam0, release_target=lam1,
                   equations=op.n, elements=len(op.elements),
                   load_check_N=float(np.max(abs(ext(lam1)-op.external))))
        # 1 replay
        r, K, s, st = op.evaluate(np.zeros(op.n))
        if a.from_accepted:
            rep['start_unbalance_at_start_release_N'] = float(np.max(abs(ext(lam0)-op.force(s))))
        rep['replay'] = None if a.from_accepted else dict(residual_vs_native_rhs=float(np.max(abs(r-op.rhs))/max(np.max(abs(op.rhs)), 1e-30)),
                             matrix_vs_native=float(abs(K-op.native_matrix).max()/abs(op.native_matrix).max()))
        op.external = ext(lam1)
        # 2 plain Newton on the whole increment
        ok, _, rows, why = (True, None, [], 'skipped') if a.skip_full else newton(op, np.zeros(op.n), a.maxit, a.linesearch)
        rep['plain_newton_full_increment'] = dict(converged=ok, stop=why, iterations=len(rows)-1,
                                                  res_inf_N=[float('%.6g' % x) for x in rows],
                                                  exact_cycle_period=None if ok else period(rows))
        if a.only_full:
            rep['seconds'] = time.monotonic()-t0
            a.output.write_text(json.dumps(rep, indent=1, default=float)+'\n')
            pn = rep['plain_newton_full_increment']
            print(f"replay {rep['replay']}  load check {rep['load_check_N']:.3g} N")
            print(f"plain Newton: {pn['stop']}, period {pn['exact_cycle_period']}; {rep['seconds']:.0f} s")
            return
        # 3 continuation in substeps
        q = np.zeros(op.n); lam = lam0; h = dlam/8; steps = []
        while lam < lam1-1e-15 and h > dlam/4096:
            nxt = min(lam1, lam+h); op.external = ext(nxt)
            ok, q1, rows, why = newton(op, q, 100, a.linesearch)
            steps.append(dict(release=float(nxt), converged=ok, iterations=len(rows)-1, stop=why,
                              res_min_N=min(rows) if rows else None, res_last_N=rows[-6:]))
            if ok:
                q, lam, h = q1, nxt, min(2*h, dlam/2)
                if a.accept:
                    op.history = op.evaluate(q)[3].copy()
            else:
                h /= 2
        reached = bool(lam >= lam1-1e-15)
        np.save(a.output.with_suffix('.q.npy'), q)
        rep['continuation'] = dict(accept=a.accept, linesearch=a.linesearch, reached_target=reached, last_balanced_release=float(lam), substeps=steps)
        # 4 stiffness
        r, K, s, st = op.evaluate(q)
        D = op.native_tangent.copy()
        D[...] = elastic_matrix(op)
        Ke = op.matrix(D)
        rep['stiffness'] = dict(at='target' if reached else 'last balanced release',
                                residual_N=float(np.max(abs(r))),
                                smallest_sv=smallest_sv(K), smallest_sv_elastic=smallest_sv(Ke))
        rep['stiffness']['ratio_to_elastic'] = rep['stiffness']['smallest_sv']/rep['stiffness']['smallest_sv_elastic']
    rep['seconds'] = time.monotonic()-t0
    a.output.write_text(json.dumps(rep, indent=1, default=float)+'\n')
    pn = rep['plain_newton_full_increment']; c = rep['continuation']; k = rep['stiffness']
    print(f"replay {rep['replay']}  load check {rep['load_check_N']:.3g} N")
    print(f"plain Newton: {pn['stop']}, period {pn['exact_cycle_period']}")
    print(f"continuation reached {c['reached_target']} (last {c['last_balanced_release']:.6f}), {len(c['substeps'])} substeps")
    print(f"smallest sv {k['smallest_sv']:.3g} vs elastic {k['smallest_sv_elastic']:.3g} (ratio {k['ratio_to_elastic']:.3f}); {rep['seconds']:.0f} s")


if __name__ == '__main__':
    main()
