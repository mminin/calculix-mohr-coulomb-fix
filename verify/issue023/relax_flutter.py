#!/usr/bin/env python3
"""Issue 023: why local damping does not settle the psi = 0 opening, on a frozen replay.

Input: a Newton snapshot of increment 19 (unloading .90 -> .95) of the psi = 0 opening and the native
material library (Codex, 2026-12-23: _work/issue023-codex-20261223/psi0-capture-complete/snapshots/
s2-i1-a1-n1 and point.so). The replay is the constant-temperature, perfectly plastic native-point
replay of that work: every evaluation returns from the increment-start state, as *STATIC,RELAXATION does.
Masses are the native ones (Gershgorin rows of max(elastic, captured tangent) stiffness), the ratio the
native one (largest unbalanced over mean internal equation force), criterion 1e-5.

Reports
  1. replay consistency against the captured native stress, residual and stiffness; Newton from the replay;
  2. the spectrum of M^-1 K at the Newton root (consistent, nonsymmetric tangent): complex pairs, their
     largest argument, and the viscous damping c > |Im|/sqrt(Re) that each mode needs;
  3. update rules on the problem linearized at the root (no active-set changes) and on the frozen
     nonlinear replay: local damping (alpha 0.8 = stock, 0.9), plain viscous (beta), and the adaptive
     viscous damping of patch 0034.
usage: relax_flutter.py SNAPSHOT POINT_SO OUT.json   (about 5 minutes on one core)
"""
from contextlib import contextmanager
import ctypes as ct
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'verify'))
from newton_direction import FrozenOperator  # noqa: E402
from newton_stall import Snapshot, kinematics, captured_constants, unpack  # noqa: E402


@contextmanager
def material(library):
    for k in list(os.environ):
        if k.startswith('CCX_'):
            del os.environ[k]
    source = (ROOT/'verify/material_batch.c').read_text()
    library = Path(library).resolve()
    with tempfile.TemporaryDirectory(prefix='issue023-point-') as tmp:
        c = Path(tmp)/'batch.c'
        so = c.with_suffix('.so')
        c.write_text(source)
        subprocess.run(['cc', '-O2', '-shared', '-fPIC', str(c), str(library),
                        '-Wl,-rpath,'+str(library.parent), '-o', str(so)], check=True)
        handle = ct.CDLL(str(so))
        fun = handle.mc_batch
        A = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        fun.argtypes = [ct.c_int, A, ct.c_double]+[A]*6

        def update(constants, cohesion, strain, history):
            initial = history.copy()
            stress = np.zeros_like(strain)
            state = np.zeros_like(history)
            T = np.zeros((*strain.shape[:-1], 6, 6))
            cut = np.zeros(strain.shape[:-1])
            fun(stress.size//6, constants, cohesion, np.ascontiguousarray(strain), initial, stress, state, T, cut)
            if not np.array_equal(initial, history):
                raise ValueError('accepted history mutated')
            if not all(np.isfinite(x).all() for x in [stress, state, T, cut]) or np.any(cut < 1):
                raise ValueError('invalid material trial')
            return stress, state, T
        yield update


class Operator(FrozenOperator):
    """Codex's replay operator (temperature-free material row of the opening deck)."""

    def __init__(self, path, update):
        self.snapshot = s = Snapshot(path)
        m = s.meta
        assert m['itg_bytes'] == 4 and m['nstate'] == 7 and m['ntmat'] == 1 and m['npmat'] == 2 and m['nmat'] == 1
        elas = s.read('elcon', (1, 1, m['ncmat']+1))[0, 0]
        p = s.read('plicon', (1, 1, 5))[0, 0]
        assert elas[0] == 0 and p[0] == 0 and p[1] == p[3] and p[2] == 0
        self.constants = captured_constants(elas[1:])
        self.cohesion = float(p[1])
        E, nu = self.constants[:2]
        G = E/(2*(1+nu))
        self.elements, nodes, self.eq, self.B, self.volume = kinematics(s)
        self.active = self.eq >= 0
        self.n = m['n']
        self.update = update
        D = np.zeros((6, 6))
        D[:3, :3] = E*nu/((1+nu)*(1-2*nu))
        D[np.arange(3), np.arange(3)] += 2*G
        D[3:, 3:] = 2*G*np.eye(3)
        pre = s.read('prestr', (m['ne'], 27, 6))[self.elements]
        self.strain = np.linalg.solve(D, pre.reshape(-1, 6).T).T.reshape(pre.shape)
        v = s.read('vold', (m['nk'], m['mt']))[nodes, 1:3].reshape(-1, 16)
        self.strain[:, :, [0, 1, 3]] += np.einsum('egai,ei->ega', self.B, v)*[1, 1, .5]
        self.history = s.read('xstateini', (m['ne'], 27, 7))[self.elements].copy()
        self.native_stress = s.read('sti', (m['ne'], 27, 6))[self.elements]
        self.rhs = s.read('rhs')
        self.native_matrix = s.matrix()
        self.external = self.force(self.native_stress)+self.rhs
        self.D = D.copy()
        self.D[3:, 3:] = G*np.eye(3)

    def response(self, q):
        local = np.zeros(self.eq.shape)
        local[self.active] = q[self.eq[self.active]]
        strain = self.strain.copy()
        strain[:, :, [0, 1, 3]] += np.einsum('egai,ei->ega', self.B, local)*[1, 1, .5]
        stress, state, T = self.update(self.constants, self.cohesion, strain, self.history)
        f = self.force(stress)
        return self.external-f, f, stress, state, T


def ratio_of(r, f):
    return float(np.max(abs(r))/np.mean(abs(f)))


def rule(kind, rows, par):
    """Pseudo-step update v <- v(r), q += v, with the native mass for that damping."""
    if kind == 'local':
        mass = 1.1*(1+par)/4*rows
    else:
        mass = 1.1*(1+.8)/4*rows if kind == 'viscous' else 1.1/4*rows
    st = dict(v=np.zeros(len(rows)), r=None, c=[])

    def step(r):
        v = st['v']
        if kind == 'local':
            v = v+(r-par*abs(r)*np.sign(v))/mass
        elif kind == 'viscous':
            v = par*v+r/mass
        else:  # adaptive, as patch 0034: c = 2 (|dF|_{M^-1}/|du|_M)^(1/2), capped at 1.9
            c = 0.
            if st['r'] is not None:
                dr = r-st['r']
                du2, df2 = float(v@(mass*v)), float(dr@(dr/mass))
                if du2 > 0 and df2 > 0:
                    c = min(2*np.sqrt(np.sqrt(df2/du2)), 1.9)
            st['c'].append(c)
            v = ((2-c)*v+2*r/mass)/(2+c)
        st['v'], st['r'] = v, r.copy()
        return v
    return step, st


def main():
    snapshot, library, output = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    report = dict(scope=__doc__, snapshot=str(snapshot), library=str(library))
    with material(library) as update:
        op = Operator(snapshot, update)
        r, f, s, st, T = op.response(np.zeros(op.n))
        K0 = op.matrix(T)
        report['replay'] = dict(stress=float(np.max(abs(s-op.native_stress))), rhs=float(np.max(abs(r-op.rhs))),
                                matrix=float(abs(K0-op.native_matrix).max()/abs(op.native_matrix).max()))
        Ke = op.matrix(np.broadcast_to(op.D, (*s.shape[:2], 6, 6)))
        rows = np.maximum(np.asarray(abs(Ke).sum(axis=1)).ravel(), np.asarray(abs(op.native_matrix).sum(axis=1)).ravel())
        q = np.zeros(op.n)
        newton = []
        for _ in range(15):
            newton.append(ratio_of(r, f))
            if newton[-1] < 1e-10:
                break
            q += spsolve(op.matrix(T).tocsc(), r)
            r, f, s, st, T = op.response(q)
        root, root_set = q.copy(), np.any(st != op.history, axis=-1)
        report['newton'] = dict(ratios=newton, plastic_points=int(root_set.sum()), max_correction=float(abs(root).max()))
        K = op.matrix(T).tocsr()
        fmean = float(np.mean(abs(f)))
        Kd = K.toarray()
        mass = 1.1*(1+.8)/4*rows
        lam = np.linalg.eigvals(Kd/mass[:, None])
        cplx = np.abs(lam.imag) > 1e-12*np.abs(lam)
        need = np.abs(lam.imag)/np.sqrt(np.maximum(lam.real, 1e-300))
        bands = []
        for lo, hi in ((0, 1e-3), (1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, 10)):
            m = (abs(lam) >= lo) & (abs(lam) < hi)
            bands.append(dict(abs_lambda=[lo, hi], modes=int(m.sum()), complex=int((m & cplx).sum()),
                              max_argument_deg=float(np.degrees(abs(np.angle(lam[m]))).max()) if m.any() else 0.,
                              viscous_damping_needed=float(need[m].max()) if m.any() else 0.))
        report['spectrum_stock_mass'] = dict(
            nonsymmetry=float(abs(Kd-Kd.T).max()/abs(Kd).max()), modes=len(lam), negative_real=int((lam.real < 0).sum()),
            complex=int(cplx.sum()), min_abs=float(abs(lam).min()), max_abs=float(abs(lam).max()),
            max_argument_deg=float(np.degrees(abs(np.angle(lam))).max()), viscous_damping_needed=float(need.max()),
            bands=bands)
        print(json.dumps(report['replay']), json.dumps(report['spectrum_stock_mass']), flush=True)

        cases = [('local', .8), ('local', .9), ('viscous', .93), ('viscous', .95), ('adaptive', None)]
        for label, residual, steps in (('linearized', lambda q: (-(K@(q-root)), None), 20000),
                                       ('nonlinear', lambda q: op.response(q), 8000)):
            out = []
            for kind, par in cases:
                step, state = rule(kind, rows, par)
                q = np.zeros(op.n)
                t = time.monotonic()
                for k in range(steps+1):
                    res = residual(q)
                    rr = res[0]
                    ratio = float(np.max(abs(rr))/fmean) if res[1] is None else ratio_of(rr, res[1])
                    if ratio < 1e-5 or not np.isfinite(ratio) or ratio > 1e2:
                        break
                    q += step(rr)
                d = dict(rule=kind, parameter=par, pseudo_steps=k, ratio=ratio, settled=ratio < 1e-5,
                         diverged=bool(ratio > 1e2 or not np.isfinite(ratio)),
                         max_difference_from_newton=float(np.max(abs(q-root))), seconds=time.monotonic()-t)
                if label == 'nonlinear':
                    d['plastic_set_difference_from_newton'] = int((np.any(res[3] != op.history, axis=-1) != root_set).sum())
                if state['c']:
                    d['adaptive_c_last'] = state['c'][-1]
                    d['adaptive_c_median'] = float(np.median(state['c']))
                out.append(d)
                print(label, json.dumps(d), flush=True)
            report[label] = out
    output.write_text(json.dumps(report, indent=1)+'\n')


if __name__ == '__main__':
    main()
