#!/usr/bin/env python3
"""Issue 023/027: native *STATIC,RELAXATION on the circular opening, against implicit CalculiX on the same mesh.

The deck is benchmarks/tunnel.py's (quarter annulus, CPE8, hydrostatic in-situ stress, internal pressure
ramped P0 -> PI, perfectly plastic Mohr-Coulomb) on a coarse mesh (NR=20 radial elements, first size 0.1,
480 elements): the benchmark's 2,880-element mesh needs more than a day of relaxation. Both runs use the same
20 fixed increments (*STATIC,DIRECT), so they solve the same discrete equations on the same load grid.
Passing: both complete the unloading, every relaxation increment reaches equilibrium, and relaxation matches
implicit CalculiX with the benchmark's closed-form limits: plastic radius and wall displacement within
0.5 %, s_r within 1e-2 p0 and s_t within 2e-2 p0 along y = 0 for r < 10. The errors of both against
Salencon's closed form are recorded; on this coarse mesh they are information, not a pass condition.
usage: check_tunnel.py BINARY OUTDIR [PSI ...]   (default PSI 30 0; writes OUTDIR/result.json)
"""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'benchmarks'))
import tunnel  # noqa: E402


NR, H0, DT = 20, 0.1, 0.05


def run(binary, d, lines):
    d.mkdir()
    (d/'job.inp').write_text('\n'.join(lines)+'\n')
    env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    start = time.monotonic()
    with open(d/'job.log', 'w') as log:
        try:
            rc = subprocess.run([str(binary), '-i', 'job'], cwd=d, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=7200).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    text = (d/'job.log').read_text(errors='replace')
    rows = [r.split() for r in (d/'job.sta').read_text().splitlines() if len(r.split()) == 7 and r.split()[2].isdigit()]
    return dict(native_exit=rc, elapsed_seconds=time.monotonic()-start, accepted_increments=len(rows),
                step_time_reached=float(rows[-1][5]) if rows else 0., failed_relaxations=text.count('NO EQUILIBRIUM'),
                equilibria=len(re.findall(r'\(equilibrium\)', text)))


def axis(fn):
    xy, B = tunnel.frd_blocks(fn)
    S, U, PE = tunnel.last(B, 'STRESS'), tunnel.last(B, 'DISP'), tunnel.last(B, 'PE')
    ns = sorted((n for n in xy if abs(xy[n][1]) < 1e-9), key=lambda n: xy[n][0])
    r = np.array([xy[n][0] for n in ns])
    pe = np.array([PE[n][0] for n in ns])
    yl = np.where(pe > 1e-7)[0]
    i = yl.max() if len(yl) else 0
    R = r[i]+(r[i+1]-r[i])*pe[i]/max(pe[i]-pe[i+1], 1e-30) if len(yl) else tunnel.RI
    return dict(r=r, sr=-np.array([S[n][0] for n in ns]), st=-np.array([S[n][1] for n in ns]), R=R, u=U[ns[0]][0])


def main():
    binary, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    psis = [float(p) for p in sys.argv[3:]] or [30., 0.]
    out.mkdir(parents=True, exist_ok=False)
    result = dict(scope=__doc__, binary=str(binary), mesh=dict(nr=NR, h0=H0), increment=DT, runs={})
    for psi in psis:
        base = tunnel.deck(psi, nr=NR, h0=H0)
        i = base.index('*STATIC')
        assert base.count('*STATIC') == 1 and base[i+1] == '0.02, 1., 1e-6, 0.05'
        res = {}
        for name, card in (('newton', '*STATIC,DIRECT'), ('relax', '*STATIC,DIRECT,RELAXATION')):
            lines = list(base); lines[i] = card; lines[i+1] = f'{DT}, 1.'
            res[name] = run(binary, out/f'psi{psi:g}-{name}', lines)
        ok = all(v['native_exit'] == 0 and v['step_time_reached'] >= 1-1e-9 for v in res.values())
        ok = ok and res['relax']['failed_relaxations'] == 0
        if ok:
            a, b = (axis(str(out/f'psi{psi:g}-{n}'/'job.frd')) for n in ('newton', 'relax'))
            m = a['r'] < 10.
            res['relax_vs_newton'] = dict(R=abs(b['R']-a['R'])/a['R'], u=abs(b['u']-a['u'])/abs(a['u']),
                                          sr=float(np.abs(b['sr'][m]-a['sr'][m]).max()/tunnel.P0),
                                          st=float(np.abs(b['st'][m]-a['st'][m]).max()/tunnel.P0))
            e = res['relax_vs_newton']
            ok = e['R'] <= 5e-3 and e['u'] <= 5e-3 and e['sr'] <= 1e-2 and e['st'] <= 2e-2
            res['closed_form_info'] = {n: tunnel.closed_form_errors(str(out/f'psi{psi:g}-{n}'/'job.frd'), psi)
                                       for n in ('newton', 'relax')}
        res['passed'] = bool(ok)
        result['runs'][f'psi{psi:g}'] = res
        print(f"psi {psi:g}: newton exit {res['newton']['native_exit']} ({res['newton']['elapsed_seconds']:.0f} s), "
              f"relax exit {res['relax']['native_exit']} ({res['relax']['elapsed_seconds']:.0f} s, "
              f"{res['relax']['equilibria']} equilibria, {res['relax']['failed_relaxations']} failed)" +
              (f"; relax vs newton: R {e['R']:.2%}, u {e['u']:.2%}, s_r {e['sr']:.1e} p0, s_t {e['st']:.1e} p0; "
               f"closed form (newton/relax) u {res['closed_form_info']['newton']['u']:.2%}/"
               f"{res['closed_form_info']['relax']['u']:.2%}" if 'relax_vs_newton' in res else '') +
              (' PASS' if ok else ' FAIL'))
    result['passed'] = all(r['passed'] for r in result['runs'].values())
    (out/'result.json').write_text(json.dumps(result, indent=1, default=float)+'\n')
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
