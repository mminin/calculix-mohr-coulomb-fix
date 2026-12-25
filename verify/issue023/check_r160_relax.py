#!/usr/bin/env python3
"""Issue 023: *STATIC,RELAXATION against Newton on the r160 reproducer (case-A crop, phi 68.7, psi 15).

Both runs use tests/data/issue020-r160.inp with the release step on the same 20 fixed increments
(*STATIC,DIRECT, 0.0214 of 0.4273), NODE PRINT U / EL PRINT PEEQ for all nodes and elements, and the
deck's tension cutoff CCX_MC_TCUT_RATIO=0.2840254 (as check_attempts.py and the 2026-12-23 receipt).
Passing: both exit 0 at the full step time, every relaxation increment reaches equilibrium, and the
largest nodal displacement difference over the largest displacement is below 1e-3 at full release
(the 2026-12-23 receipt with local damping: 5.3e-5).
usage: check_r160_relax.py BINARY OUTDIR [extra *STATIC parameters for the relaxation card, e.g. DAMPING=LOCAL]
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
DECK = ROOT/'tests/data/issue020-r160.inp'
OLD = '*STATIC\n0.006335270404815675, 0.42732231378555319, 1e-6, 0.05\n'
NEW = '0.02136611568927766, 0.4273223137855532, 1e-6, 0.05\n'
PRINTS = '*NODE PRINT, NSET=Nall\nU\n*EL PRINT, ELSET=Eall\nPEEQ\n*END STEP'


def deck(card):
    text = DECK.read_text()
    assert text.count(OLD) == 1 and text.rstrip().endswith('*END STEP')
    text = text.replace(OLD, card+'\n'+NEW)
    return text[:text.rstrip().rfind('*END STEP')]+PRINTS+'\n'


def run(binary, d, text, timeout):
    d.mkdir()
    (d/'job.inp').write_text(text)
    env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CCX_MC_TCUT_RATIO='0.2840254')
    start = time.monotonic()
    with open(d/'job.log', 'w') as log:
        try:
            rc = subprocess.run([str(binary), '-i', 'job'], cwd=d, env=env, stdout=log,
                                stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = 'timeout'
    log = (d/'job.log').read_text(errors='replace')
    steps = [int(m) for m in re.findall(r'relaxation: step \d+ increment \d+ (\d+) pseudo-steps', log)]
    return dict(native_exit=rc, elapsed_seconds=time.monotonic()-start,
                equilibria=len(re.findall(r'\(equilibrium\)', log)), failed=log.count('NO EQUILIBRIUM'),
                pseudo_steps=sum(steps), max_pseudo_steps=max(steps, default=0))


def blocks(path):
    """{time: {'u': {node: (3,)}, 'peeq': {(elem, ip): value}}} from the .dat."""
    out, mode, t = {}, None, None
    for line in Path(path).read_text().splitlines():
        s = line.strip().lower()
        if s.startswith('displacements (') and 'set nall' in s:
            mode, t = 'u', float(s.split()[-1]); out.setdefault(t, {'u': {}, 'peeq': {}})
        elif s.startswith('equivalent plastic strain') and 'set eall' in s:
            mode, t = 'peeq', float(s.split()[-1]); out.setdefault(t, {'u': {}, 'peeq': {}})
        elif s.startswith('displacements (') or s.startswith('stresses') or (s and s[0].isalpha()):
            mode = None
        elif mode and s:
            p = s.split()
            if mode == 'u':
                out[t]['u'][int(p[0])] = np.array([float(x) for x in p[1:4]])
            else:
                out[t]['peeq'][(int(p[0]), int(p[1]))] = float(p[2])
    return out


def main():
    binary, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    extra = ''.join(','+p for p in sys.argv[3:])
    out.mkdir(parents=True, exist_ok=False)
    res = dict(scope=__doc__, binary=str(binary), deck=str(DECK.relative_to(ROOT)), relax_card_extra=extra)
    res['newton'] = run(binary, out/'newton', deck('*STATIC,DIRECT'), 1800)
    res['relax'] = run(binary, out/'relax', deck('*STATIC,DIRECT,RELAXATION'+extra), 3600)
    a, b = blocks(out/'newton'/'job.dat'), blocks(out/'relax'/'job.dat')
    times = sorted(set(a) & set(b))
    res['matched_loads'] = len(times)
    ok = all(res[k]['native_exit'] == 0 for k in ('newton', 'relax')) and res['relax']['failed'] == 0
    if times:
        diffs = []
        for t in times:
            ua, ub = a[t]['u'], b[t]['u']
            scale = max(np.abs(v).max() for v in ua.values())
            diffs.append(max(np.abs(ua[n]-ub[n]).max() for n in ua)/scale)
        last = times[-1]
        pa, pb = a[last]['peeq'], b[last]['peeq']
        res.update(final_time=last, max_u_full_release=max(np.abs(v).max() for v in a[last]['u'].values()),
                   max_u_relative_difference_full_release=diffs[-1],
                   max_u_relative_difference_any_load=max(diffs),
                   peeq_max=max(pa.values()), peeq_max_abs_difference=max(abs(pa[k]-pb[k]) for k in pa))
        ok = ok and len(times) == 20 and abs(last-0.4273223) < 1e-6 and diffs[-1] < 1e-3
    res['passed'] = bool(ok)
    (out/'result.json').write_text(json.dumps(res, indent=1, default=float)+'\n')
    print(json.dumps({k: v for k, v in res.items() if k != 'scope'}, default=float))
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
