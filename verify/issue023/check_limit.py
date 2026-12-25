#!/usr/bin/env python3
"""Issue 023: *STATIC,RELAXATION past a known limit load (tests/data/issue023-shear-limit.inp).

One unit C3D8 in simple shear with all normal strains held, perfectly plastic Mohr-Coulomb with phi=30,
psi=0, c=1. Without dilation no normal stress builds up, so the shear strength is exactly
c*cos(phi)=0.8660254; the applied shear force ramps to 1.0. Checks:
  1. the step stops natively with exit 201 (increment below the minimum or too many cutbacks), .relax written;
  2. no increment is accepted above the strength, and the last accepted load is within 1 % below it;
  3. every failed attempt ends on a single NO EQUILIBRIUM line (no further relaxation in the same attempt);
  4. the printed shear stress of the last accepted increment equals the applied load to the equilibrium
     criterion (RATIO 1e-5; the deck has one free equation, so the ratio is the relative force imbalance;
     the 2026-12 check used 1e-6 absolute, tighter than the criterion, which only local damping met by
     chance) and does not exceed the strength; PEEQ is nonnegative.
usage: check_limit.py BINARY OUTDIR   (exit 0 if all checks pass; writes OUTDIR/result.json)
"""
import json
import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STRENGTH = math.cos(math.radians(30.))


def main():
    binary, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=False)
    deck = ROOT/'tests/data/issue023-shear-limit.inp'
    (out/'job.inp').write_bytes(deck.read_bytes())
    env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    start = time.monotonic()
    with open(out/'job.log', 'w') as log:
        rc = subprocess.run([str(binary), '-i', 'job'], cwd=out, env=env, stdout=log,
                            stderr=subprocess.STDOUT, timeout=600).returncode
    elapsed = time.monotonic()-start
    text = (out/'job.log').read_text(errors='replace')
    accepted = [float(r.split()[5]) for r in (out/'job.sta').read_text().splitlines()
                if len(r.split()) == 7 and r.split()[2].isdigit()]
    failures = {}
    attempt = None
    for line in text.splitlines():
        m = re.match(r' increment (\d+) attempt (\d+)', line)
        if m:
            attempt = m.groups()
        elif 'relaxation:' in line and attempt is not None:
            failures.setdefault(attempt, []).append('NO EQUILIBRIUM' in line)
    repeated = [a for a, v in failures.items() if True in v and (v.count(True) > 1 or v[-1] is not True)]
    # last printed stress block (sxz is column 5 of the six components)
    blocks = re.split(r' stresses \(elem, integ\.pnt\.,sxx,syy,szz,sxy,sxz,syz\)', (out/'job.dat').read_text())
    last = [l.split() for l in blocks[-1].splitlines() if len(l.split()) == 8 and l.split()[0] == '1']
    sxz = [float(r[6]) for r in last]
    peeq = [float(x) for x in re.findall(r'^\s+1\s+\d+\s+(\S+)\s*$', (out/'job.dat').read_text(), re.M)]
    checks = {
        'native_exit_201': rc == 201,
        'cutback_stop_message': ('increment size smaller than minimum' in text) or ('too many cutbacks' in text),
        'relax_file_written': (out/'job.relax').is_file(),
        'none_accepted_above_strength': bool(accepted) and max(accepted) <= STRENGTH,
        'last_accepted_within_1_percent': bool(accepted) and accepted[-1] >= .99*STRENGTH,
        'one_failed_relaxation_per_attempt': not repeated,
        'last_stress_equals_load': len(sxz) == 8 and all(abs(s-accepted[-1]) <= 1e-5*accepted[-1]+1e-7 for s in sxz),
        'stress_not_above_strength': len(sxz) == 8 and max(sxz) <= STRENGTH*(1+1e-9),
        'peeq_nonnegative': bool(peeq) and min(peeq) >= 0.,
    }
    result = dict(scope=__doc__, binary=str(binary), native_exit=rc, elapsed_seconds=elapsed, strength=STRENGTH,
                  accepted_loads=accepted, failed_attempts=sum(1 for v in failures.values() if True in v),
                  last_sxz=sxz, max_peeq=max(peeq) if peeq else None, checks=checks, passed=all(checks.values()))
    (out/'result.json').write_text(json.dumps(result, indent=1)+'\n')
    for k, v in checks.items():
        print(('PASS ' if v else 'FAIL ')+k)
    print(f"last accepted {accepted[-1] if accepted else None:.6f} of strength {STRENGTH:.6f}; exit {rc}; {elapsed:.1f} s")
    sys.exit(0 if result['passed'] else 1)


if __name__ == '__main__':
    main()
