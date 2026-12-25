#!/usr/bin/env python3
"""Repeat production SPOOLES factorizations of one healthy captured matrix.

check_repeated_rhs.py factors once and repeats solves, so it cannot see an
intermittently wrong factorization. This check factors again every time and
tests each solution against the original equations (backward error <= 1e-12).
Pass the build's spooles.c directory and the SPOOLES tree that it links.
With --expect-failure the unpatched library must show the defect.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
FIXTURE = ROOT/'tests/data/issue029-plate2dpeeq-matrix.txt'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('source', type=Path)
    p.add_argument('spooles', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--repetitions', type=int, default=8000)
    p.add_argument('--threads', type=int, nargs='+', default=[1, 2, 4, 8])
    p.add_argument('--expect-failure', action='store_true')
    a = p.parse_args()
    out, source, lib = a.output.resolve(), a.source.resolve(), a.spooles.resolve()
    out.mkdir(parents=True)
    binary = out/'factor-stress'
    subprocess.run(['cc', '-O2', '-w', '-I', source, '-I', lib, '-DARCH=Linux', '-DSPOOLES', '-DUSE_MT',
                    ROOT/'verify/issue029/factor_stress.c', source/'spooles.c', lib/'MT/src/spoolesMT.a',
                    lib/'spooles.a', '-lpthread', '-lm', '-o', binary], check=True)
    runs = []
    for threads in a.threads:
        folder = out/f'threads-{threads}'
        folder.mkdir()
        env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_') and k != 'NUMBER_OF_CPUS'}
        env.update(CCX_NPROC_EQUATION_SOLVER=str(threads), OMP_NUM_THREADS='1')
        r = subprocess.run([binary, FIXTURE, str(a.repetitions)], cwd=folder, env=env,
                           stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=300)
        m = re.search(r'factorizations (\d+) bad (\d+) worst_bad (\S+) worst_good (\S+)', r.stderr)
        if not m or r.returncode not in (0, 1) or int(m[1]) != a.repetitions:
            raise SystemExit(f'invalid run at {threads} threads: exit {r.returncode} {r.stderr[-300:]}')
        used = {int(n) for n in re.findall(r'Using (\d+) threads', (folder/'spooles.out').read_text())}
        # SPOOLES caps the threads at the number of fronts (three for this matrix).
        if threads > 1 and used != {min(threads, 3)}:
            raise SystemExit(f'requested {threads} factorization threads, observed {sorted(used)}')
        runs.append(dict(threads=threads, observed_threads=sorted(used), factorizations=int(m[1]), bad=int(m[2]),
                         worst_bad=float(m[3]), worst_good=float(m[4])))
        print(runs[-1], flush=True)
    serial_good = all(r['bad'] == 0 for r in runs if r['threads'] == 1)
    failed = any(r['bad'] for r in runs)
    passed = serial_good and failed == a.expect_failure
    (out/'results.json').write_text(json.dumps(dict(scope=__doc__, expect_failure=a.expect_failure,
                                                    runs=runs, passed=passed), indent=1)+'\n')
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
