"""Repeat plate2dpeeq with a given binary N times; report per-run max |diff| of each STRESS component vs a reference FRD.
usage: repeat_plate.py BINARY REFERENCE_FRD WORKDIR INPUT N THREADS"""
import os, subprocess, sys, shutil, json
from pathlib import Path
binary, ref, work, inp, n, th = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), int(sys.argv[5]), sys.argv[6]
def stress(path):
    frames, cur, on = [], None, False
    for line in path.read_text().splitlines():
        if line.startswith(' -4  STRESS'):
            cur = {}; frames.append(cur); on = True; continue
        if on and line.startswith(' -3'):
            on = False; continue
        if on and line.startswith(' -1'):
            node = int(line[3:13]); vals = [float(line[13+12*i:25+12*i]) for i in range(6)]
            cur[node] = vals
    return frames
R = stress(ref)
names = ['SXX', 'SYY', 'SZZ', 'SXY', 'SYZ', 'SZX']
smax = max(abs(v) for f in R for vals in f.values() for v in vals)
work.mkdir(parents=True, exist_ok=True); rows = []
env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CCX_NPROC_EQUATION_SOLVER=th, NUMBER_OF_CPUS=th,
           CCX_NPROC_STIFFNESS='1', CCX_NPROC_RESULTS='1')
for i in range(n):
    d = work/f'r{i}'; d.mkdir(exist_ok=True); shutil.copy(inp, d/'plate2dpeeq.inp')
    rc = subprocess.run([binary, 'plate2dpeeq'], cwd=d, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT).returncode
    A = stress(d/'plate2dpeeq.frd'); assert len(A) == len(R)
    diff = [max(abs(a[k][c]-r[k][c]) for a, r in zip(A, R) for k in r) for c in range(6)]
    rows.append(dict(run=i, exit=rc, max_abs_diff=dict(zip(names, diff))))
    shutil.rmtree(d)
out = dict(binary=binary, threads=th, runs=n, reference=str(ref), largest_stress_value=smax,
           worst=dict((c, max(r['max_abs_diff'][c] for r in rows)) for c in names),
           runs_with_SYZ_above_6p18e_11=sum(r['max_abs_diff']['SYZ'] > 6.183843e-11 for r in rows),
           exits=sorted(set(r['exit'] for r in rows)))
print(json.dumps(out))
