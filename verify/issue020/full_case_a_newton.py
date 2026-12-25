"""2026-12-22: plain Newton (no line search, history frozen) on the full case-A stall capture
(_work/issue020/lc-capture-00/snapshots/s2-i34-a1-n3, step 2 increment 34 iteration 3, 42,376 equations).
usage (repo root): full_case_a_newton.py PSI_DEG OUT.json"""
import sys, json, time, numpy as np
sys.path.insert(0, 'verify'); sys.path.insert(0, 'verify/issue020')
from newton_direction import FrozenOperator, native_material
from hypotheses import newton, summary, label_counts, surfaces
from flow_seed import coefficient
psi = float(sys.argv[1]); out = sys.argv[2]
t = time.monotonic()
with native_material('_work/publication/8616cd1-default-2.21-point.so', .2840254) as up:
    op = FrozenOperator('_work/issue020/lc-capture-00/snapshots/s2-i34-a1-n3', up)
    if psi < 68: op.constants[3] = coefficient(psi)
    res, q = newton(op, np.zeros(op.n), .2840254, maxit=80, linesearch=False)
    sm = summary(res); sm['seconds'] = time.monotonic()-t
    r, _, s, st = op.evaluate(q); sm['surfaces_end'] = label_counts(surfaces(op, s, st, .2840254))
    root = np.load('_work/publication/original-A-flow-seed-v1/root.npz')['correction']
    sm['max_diff_to_codex_root_m'] = float(np.max(abs(q-root))) if psi < 15.01 else None
json.dump(sm, open(out, 'w'), indent=1); print(psi, sm['converged'], sm['n_iterations'], sm['final_res_inf'], round(sm['seconds']))
