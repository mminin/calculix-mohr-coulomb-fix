"""Why does Newton wander on some case-A increments? 2026-12-22.

Plain Newton (no line search) on the full case-A capture (step 2 increment 34; accepted history frozen at the
increment start, release .5726776862) towards a chosen target release, with external force built independently
from the input deck (gravity ramp UP, CLOAD ramp DOWN; see check_printed_equilibrium.py). Per iteration it records
the residual, the yield state of all 187,839 points, which points changed state, and how often each point changed.
usage (repo root): wander.py DELTA_RELEASE MAX_ITER OUT.json
"""
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.sparse.linalg import spsolve

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE))
from newton_direction import FrozenOperator, native_material
from frozen_loads import gravity_forces
from hypotheses import surfaces

CAP = '_work/issue020/lc-capture-00/snapshots/s2-i34-a1-n3'
INP = '_work/issue020/lc-capture-00/job.inp'
T0 = .5726776862144468
delta, maxit, out = float(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
ratio = .2840254
names = {0: 'elastic', 1: 'mc', 3: 'mc-edge', 5: 'mc-edge', 8: 'cutoff', 9: 'mc+cutoff', 24: 'cutoff-edge', 25: 'mc+cutoff+'}
with native_material('_work/publication/8616cd1-default-2.21-point.so', ratio) as update:
    op = FrozenOperator(CAP, update)
    s, m = op.snapshot, op.snapshot.meta
    co = s.read('co', (m['nk'], 3)); dofs = s.read('nactdof', (m['nk'], m['mt']), s.integer)
    roots = {}; eqxy = np.zeros((op.n, 2))
    for node, axis in zip(*np.where(dofs[:, 1:3] > 0)):
        roots[(*co[node, :2], axis+1)] = int(dofs[node, axis+1]-1); eqxy[dofs[node, axis+1]-1] = co[node, :2]
    lines = Path(INP).read_text().split('\n')
    nodes = {}; i = next(k for k, l in enumerate(lines) if l.upper().startswith('*NODE'))+1
    while not lines[i].startswith('*'):
        f = lines[i].split(','); nodes[int(f[0])] = (float(f[1]), float(f[2])); i += 1
    k = next(j for j, l in enumerate(lines) if l.upper().startswith('*CLOAD, AMPLITUDE=DOWN'))+1
    cload = np.zeros(op.n)
    while not lines[k].startswith('*'):
        f = lines[k].split(','); eq = roots.get((*nodes[int(f[0])], int(f[1])))
        if eq is not None: cload[eq] += float(f[2])
        k += 1
    gravity = gravity_forces(op.eq, op.volume, 3100., 1.62*np.array([0., -1.]), op.n)
    target = T0+delta
    check = float(np.max(abs(m['time']*gravity+(1-m['time'])*cload-op.external)))
    op.external = target*gravity+(1-target)*cload
    # element centroids from the equations' node coordinates
    cent = np.array([eqxy[e[e >= 0]].mean(0) if np.any(e >= 0) else [np.nan, np.nan] for e in op.eq])
    q = np.zeros(op.n); rows = []; prev = None; flipcount = np.zeros((len(op.elements), 27), int)
    transitions = {}; t = time.monotonic()
    for it in range(maxit+1):
        r, K, st_, sv = op.evaluate(q)
        code = surfaces(op, st_, sv, ratio)
        row = dict(it=it, res_inf=float(np.max(abs(r))), plastic=int(np.sum(code > 0)),
                   worst_xy=[round(float(x), 1) for x in eqxy[int(np.argmax(abs(r)))]])
        if prev is not None:
            ch = code != prev; row['changed'] = int(ch.sum()); flipcount += ch
            if it > maxit//2:
                for a, b in zip(prev[ch], code[ch]):
                    key = f"{names.get(int(a), int(a))}->{names.get(int(b), int(b))}"; transitions[key] = transitions.get(key, 0)+1
        prev = code; rows.append(row)
        if row['res_inf'] < .01:
            break
        q = q+spsolve(K.tocsc(), r)
    chat = flipcount >= 5
    el = np.where(chat.any(1))[0]
    rep = dict(delta_release=delta, target_release=target, load_builder_check_N=check, converged=rows[-1]['res_inf'] < .01,
               iterations=len(rows)-1, seconds=time.monotonic()-t, rows=rows,
               points_changed_5_or_more=int(chat.sum()), elements_with_such_points=int(len(el)),
               their_centroids_xy_bbox=[float(np.nanmin(cent[el, 0])), float(np.nanmax(cent[el, 0])),
                                        float(np.nanmin(cent[el, 1])), float(np.nanmax(cent[el, 1]))] if len(el) else None,
               chattering_centroids=[[round(float(x), 1) for x in cent[e]] for e in el[:400]],
               transitions_second_half=dict(sorted(transitions.items(), key=lambda kv: -kv[1])[:12]))
out.write_text(json.dumps(rep, indent=1)+'\n')
print(delta, rep['converged'], rep['iterations'], round(rep['seconds']), rep['points_changed_5_or_more'], rep['elements_with_such_points'], rep['load_builder_check_N'])
