"""Independent equilibrium check of printed case-A states, 2026-12-22.

Internal force = sum over elements of B^T sigma dV from the stresses CalculiX printed (*EL PRINT S), assembled with
the case-A kinematics of a capture of the same mesh. External force is built from the input deck alone: gravity
(*DLOAD Eall GRAV, amplitude UP: 0 -> 1 over step 2) plus nodal loads (*CLOAD, amplitude DOWN: 1 -> 0 over step 2).
Positive control: the capture's own native stress and residual (external = native force + RHS).
usage (repo root): check_printed_equilibrium.py CAPTURE_DIR JOB.inp JOB.dat OUT.json
"""
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
from newton_direction import FrozenOperator
from frozen_loads import gravity_forces

capture, inp, dat, out = map(Path, sys.argv[1:5])
op = FrozenOperator(capture, update=None)
s, m = op.snapshot, op.snapshot.meta
co = s.read('co', (m['nk'], 3)); dofs = s.read('nactdof', (m['nk'], m['mt']), s.integer)
roots = {}
for node, axis in zip(*np.where(dofs[:, 1:3] > 0)):
    roots[(*co[node, :2], axis+1)] = int(dofs[node, axis+1]-1)
assert len(roots) == op.n

lines = inp.read_text().split('\n')
nodes = {}
i = 0
while not lines[i].upper().startswith('*NODE'): i += 1
i += 1
while not lines[i].startswith('*') or lines[i].startswith('**'):
    if not lines[i].startswith('**'):
        f = lines[i].split(','); nodes[int(f[0])] = (float(f[1]), float(f[2]))
    i += 1
# the step-2 CLOAD block (amplitude DOWN) and gravity
start = next(k for k, l in enumerate(lines) if l.upper().startswith('*CLOAD, AMPLITUDE=DOWN'))
cload = np.zeros(op.n); k = start+1; fixed_loaded = 0
while not lines[k].startswith('*'):
    f = lines[k].split(','); label, axis, value = int(f[0]), int(f[1]), float(f[2])
    eq = roots.get((*nodes[label], axis))
    if eq is None: fixed_loaded += 1
    else: cload[eq] += value
    k += 1
gl = next(l for l in lines if re.match(r'(?i)^eall, *grav', l)).split(',')
density = float(next(lines[j+1] for j, l in enumerate(lines) if l.upper().startswith('*DENSITY')))
gravity = gravity_forces(op.eq, op.volume, density, float(gl[2])*np.array([float(gl[3]), float(gl[4])]), op.n)


def external(t):
    return t*gravity+(1-t)*cload


def floor_of_printing(stress):
    """Force error from printing stresses with 7 significant digits."""
    rounded = np.array([float(f'{x:.6e}') for x in stress.ravel()]).reshape(stress.shape)
    return float(np.max(abs(op.force(rounded)-op.force(stress))))


rep = dict(capture=str(capture), equations=op.n, elements=len(op.elements), cload_dofs_on_supports=fixed_loaded,
           gravity_force_inf=float(np.max(abs(gravity))), cload_force_inf=float(np.max(abs(cload))))
# positive control at the capture time
t0 = m['time']
native_ext = op.force(op.native_stress)+op.rhs
rep['control'] = dict(step_time=t0, max_abs_diff_independent_vs_native_external=float(np.max(abs(external(t0)-native_ext))),
                      native_residual_inf=float(np.max(abs(op.rhs))), print_rounding_floor=floor_of_printing(op.native_stress))

# printed states
index = {int(e)+1: j for j, e in enumerate(op.elements)}
blocks = []; cur = None; time = None
for line in open(dat):
    if line.strip().startswith('stresses'):
        time = float(line.split()[-1]); cur = np.full((len(op.elements), 27, 6), np.nan); blocks.append((time, cur)); continue
    if cur is not None:
        p = line.split()
        if len(p) == 8 and p[0].isdigit():
            cur[index[int(p[0])], int(p[1])-1] = [float(x) for x in p[2:]]
        elif p and not p[0].isdigit():
            cur = None
rep['states'] = []
for total, S in blocks:
    t = total-1.
    if not np.isfinite(S).all() or t < 0:
        rep['states'].append(dict(total_time=total, skipped='incomplete or step 1')); continue
    r = external(t)-op.force(S)
    rep['states'].append(dict(total_time=total, release=t, residual_inf_N=float(np.max(abs(r))),
                              residual_l2_N=float(np.linalg.norm(r)), external_inf_N=float(np.max(abs(external(t)))),
                              print_rounding_floor_N=floor_of_printing(S), residual_inf_over_external_inf=float(np.max(abs(r))/np.max(abs(external(t))))))
out.write_text(json.dumps(rep, indent=1)+'\n')
print(json.dumps(rep, indent=1))
