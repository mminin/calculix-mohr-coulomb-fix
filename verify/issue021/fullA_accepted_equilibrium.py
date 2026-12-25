"""Independent equilibrium audit of every printed accepted state of full case A runs (issue #21, 2026-12-23).

Internal force = sum of B^T sigma dV from the printed stresses (*EL PRINT S), with the case-A kinematics of a capture
of the same mesh. External force from the input deck alone:
  step 2 (release ramp, total time 1..2): t*gravity + (1-t)*CLOAD, t = total-1 (amplitudes UP and DOWN);
  step 3 (hold, total time > 2): gravity only (*DLOAD OP=NEW amplitude ONE, *CLOAD OP=NEW empty).
Residual per equation, reported
  - as traction: |r| / sqrt(smallest adjacent element area), compared with cohesion (the measure of
    020-case-a-printed-equilibrium.json, which found 92 % of c at release .963 with the stock force test);
  - as traction with the global smallest element size (the upper bound used on the crop, #21 comment 335);
  - against patch 0031's local scale, recomputed from the printed stresses: per equation the summed magnitudes of
    the element force contributions (0031 accepts when max |r|/scale <= 0.005, scale floored at 1e-5 qam, qam taken as the native value at the capture).
Also: what 0031's tolerance itself permits, 0.005*scale as traction, largest and median over the roof region
(|x| <= 600 m, depth <= 150 m, the #49 crop).
usage (repo root): fullA_accepted_equilibrium.py CAPTURE_DIR JOB.inp OUT.json LABEL=JOB.dat [LABEL=JOB.dat ...]
"""
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'issue020'))
from newton_direction import FrozenOperator
from frozen_loads import gravity_forces

C = 1.833498e6
capture, inp, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
op = FrozenOperator(capture, update=None)
s, m = op.snapshot, op.snapshot.meta
co = s.read('co', (m['nk'], 3)); dofs = s.read('nactdof', (m['nk'], m['mt']), s.integer)
roots, where = {}, np.zeros((op.n, 3))
for node, axis in zip(*np.where(dofs[:, 1:3] > 0)):
    q = int(dofs[node, axis+1]-1); roots[(*co[node, :2], axis+1)] = q; where[q] = [co[node, 0], co[node, 1], axis+1]
assert len(roots) == op.n

lines = inp.read_text().split('\n')
nodes, i = {}, 0
while not lines[i].upper().startswith('*NODE'): i += 1
i += 1
while not lines[i].startswith('*') or lines[i].startswith('**'):
    if not lines[i].startswith('**'):
        f = lines[i].split(','); nodes[int(f[0])] = (float(f[1]), float(f[2]))
    i += 1
start = next(k for k, l in enumerate(lines) if l.upper().startswith('*CLOAD, AMPLITUDE=DOWN'))
cload = np.zeros(op.n); k = start+1
while not lines[k].startswith('*'):
    f = lines[k].split(','); eq = roots.get((*nodes[int(f[0])], int(f[1])))
    if eq is not None: cload[eq] += float(f[2])
    k += 1
gls = [l for l in lines if re.match(r'(?i)^eall, *grav', l)]
assert len(set(gls)) == 1, gls  # same gravity in steps 2 and 3
gl = gls[0].split(',')
density = float(next(lines[j+1] for j, l in enumerate(lines) if l.upper().startswith('*DENSITY')))
gravity = gravity_forces(op.eq, op.volume, density, float(gl[2])*np.array([float(gl[3]), float(gl[4])]), op.n)
hold = any(l.upper().startswith('*CLOAD, OP=NEW') for l in lines)


def external(total):
    if total > 2.+1e-9:
        assert hold
        return gravity
    t = total-1.
    return t*gravity+(1-t)*cload


area = op.volume.sum(1); size = np.full(op.n, np.inf)
for e in range(len(op.elements)):
    for q in op.eq[e][op.eq[e] >= 0]: size[q] = min(size[q], np.sqrt(area[e]))
hmin = float(size.min())


def local_scale(stress):
    """0031's per-equation force scale: summed magnitudes of the element contributions."""
    local = np.einsum('egai,ega,eg->ei', op.B, stress[:, :, [0, 1, 3]], op.volume)
    result = np.zeros(op.n)
    np.add.at(result, op.eq[op.active], abs(local[op.active]))
    return result


QAM = 24050398298.438  # native qa of case A at the capture (#21 body, 2026-12-14); 0031 floors its scale at 1e-5 qam
rng = np.random.default_rng(21)


def printing_noise(stress):
    """Force change from a half-unit change in the 7th printed digit of every stress, random signs: the floor below
    which an audit of printed stresses cannot resolve residuals."""
    e = np.floor(np.log10(np.where(stress == 0, 1., abs(stress))))
    return float(np.max(abs(op.force(.5*10**(e-6)*rng.choice([-1., 1.], stress.shape)))))


def rounded(x):
    """Stresses as printed with 7 significant digits (the .dat format)."""
    e = np.floor(np.log10(np.where(x == 0, 1., abs(x))))
    return np.round(x/10**e, 6)*10**e


t0 = m['time']
rep = dict(capture=str(capture), input=str(inp), equations=op.n, elements=len(op.elements), smallest_element_size_m=hmin,
           cohesion_Pa=C, control=dict(step_time=t0, independent_vs_native_external_max_N=float(np.max(abs(external(1+t0)-op.external))),
                                        printing_floor_N=float(np.max(abs(op.force(rounded(op.native_stress))-op.force(op.native_stress)))),
                                        printing_noise_N=printing_noise(op.native_stress)),
           runs={})
index = {int(e)+1: j for j, e in enumerate(op.elements)}
for item in sys.argv[4:]:
    label, dat = item.split('=', 1)
    states = []; cur = None; total = None

    def finish():
        if cur is None: return
        S = cur
        if not np.isfinite(S).all() or total <= 1.:
            states.append(dict(total_time=total, skipped='incomplete or step 1')); return
        r = external(total)-op.force(S); a = abs(r); tr = a/size; sc = np.maximum(local_scale(S), 1e-5*QAM)
        q = int(np.argmax(tr)); permitted = .005*sc/size
        near = (abs(where[:, 0]) <= 600.) & (where[:, 1] >= -150.)  # the #49 crop region: roof and cavity surroundings
        states.append(dict(
            total_time=total, step=3 if total > 2+1e-9 else 2, release=min(total-1., 1.),
            residual_inf_N=float(a.max()), printing_noise_N=printing_noise(S),
            worst_traction_over_c=float(tr[q]/C), worst_at=dict(x=float(where[q, 0]), y=float(where[q, 1]), dir=int(where[q, 2]),
                                                                 residual_N=float(a[q]), element_size_m=float(size[q])),
            worst_traction_over_c_in_roof_region=float(tr[near].max()/C),
            upper_bound_traction_over_c_global_hmin=float(a.max()/hmin/C),
            dofs_over_1pct_c=int((tr > .01*C).sum()), dofs_over_0p1pct_c=int((tr > .001*C).sum()),
            local_ratio_recomputed=float((a/sc).max()),
            tolerance_permits_traction_over_c_in_roof_region=float(permitted[near].max()/C),
            tolerance_permits_traction_over_c_median_in_roof_region=float(np.median(permitted[near])/C)))
        print(label, json.dumps(states[-1]), flush=True)

    for line in open(dat):
        if line.strip().startswith('stresses'):
            finish(); total = float(line.split()[-1]); cur = np.full((len(op.elements), 27, 6), np.nan); continue
        if cur is not None:
            p = line.split()
            if len(p) == 8 and p[0].isdigit():
                cur[index[int(p[0])], int(p[1])-1] = [float(x) for x in p[2:]]
            elif p and not p[0].isdigit():
                finish(); cur = None
    finish()
    ok = [x for x in states if 'skipped' not in x]
    w = max(ok, key=lambda x: x['worst_traction_over_c'])
    rep['runs'][label] = dict(dat=dat, printed_states=len(states), audited=len(ok), worst=w,
                              max_local_ratio_recomputed=max(x['local_ratio_recomputed'] for x in ok), states=states)
out.write_text(json.dumps(rep, indent=1)+'\n')
print(json.dumps({k: v for k, v in rep.items() if k != 'runs'}, indent=1))
for label, r in rep['runs'].items(): print(label, json.dumps(r['worst']))
