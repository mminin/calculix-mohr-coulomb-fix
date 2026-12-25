"""Audit the final printed state of case A runs with a hold step (add_hold_step.py), issue #49.

Per run: unbalanced force of the printed stresses against gravity alone (assembled independently of CalculiX's solver),
worst excess over the ORIGINAL rate-independent Mohr-Coulomb / tension cut-off surface, peak settlement and plastic strain.
Between runs: largest displacement and stress differences from the first run.
usage (repo root): check_hold_state.py CAPTURE_DIR OUT.json LABEL=JOB.dat [LABEL=JOB.dat ...]
"""
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'issue020'))
from newton_direction import FrozenOperator
from frozen_loads import gravity_forces

C, RATIO, SP = 1.833498e6, .2840254, np.sin(np.radians(68.7171)); CP = np.sqrt(1-SP**2)


def last_blocks(path):
    """Rows of the last printed stress, plastic strain and displacement tables, with the total time of the stresses."""
    out = {}; rows = None
    for line in open(path):
        head = line.split()
        if not head: continue
        if head[0] in ('stresses', 'equivalent', 'displacements'):
            rows = []; out[head[0]] = (float(head[-1]), rows)
        elif rows is not None and head[0].isdigit(): rows.append(line)
    return {k: (t, np.array([[float(x) for x in l.split()] for l in r])) for k, (t, r) in out.items()}


def main():
    op = FrozenOperator(Path(sys.argv[1]), update=None); index = {int(e)+1: j for j, e in enumerate(op.elements)}
    gravity = gravity_forces(op.eq, op.volume, 3100., 1.62*np.array([0., -1.]), op.n)
    rep, first = dict(gravity_nodal_force_max_N=float(abs(gravity).max()), runs={}), None
    for item in sys.argv[3:]:
        label, path = item.split('=', 1); b = last_blocks(path); time, s = b['stresses']
        S = np.full((len(op.elements), 27, 6), np.nan)
        S[[index[int(e)] for e in s[:, 0]], s[:, 1].astype(int)-1] = s[:, 2:]
        assert np.isfinite(S).all()
        T = S[..., [[0, 3, 4], [3, 1, 5], [4, 5, 2]]]; p = np.linalg.eigvalsh(T)
        shear = ((p[..., 2]-p[..., 0])+(p[..., 2]+p[..., 0])*SP-2*C*CP)/C
        u = b['displacements'][1]; u = u[np.argsort(u[:, 0]), 1:3]
        r = dict(total_time=time, unbalanced_force_max_N=float(abs(gravity-op.force(S)).max()),
                 shear_yield_excess_over_c=float(shear.max()), tension_excess_over_c=float((p[..., 2]/C-RATIO).max()),
                 displacement_max_mm=float(1e3*np.linalg.norm(u, axis=1).max()), peeq_max=float(b['equivalent'][1][:, 2].max()))
        if first is None: first = (S, u)
        else:
            ds = abs(S-first[0]).max(-1)/C
            r.update(displacement_difference_max_mm=float(1e3*np.linalg.norm(u-first[1], axis=1).max()),
                     stress_difference_max_over_c=float(ds.max()), point_slots_with_stress_difference_over_1pct_c=int((ds > .01).sum()), point_slots=int(ds.size))
        rep['runs'][label] = r
    Path(sys.argv[2]).write_text(json.dumps(rep, indent=1)+'\n'); print(json.dumps(rep, indent=1))


if __name__ == '__main__': main()
