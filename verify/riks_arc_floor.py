"""Separate an accepted-state residual from a rejected Riks arc correction.

Requires a nonsingular captured K, one small-strain CPE8 Mohr-Coulomb material
at temperature one, and the native plane-expansion MPCs. Reconstructs the
accepted displacement from the captured increment, then its stress from
elasticity and the accepted plastic strain. Independent Q8 force integration
recovers its residual. Linear superposition measures that residual's part in
the missed arc intersection; this is a contribution analysis, not a new load
case or proof of a nonlinear equilibrium. A corrective algorithm must reduce
the residual by solving equilibrium.

python3 verify/riks_arc_floor.py CAPTURE RUN/job.riks --output REPORT.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import linalg as sla

from newton_history import numeric_rows
from newton_stall import Snapshot, kinematics


def audit(directory, history):
    s = Snapshot(directory); m = s.meta
    rows = numeric_rows(Path(history), 9)
    if not rows or rows[-1][:2] != [m['step'], m['inc']-1]:
        raise ValueError('history must end at the immediately preceding accepted increment')
    if m['nmat'] != 1 or m['nstate'] != 7:
        raise ValueError('expected one seven-state Mohr-Coulomb material')
    if not s.read('riks_failed', dtype=s.integer)[0]:
        raise ValueError('expected a rejected Riks correction')
    elcon = s.read('elcon', (1, m['ntmat'], m['ncmat']+1))
    metadata = s.read('nelcon', (1, 2), s.integer)
    if metadata[0, 0] != -53 or m['ntmat'] != 2 or elcon[0, 1, 0] != 1.:
        raise ValueError('expected explicit temperature-one Mohr-Coulomb properties')
    E, nu = elcon[0, 1, 1:3]
    G = E/(2*(1+nu))
    D = np.zeros((6, 6)); D[:3, :3] = E*nu/((1+nu)*(1-2*nu))
    D[np.arange(3), np.arange(3)] += 2*G
    D[3:, 3:] = 2*G*np.eye(3)  # tensor shear input
    elements, nodes, equations, B, volume = kinematics(s)
    active = equations >= 0
    displacement = s.read('vold', (m['nk'], m['mt']))[nodes, 1:3].reshape(-1, 16)
    increment = s.read('riks_increment')
    local_increment = np.zeros_like(displacement)
    local_increment[active] = increment[equations[active]]
    accepted_displacement = displacement-local_increment
    state = s.read('xstate', (m['ne'], 27, 7))[elements]
    accepted_state = s.read('xstateini', (m['ne'], 27, 7))[elements]
    initial = s.read('prestr', (m['ne'], 27, 6))[elements] if m['iprestr'] else np.zeros((len(elements), 27, 6))
    native_stress = s.read('sti', (m['ne'], 27, 6))[elements]
    def stress(local, plastic):
        strain = np.zeros_like(initial)
        strain[:, :, [0, 1, 3]] = np.einsum('egji,ei->egj', B, local)*np.array([1., 1., .5])
        return initial+np.einsum('ij,egj->egi', D, strain-plastic)
    identity_error = float(np.max(abs(stress(displacement, state[:, :, 1:])-native_stress)))
    stress_scale = max(1., float(np.max(abs(native_stress))))
    if identity_error/stress_scale > 1e-9:
        raise ValueError('capture does not satisfy the supported small-strain stress identity')
    accepted_stress = stress(accepted_displacement, accepted_state[:, :, 1:])
    local_force_change = np.einsum('egji,egj,eg->ei', B,
                                   (native_stress-accepted_stress)[:, :, [0, 1, 3]], volume)
    force_change = np.zeros(m['n'])
    np.add.at(force_change, equations[active], local_force_change[active])
    reference = s.read('riks_reference'); factors = s.read('riks_factors')
    rhs = s.read('rhs'); weight = s.read('riks_weight')
    centre_residual = rhs+(rows[-1][3]-factors[0])*reference+force_change
    A = s.matrix()
    try:
        lu = sla.splu(A.tocsc())
    except RuntimeError as error:
        raise ValueError('singular K requires a bordered geometry audit') from error
    direction = lu.solve(reference).astype(np.longdouble)
    length = np.sqrt(np.sum(weight*direction*direction))
    if not np.isfinite(length) or length <= 0 or np.any(weight < 0):
        raise ValueError('invalid continuation direction or weights')
    unit = direction/length
    def project(vector):
        return vector-unit*np.sum(weight*unit*vector)
    def norm(vector):
        return float(np.sqrt(np.sum(weight*vector*vector)))
    particular = lu.solve(rhs)
    transverse = project(increment+particular.astype(np.longdouble))
    old_contribution = project(lu.solve(centre_residual).astype(np.longdouble))
    fractions = s.read('load_fraction')
    arc = float(m['time']*fractions[1]/fractions[2])
    radius = norm(transverse); without_old = norm(transverse-old_contribution)
    return dict(scope=__doc__.split('\n\n')[1], accepted_factor=rows[-1][3],
                current_trial_factor=float(factors[0]),
                accepted_centre_residual_inf=float(np.max(abs(centre_residual))),
                current_residual_inf=float(np.max(abs(rhs))),
                current_stress_identity_error=identity_error,
                requested_arc=arc, minimum_linearized_arc=radius,
                discriminant=arc*arc-radius*radius,
                projected_old_residual_correction_norm=norm(old_contribution),
                minimum_linearized_arc_without_old_residual=without_old,
                old_residual_changes_intersection=bool(radius > arc and without_old < arc),
                mechanical_solve_backward_error=float(np.max(abs(A@particular-rhs)/np.maximum(
                    abs(A)@abs(particular)+abs(rhs), np.finfo(float).tiny))),
                history_sha256=hashlib.sha256(Path(history).read_bytes()).hexdigest(),
                captured_files_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                       for p in s.path.iterdir() if p.suffix == '.bin' or p.name == 'meta.json'})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('history', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.snapshot, args.history)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if not k.endswith('sha256')}, indent=2))
