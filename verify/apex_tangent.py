"""Issue 011 regression against the actual Fortran material routine.

Usage: python3 verify/apex_tangent.py patched=<material.so> [before=<material.so>]

Construct strictly interior apex returns from positive plastic multipliers.
Check associated/non-associated flow, rotated axes, two increment sizes and
constant/linearly hardening cohesion. The hardening apex tangent is nonzero;
only perfect plasticity pins the stress independently of the trial strain.
"""
import sys

import numpy as np

from material_point import Point, differentiate
from mc_reference import MohrCoulomb, to_vec

TOL = 1e-6


def cases():
    rotation, _ = np.linalg.qr(np.random.default_rng(11011).normal(size=(3, 3)))
    rotation[:, 0] *= np.linalg.det(rotation)
    for phi, psi, E, cohesion in ((30., 10., 1000., 1.), (30., 30., 1000., 1.),
                                  (67.2773, 15., 3e10, 1854586.), (67.2773, 67.2773, 3e10, 1854586.)):
        for hardening in (0., 10*cohesion):
            for scale in (1., .1):
                for axes in (np.eye(3), rotation):
                    material = dict(E=E, nu=.25, phi=phi, psi=psi, c=cohesion)
                    mat = MohrCoulomb(E, .25, phi, psi, cohesion)
                    dm = np.sqrt(2*(mat.m**2 + 1)/3)
                    multipliers = scale*np.array([2e-5, 1e-5, 5e-6])/dm
                    peeq = dm*multipliers.sum()
                    apex_factor = 2*np.sqrt(mat.k)/(mat.k - 1)
                    apex = apex_factor*(cohesion + hardening*peeq)
                    flows = np.array([[mat.m, 0, -1.], [0, mat.m, -1.], [mat.m, -1., 0]])
                    plastic = multipliers @ flows
                    trial = apex + mat.Dp @ plastic
                    strain = to_vec(axes @ np.diag(mat.Cp @ trial) @ axes.T)
                    expected_stress = np.array([apex, apex, apex, 0., 0., 0.])
                    expected_state = np.r_[peeq, to_vec(axes @ np.diag(plastic) @ axes.T)]
                    bulk = E/(3*(1-2*material["nu"]))
                    coefficient = bulk*apex_factor*hardening*dm/(bulk*(mat.m-1) + apex_factor*hardening*dm)
                    tangent = np.zeros((6, 6)); tangent[:3, :3] = coefficient
                    yield material, hardening, strain, expected_stress, expected_state, tangent


def evaluate(library, case):
    material, hardening, strain, expected_stress, expected_state, expected_tangent = case
    point = Point(library, material)
    if hardening:
        point.hardening[:4] = [0., material["c"], 1., material["c"] + hardening]
        point.hardening[800] = 2
    stress, state, tangent, cut = point.update(strain)
    if cut < 1 or not np.isfinite(np.r_[stress, state, tangent.ravel()]).all():
        return False, stress, state, np.inf, np.inf
    zero = np.zeros(7)
    derivative = differentiate(point, strain, zero, h=1e-9)
    derivative_small = differentiate(point, strain, zero, h=1e-10)
    stress_error = np.abs(stress - expected_stress).max()/material["c"]
    state_error = np.abs(state - expected_state).max()/max(np.abs(expected_state).max(), 1e-12)
    tangent_error = np.abs(tangent - expected_tangent).max()/material["E"]
    fd_error = max(np.abs(derivative - expected_tangent).max(),
                   np.abs(derivative_small - expected_tangent).max())/material["E"]
    good = stress_error <= TOL and state_error <= TOL and tangent_error <= TOL and fd_error <= TOL
    return good, stress, state, float(tangent_error), float(fd_error)


def run(patched, before=None):
    passed, controls, unchanged = 0, 0, 0
    worst_tangent = worst_fd = before_tangent = 0.
    all_cases = list(cases())
    for case in all_cases:
        good, stress, state, error, fd = evaluate(patched, case)
        passed += int(good)
        worst_tangent, worst_fd = max(worst_tangent, error), max(worst_fd, fd)
        if before:
            old_good, old_stress, old_state, old_error, _ = evaluate(before, case)
            controls += int(not old_good and old_error > TOL)
            unchanged += int(np.array_equal(stress, old_stress) and np.array_equal(state, old_state))
            before_tangent = max(before_tangent, old_error)
    print(f"apex tangent: {passed}/{len(all_cases)} pass; max tangent error/E {worst_tangent:.3e}, FD error/E {worst_fd:.3e}")
    if before:
        print(f"before fix: {controls}/{len(all_cases)} negative controls; max tangent error/E {before_tangent:.3e}; "
              f"stress and state unchanged bit for bit in {unchanged}/{len(all_cases)}")
    return passed == len(all_cases) and (not before or controls == unchanged == len(all_cases))


if __name__ == "__main__":
    args = dict(arg.split("=", 1) for arg in sys.argv[1:])
    if "patched" not in args or set(args) - {"patched", "before"}:
        sys.exit(__doc__)
    sys.exit(0 if run(args["patched"], args.get("before")) else 1)
