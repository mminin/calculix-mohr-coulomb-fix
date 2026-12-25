"""Issue 012: six-plane apex returns, including hardening and strain history.

Usage: python3 verify/apex_return.py patched=MATERIAL_SO [before=MATERIAL_SO]

Expected states are constructed from nonnegative multipliers of all six
planes, independently of CalculiX's sector selection. The perfect-plastic
random sweep also checks an independent enumeration of all active sets.
"""
import sys

import numpy as np

from material_point import Point, differentiate
from mc_reference import MohrCoulomb, to_vec

TOL = 1e-6


def cases():
    rng = np.random.default_rng(12012)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    materials = ((30., 10., 1000., 1.), (30., 30., 1000., 1.),
                 (67.2773, 15., 3e10, 1854586.),
                 (67.2773, 67.2773, 3e10, 1854586.))
    for phi, psi, E, c in materials:
        material = dict(E=E, nu=.25, phi=phi, psi=psi, c=c)
        mat = MohrCoulomb(E, .25, phi, psi, c)
        dm = np.sqrt(2*(mat.m**2+1)/3)
        flows = np.array([b for _, b in mat.planes])
        for table in (np.array([[0., c]]), np.array([[0., c], [.001, 1.1*c], [.003, 1.15*c]])):
            for peeq in (1e-5, .002, .005):
                for sample in range(8):
                    weights = np.ones(6) if sample == 0 else rng.uniform(.05, 1., 6)
                    multipliers = weights/weights.sum()*peeq/dm
                    plastic = multipliers @ flows
                    axes = np.eye(3) if sample % 2 == 0 else rotation
                    history = np.zeros(7)
                    if sample >= 4:
                        history[0] = .0005
                        history[1:] = rng.normal(scale=1e-5, size=6)
                    ep = history[0] + peeq
                    cohesion = np.interp(ep, table[:, 0], table[:, 1])
                    apex_factor = 2*np.sqrt(mat.k)/(mat.k-1)
                    apex = apex_factor*cohesion
                    strain = history[1:] + to_vec(axes @ np.diag(mat.Cp @ np.full(3, apex) + plastic) @ axes.T)
                    stress = np.r_[np.full(3, apex), np.zeros(3)]
                    state = np.r_[ep, history[1:] + to_vec(axes @ np.diag(plastic) @ axes.T)]
                    index = np.searchsorted(table[:, 0], ep, side="right")-1
                    slope = 0. if index == len(table)-1 else np.diff(table[:, 1])[index]/np.diff(table[:, 0])[index]
                    bulk = E/(3*(1-2*material["nu"]))
                    tangent = np.zeros((6, 6))
                    tangent[:3, :3] = bulk*apex_factor*dm*slope/(bulk*(mat.m-1)+apex_factor*dm*slope)
                    yield material, table, strain, history, stress, state, tangent


def evaluate(library, case):
    material, table, strain, history, stress, state, tangent = case
    point = Point(library, material)
    point.hardening[:2*len(table)] = table.ravel()
    point.hardening[800] = len(table)
    actual, updated, stiff, cut = point.update(strain, history)
    if cut < 1 or not np.isfinite(np.r_[actual, updated, stiff.ravel()]).all():
        return False, cut, np.inf
    fd = differentiate(point, strain, history, h=1e-9)
    error = max(np.abs(actual-stress).max()/material["c"],
                np.abs(updated-state).max()/max(np.abs(state).max(), 1e-12),
                np.abs(stiff-tangent).max()/material["E"],
                np.abs(fd-tangent).max()/material["E"])
    return error <= TOL, cut, error


def sweep(library):
    rng = np.random.default_rng(12013)
    total = passed = 0
    for psi in (10., 30.):
        material = dict(E=1000., nu=.25, phi=30., psi=psi, c=1.)
        mat = MohrCoulomb(1000., .25, 30., psi, 1.)
        point = Point(library, material)
        dm = np.sqrt(2*(mat.m**2+1)/3)
        for _ in range(128):
            trial = rng.uniform(-4., 8., 3)
            expected = mat.return_principal(trial)
            if expected is None:
                raise AssertionError("independent positive-dilation reference found no return")
            strain = np.r_[mat.Cp @ trial, np.zeros(3)]
            stress, state, _, cut = point.update(strain)
            total += 1
            passed += int(cut >= 1 and np.isfinite(np.r_[stress, state]).all()
                          and np.abs(stress[:3]-expected[0]).max() <= TOL
                          and abs(state[0]-dm*expected[2]) <= TOL)
    # Zero dilation cannot relieve hydrostatic tension above a perfect-plastic
    # apex. It must still request a cutback, not silently clamp the stress.
    material = dict(E=1000., nu=.25, phi=30., psi=0., c=1.)
    cut = Point(library, material).update(np.r_[np.full(3, .002), np.zeros(3)])[3]
    total += 1
    passed += int(cut < 1)
    return passed, total


def run(patched, before=None):
    checks = list(cases())
    results = [evaluate(patched, case) for case in checks]
    passed = sum(good for good, _, _ in results)
    print(f"six-plane apex: {passed}/{len(checks)}; max error {max(r[2] for r in results):.3e}")
    good, count = sweep(patched)
    print(f"independent random return / inadmissible zero-dilation checks: {good}/{count}")
    controls = 0
    if before:
        controls = sum(evaluate(before, case)[1] < 1 for case in checks)
        print(f"before fix: {controls}/{len(checks)} constructed admissible states request cutbacks")
    return passed == len(checks) and good == count and (not before or controls > 0)


if __name__ == "__main__":
    args = dict(arg.split("=", 1) for arg in sys.argv[1:])
    if "patched" not in args or set(args)-{"patched", "before"}:
        sys.exit(__doc__)
    sys.exit(0 if run(args["patched"], args.get("before")) else 1)
