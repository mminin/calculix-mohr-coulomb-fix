"""MFront comparison at issue 007's actual friction angle (code_aster caps phi at 60).

MFront rounds Mohr-Coulomb edges. Use the existing mfront benchmark's 1% edge
tolerance, retaining the same 29.9-degree transition and 1e-4*c apex smoothing.
This is an independent smoothed model, not an exact sharp-corner reference.
"""
import os
import subprocess

import numpy as np

import edge
from common import MohrCoulomb, Outcome, drive, fresh, write
from mfront import APEX_A, EDGE_TOL, LODE_T, TOL, tfel_env, tool


def behaviour(material, associated=False):
    m = dict(material)
    if associated:
        m["psi"] = m["phi"]
    name = "RecordedRockAssociated" if associated else "RecordedRock"
    def criterion(angle):
        return (f'"MohrCoulomb" {{c : {m["c"]}, phi : {np.radians(angle):.17g}, '
                f'lodeT : {LODE_T:.17g}, a : {APEX_A * m["c"]}}}')
    return name, ["@DSL Implicit;", f"@Behaviour {name};", "@ModellingHypotheses {Tridimensional};",
                  "@Epsilon 1.e-14;", "@Theta 1;", "@Brick StandardElastoViscoPlasticity{",
                  f' stress_potential : "Hooke" {{young_modulus : {m["E"]}, poisson_ratio : {m["nu"]}}},',
                  ' inelastic_flow : "Plastic" {', f'  criterion : {criterion(m["phi"])},',
                  f'  flow_criterion : {criterion(m["psi"])},',
                  '  isotropic_hardening : "Linear" {R0 : 0}', " }", "};"]


def mtest_file(library, name, path, stresses, output, mixed=False):
    lines = [f"@Behaviour<generic> '{library}' '{name}';", "@ExternalStateVariable 'Temperature' 293.15;"]
    strain = np.asarray(path["strain"])
    for k, component in enumerate(("EXX", "EYY", "EZZ", "EXY", "EXZ", "EYZ")):
        kind, values, field = "Strain", strain[:, k], component
        if mixed and k < 2:
            kind, values, field = "Stress", stresses[:, k], ("SXX", "SYY")[k]
        factor = np.sqrt(2) if k >= 3 else 1.0
        evolution = ", ".join(f"{float(i)} : {factor * v:.17e}" for i, v in enumerate([0.0, *values]))
        lines += [f"@Imposed{kind} '{field}' {{{evolution}}};"]
    n = len(strain)
    return lines + [f"@Times {{0., {float(n)} in {n}}};", f"@OutputFile '{output}';", "@OutputFilePrecision 17;"]


def compare_result(filename, rc, reference):
    if rc != 0 or not os.path.exists(filename):
        return np.inf
    rows = np.loadtxt(filename, comments="#", ndmin=2)
    complete = (rows.shape[0] == len(reference) + 1 and rows.shape[1] >= 13 and np.isfinite(rows).all()
                and np.array_equal(rows[:, 0], np.arange(len(rows))))
    if not complete:
        return np.inf
    stresses = rows[1:, 7:13].copy()
    stresses[:, 3:] /= np.sqrt(2)
    return np.abs(stresses - reference).max() / np.abs(reference).max()


def run(root, patched, stock=None):
    material, paths = edge.load_paths()
    directory = os.path.abspath(fresh(os.path.join(root, "mfront")))
    built = {}
    for associated in (False, True):
        name, lines = behaviour(material, associated)
        write(os.path.join(directory, name + ".mfront"), lines)
        with open(os.path.join(directory, "build_" + name + ".log"), "w") as log:
            rc = subprocess.run([tool("mfront"), "--obuild", "--interface=generic", name + ".mfront"], cwd=directory,
                                stdout=log, stderr=subprocess.STDOUT, env=tfel_env(), timeout=120).returncode
        built[associated] = name if rc == 0 else None
    if not all(built.values()):
        return [Outcome("edge_mfront/build", "fail", f"MFront build failed: {built}; see {directory}")]
    library = os.path.join(directory, "src", "libBehaviour.so")
    outcomes = []
    for path in paths:
        for mode in ("strain", "mixed", "associated"):
            associated = mode == "associated"
            stresses, _ = edge.reference(material, path, associated)
            case = f"{path['name']}_{mode}"
            output = case + ".res"
            write(os.path.join(directory, case + ".mtest"),
                  mtest_file(library, built[associated], path, stresses, output, mode != "strain"))
            with open(os.path.join(directory, case + ".log"), "w") as log:
                rc = subprocess.run([tool("mtest"), case + ".mtest"], cwd=directory, stdout=log,
                                    stderr=subprocess.STDOUT, env=tfel_env(), timeout=60).returncode
            filename = os.path.join(directory, output)
            error = compare_result(filename, rc, stresses)
            m = material
            mat = MohrCoulomb(m["E"], m["nu"], m["phi"], m["phi"] if associated else m["psi"], m["c"])
            rounded = any(n >= 2 for _, _, n in drive(mat, np.asarray(path["strain"])))
            limit = EDGE_TOL if rounded else TOL
            outcomes.append(Outcome(f"edge_mfront/{case}", "pass" if error <= limit else "fail",
                                    f"MFront vs sharp reference {error:.2e} (limit {limit:g}{', rounded edge' if rounded else ''}); "
                                    f"exit {rc}; see {directory}/{case}.log"))
    return outcomes
