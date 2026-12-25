"""Isolate the actual CalculiX return and its packed symmetric tangent.

Build from a trusted patched source directory, without the global solver:
  python3 verify/material_point.py build master _work/master/patched/src /tmp/mc.so
  python3 verify/material_point.py check /tmp/mc.so

Requires gfortran and LAPACK/BLAS to build. The wrapper uses the default
32-bit Fortran integers. Thermal strain is absent; callers may supply the native cohesion table.
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))
import edge
from mc_reference import MohrCoulomb


def build_library(target, source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    eigen = "eigsymd.f" if target == "master" else "rs.f"
    files = [source / name for name in ("mohrcoulomb.f", "ident.f", eigen)]
    if (source / "mccutoff.c").exists():
        files.append(source / "mccutoff.c")
    output.parent.mkdir(parents=True, exist_ok=True)
    hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    # Compile the C configuration helper with CC, including when FC comes
    # from an extracted Fortran-only toolchain without a C frontend.
    with tempfile.TemporaryDirectory(prefix="point-build-",dir=output.parent) as temporary:
        objects=[]
        for file in files:
            if file.suffix==".c":
                obj=Path(temporary)/(file.stem+".o")
                subprocess.run(shlex.split(os.environ.get("CC","gcc"))+
                               ["-DARCH=Linux","-fPIC","-O2","-c",str(file),"-o",str(obj)],check=True)
                objects.append(obj)
        subprocess.run(["gfortran", "-std=legacy", "-shared", "-fPIC", "-O2", "-o", str(output),
                        *map(str,(f for f in files if f.suffix!=".c")),*map(str,objects),
                        "-llapack", "-lblas", "-lpthread"], check=True)
    return {"target": target, "library": str(output), "source_sha256": hashes}


class Point:
    def __init__(self, library, material, *, full_tangent=False):
        m = material
        if (not np.isfinite(list(m.values())).all() or m["E"] <= 0 or m["c"] <= 0
                or not -1 < m["nu"] < 0.5 or not 0 <= m["phi"] < 90 or not 0 <= m["psi"] < 90):
            raise ValueError("invalid elastic or Mohr-Coulomb constants")
        self.material = m
        mat = MohrCoulomb(m["E"], m["nu"], m["phi"], m["psi"], m["c"])
        # fifth constant: the HYPERBOLIC flag of patch 0023 (0 = sharp surface); sixth and seventh:
        # the flow-potential eccentricities of patch 0025 (0 = original flow rule); older builds ignore them
        self.constants = np.array([m["E"], m["nu"], mat.k, mat.m, 0.0, 0.0, 0.0], dtype=np.float64)
        self.hardening = np.zeros(802)
        self.hardening[:2], self.hardening[800] = [0, m["c"]], 1
        self.library = ct.CDLL(str(Path(library).resolve()))
        self.full_tangent = full_tangent
        self.function = self.library.mohrcoulomb_full_ if full_tangent else self.library.mohrcoulomb_
        array = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
        integer, real = ct.POINTER(ct.c_int), ct.POINTER(ct.c_double)
        self.function.argtypes = [array] * 6 + [integer, array, array, integer, real, real, real,
                                               integer, integer, integer, ints, real]
        if full_tangent:
            self.function.argtypes += [array]
        self.function.restype = None

    def update(self, strain, state=None):
        strain = np.ascontiguousarray(strain, dtype=np.float64)
        initial = np.zeros(7) if state is None else np.array(state, dtype=np.float64, copy=True)
        if strain.shape != (6,) or initial.shape != (7,) or not np.isfinite(strain).all() or not np.isfinite(initial).all():
            raise ValueError("expected finite six-component strain and seven-component state")
        state, packed, beta, stress = np.zeros(7), np.zeros(21), np.zeros(6), np.zeros(6)
        icmd, elastic, element, ip, nstate = (ct.c_int(v) for v in (1, 0, 1, 1, 7))
        dt, time, total, cut = (ct.c_double(v) for v in (1, 1, 0, 1))
        skew = np.zeros(15)
        extra = (skew,) if self.full_tangent else ()
        self.function(self.constants, self.hardening, state, initial, packed, strain, ct.byref(icmd), beta, stress,
                      ct.byref(elastic), ct.byref(dt), ct.byref(time), ct.byref(total), ct.byref(element),
                      ct.byref(ip), ct.byref(nstate), np.array([1, 3, 1], dtype=np.int32), ct.byref(cut), *extra)
        tangent = np.zeros((6, 6))
        k = 0
        for j in range(6):
            for i in range(j + 1):
                tangent[i, j] = tangent[j, i] = packed[k]
                k += 1
        if self.full_tangent:
            k = 0
            for j in range(1, 6):
                for i in range(j):
                    tangent[i, j] += skew[k]
                    tangent[j, i] -= skew[k]
                    k += 1
        return stress, state, tangent, cut.value


def differentiate(point, strain, state, h=1e-9):
    """Full derivative in engineering strain convention, with state held fixed."""
    columns = []
    for perturbation in np.eye(6) * h:
        plus = point.update(strain + perturbation, state)
        minus = point.update(strain - perturbation, state)
        if plus[3] < 1 or minus[3] < 1:
            raise ValueError("a perturbed return requested a cutback")
        columns.append((plus[0] - minus[0]) / (2 * h))
    derivative = np.column_stack(columns)
    derivative[:, 3:] /= 2  # the routine receives tensor shear strain
    if not np.isfinite(derivative).all():
        raise ValueError("non-finite numerical derivative")
    return derivative


def newton(point, strains, stresses, symmetric):
    """Two free normal strains, the other strains fixed; no line search or cutbacks.

    Both variants use exactly the same stress return and convergence criterion.
    This diagnostic is not CalculiX's full finite-element Newton driver.
    """
    state, previous, iterations = np.zeros(7), np.zeros(6), []
    error = 0.0
    for end, target in zip(strains, stresses):
        strain = end.copy()
        strain[:2] = previous[:2]
        solved = False
        for iteration in range(61):
            stress, updated, tangent, cut = point.update(strain, state)
            if cut < 1 or not np.isfinite(stress).all():
                break
            residual = stress[:2] - target[:2]
            if np.abs(residual).max() <= 1e-8 * point.material["c"]:
                state, previous = updated, strain
                iterations.append(iteration)
                error = max(error, float(np.abs(strain - end).max()))
                solved = True
                break
            if not symmetric:
                tangent = differentiate(point, strain, state)
            try:
                strain[:2] -= np.linalg.solve(tangent[:2, :2], residual)
            except np.linalg.LinAlgError:
                break
        if not solved:
            break
    return {"completed": len(iterations), "total_iterations": sum(iterations),
            "max_iterations": max(iterations, default=0), "max_strain_error": error}


def check(library, recording=edge.DATA):
    material, paths = edge.load_paths(recording)
    point = Point(library, material)
    results = []
    good = True
    for path in paths:
        stresses, peeq = edge.reference(material, path)
        strains, state = np.asarray(path["strain"]), np.zeros(7)
        ds = dp = dt = skew = 0.0
        complete = True
        for i, strain in enumerate(strains):
            stress, updated, tangent, cut = point.update(strain, state)
            if cut < 1 or not np.isfinite(np.r_[stress, updated, tangent.ravel()]).all():
                complete = False
                break
            ds = max(ds, float(np.abs(stress - stresses[i]).max() / material["c"]))
            dp = max(dp, float(abs(updated[0] - peeq[i]) / max(abs(peeq[i]), 1e-12)))
            derivative = differentiate(point, strain, state)
            dt = max(dt, float(np.abs(tangent - (derivative + derivative.T) / 2).max() / material["E"]))
            skew = max(skew, float(np.abs(derivative - derivative.T).max() / material["E"]))
            state = updated
        symmetric = newton(point, strains, stresses, True)
        full = newton(point, strains, stresses, False)
        passed = (complete and ds <= 1e-8 and dp <= 1e-5 and dt <= 1e-5
                  and all(r["completed"] == len(strains) and r["max_strain_error"] <= 1e-8 for r in (symmetric, full)))
        good &= passed
        results.append({"path": path["name"], "passed": passed, "stress_error_over_c": ds,
                        "relative_peeq_error": dp, "symmetric_tangent_error_over_E": dt,
                        "discarded_asymmetry_over_E": skew,
                        "symmetric_newton": symmetric, "full_derivative_newton": full})
    return good, results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    build = sub.add_parser("build")
    build.add_argument("target", choices=("master", "2.21"))
    build.add_argument("source")
    build.add_argument("output")
    diagnose = sub.add_parser("check")
    diagnose.add_argument("library")
    diagnose.add_argument("--recording", default=edge.DATA)
    args = parser.parse_args()
    if args.command == "build":
        print(json.dumps(build_library(args.target, args.source, args.output), indent=2))
    else:
        good, results = check(args.library, args.recording)
        print(json.dumps({"passed": good, "results": results}, indent=2, allow_nan=False))
        sys.exit(0 if good else 1)
