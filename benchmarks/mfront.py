"""CalculiX against MFront's Mohr-Coulomb (TFEL StandardElastoViscoPlasticity brick, after Nagel et al. 2016,
as used in OpenGeoSys), driven by MTest as a material point.

MFront's criterion is F = I1 sin(phi)/3 + sqrt(J2 K(lode)^2 + a^2 sin(phi)^2) - c cos(phi). For |lode| below
the transition angle lodeT, K is the exact Mohr-Coulomb function; above it (near the edges of the yield
surface) Abbo and Sloan's smoothing rounds the edges, and a > 0 rounds the apex. Here lodeT = 29.9 degrees
and a = 1e-4 c, so:
  * on paths whose returns (per mc_reference) all go to a single plane, MFront is the sharp model and must
    match to TOL;
  * on paths with returns to an edge (the CAX4 cases), MFront differs by design; they are reported with
    the looser EDGE_TOL and marked "smoothed".
Stresses only (MFront's equivalent plastic strain is its own). Not in the default benchmark list: run with
only=mfront. Needs mfront and mtest on PATH, or TFEL_DIR pointing to a TFEL installation.
"""
import os
import subprocess

import numpy as np

from common import Outcome, fresh, read_dat, run_ccx, write  # also puts verify/ on the path
import element as el  # noqa: E402
from aster import strain_ends  # noqa: E402

TFEL = os.environ.get("TFEL_DIR")
TOL, EDGE_TOL = 1e-5, 1e-2
LODE_T = np.radians(29.9)
APEX_A = 1e-4


def tool(name):
    return os.path.join(TFEL, "bin", name) if TFEL else name


def tfel_env():
    """mfront's generated Makefile calls tfel-config, and mtest loads TFEL's libraries."""
    env = dict(os.environ)
    if TFEL:
        env["PATH"] = os.path.join(TFEL, "bin") + os.pathsep + env.get("PATH", "")
        env["LD_LIBRARY_PATH"] = os.path.join(TFEL, "lib") + os.pathsep + env.get("LD_LIBRARY_PATH", "")
    return env


def behaviour(psi):
    name = f"MohrCoulombPsi{psi}"
    crit = lambda angle: f'"MohrCoulomb" {{c : {el.C}, phi : {np.radians(angle):.17g}, lodeT : {LODE_T:.17g}, a : {APEX_A * el.C}}}'
    return name, ["@DSL Implicit;", f"@Behaviour {name};", "@ModellingHypotheses {Tridimensional};",
                  "@Epsilon 1.e-14;", "@Theta 1;",
                  "@Brick StandardElastoViscoPlasticity{",
                  f'  stress_potential : "Hooke" {{young_modulus : {el.E}, poisson_ratio : {el.NU}}},',
                  '  inelastic_flow : "Plastic" {',
                  f"    criterion : {crit(el.PHI)},", f"    flow_criterion : {crit(psi)},",
                  '    isotropic_hardening : "Linear" {R0 : 0}', "  }", "};"]


def mtest_file(lib, behaviour_name, ends, result, shear_factor):
    n = len(ends) - 1
    L = [f"@Behaviour<generic> '{lib}' '{behaviour_name}';", "@ExternalStateVariable 'Temperature' 293.15;"]
    for k, comp in enumerate(("EXX", "EYY", "EZZ", "EXY", "EXZ", "EYZ")):
        f = shear_factor if k >= 3 else 1.0
        L.append(f"@ImposedStrain '{comp}' {{" + ", ".join(f"{float(t)} : {f * e[k]:.17e}" for t, e in enumerate(ends)) + "};")
    return L + [f"@Times {{0., {float(n)} in {n * el.NINC}}};", f"@OutputFile '{result}';", "@OutputFilePrecision 17;"]


def read_res(fn, shear_factor):
    """MTest result columns: time, 6 strains, 6 stresses, internal variables. Stress shear is divided by
    the same factor as the imposed strain shear."""
    rows = np.loadtxt(fn, comments="#", ndmin=2)
    S = rows[1:, 7:13].copy()
    S[:, 3:] /= shear_factor
    return S


def run(root, patched, stock=None):
    d = fresh(os.path.join(root, "mfront"))
    built = {}
    for psi in (0, 10, 30):
        name, lines = behaviour(psi)
        write(os.path.join(d, f"{name}.mfront"), lines)
        with open(os.path.join(d, f"build_{name}.log"), "w") as log:
            rc = subprocess.run([tool("mfront"), "--obuild", "--interface=generic", f"{name}.mfront"], cwd=d,
                                stdout=log, stderr=subprocess.STDOUT, env=tfel_env()).returncode
        built[psi] = name if rc == 0 else None
    lib = os.path.join(d, "src", "libBehaviour.so")
    # shear convention: TFEL stores symmetric tensors with sqrt(2) on the shear components. An elastic probe
    # cannot tell (the same factor on imposed strain and read stress cancels), so drive pure shear far past
    # yield with psi = 0 (no dilation, so no normal stresses build up), where Mohr-Coulomb gives
    # tau = c cos(phi), and keep the factor that reproduces mc_reference's value.
    probe = [np.zeros(6), np.array([0, 0, 0, 0.01, 0, 0])]
    probe_path = [probe[1] * i / el.NINC for i in range(1, el.NINC + 1)]
    tau_y = el.drive(el.MohrCoulomb(el.E, el.NU, el.PHI, 0, el.C), probe_path)[-1][0][3]
    assert abs(tau_y - el.C * np.cos(np.radians(el.PHI))) < 1e-9
    factor, seen = None, {}
    if built[0]:
        for f in (1.0, np.sqrt(2.0), 2.0):
            write(os.path.join(d, "probe.mtest"), mtest_file(lib, built[0], probe, "probe.res", f))
            if os.path.exists(os.path.join(d, "probe.res")):
                os.remove(os.path.join(d, "probe.res"))
            subprocess.run([tool("mtest"), "probe.mtest"], cwd=d, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           env=tfel_env())
            if os.path.exists(os.path.join(d, "probe.res")):
                seen[f] = read_res(os.path.join(d, "probe.res"), f)[-1, 3]
                if abs(seen[f] - tau_y) <= 1e-8 and factor is None:
                    factor = f
    if factor is None:
        return [Outcome("mfront/build", "fail", f"behaviours or the shear-convention probe failed (built: {built}, pure-shear tau for each "
                        f"factor {seen}, expected {tau_y:.6f})")]
    out = [Outcome("mfront/shear_convention", "pass", f"MTest shear components scaled by {factor:.6g} (pure-shear "
                   f"yield {seen[factor]:.8f} = c cos(phi); other factors gave {[round(v, 6) for k, v in seen.items() if k != factor]})")]
    for name, path, psi, hardening, etype in (c for c in el.cases() if not c[3]):
        ends = strain_ends(path, etype)
        write(os.path.join(d, f"{name}.mtest"), mtest_file(lib, built[psi], ends, f"{name}.res", factor))
        with open(os.path.join(d, f"{name}.log"), "w") as log:
            rc = subprocess.run([tool("mtest"), f"{name}.mtest"], cwd=d, stdout=log, stderr=subprocess.STDOUT,
                                env=tfel_env()).returncode
        res = os.path.join(d, f"{name}.res")
        if rc != 0 or not os.path.exists(res):
            out.append(Outcome(f"mfront/{name}", "fail", f"mtest exit {rc}")); continue
        M = read_res(res, factor)
        ref = el.reference(path, psi, hardening, etype)
        edge = max(n for _, _, n in el.drive(el.MohrCoulomb(el.E, el.NU, el.PHI, psi, el.C),
                   [e * (np.array([1, 1, 1, 1 / np.cos(el.CAX_HALF_ANGLE), 1, 1]) if etype == "CAX4" else 1)
                    for e in el.eps_path(el.PATHS[path])])) >= 2
        scale = np.abs(M).max()
        errs = {}
        for tag, binary in (("patched", patched), ("stock", stock)):
            if not binary:
                continue
            dd = fresh(os.path.join(root, name, tag))
            el.write_deck(dd, el.PATHS[path], psi, hardening, etype)
            code = run_ccx(binary, dd)
            S, _ = read_dat(os.path.join(dd, "job.dat")) if os.path.exists(os.path.join(dd, "job.dat")) else (np.zeros((0, 6)), None)
            errs[tag] = np.abs(S - M).max() / scale if code == 0 and S.shape == M.shape else np.inf
        R = np.array([r[0] for r in ref])
        limit = EDGE_TOL if edge else TOL
        out.append(Outcome(f"mfront/{name}", "pass" if errs["patched"] <= limit else "fail",
                           f"patched vs MFront: {errs['patched']:.1e} (limit {limit:g}{', smoothed: edge returns' if edge else ''}); "
                           f"MFront vs mc_reference: {np.abs(R - M).max() / scale:.1e}"))
        if stock:
            v = errs["stock"]
            # on edge paths the smoothing error must still be well below the bug for the control to count
            out.append(Outcome(f"mfront/{name}", "ctrl" if np.isfinite(v) and v > max(1e-3, 2 * errs["patched"]) else "noctrl",
                               f"stock vs MFront: {v:.1e}"))
    return out
