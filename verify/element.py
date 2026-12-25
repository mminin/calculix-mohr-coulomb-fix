"""Single-element check of CalculiX *MOHR COULOMB against independent references.

usage: python3 element.py <work dir> <tag>=<ccx binary> [<tag>=<ccx binary> ...]

One element with all nodes displacement driven, so every integration point carries the same homogeneous
strain and the global solve is trivial; any error is the material routine's. C3D8: u = eps . x. CPE4
(plane strain, eps_zz = 0) and CAX4 (axisymmetric, x radial, y axial, z hoop): u_x = eps_xx x,
u_y = eps_yy y + 2 eps_xy x, which for CAX4 makes the hoop strain u_x / x = eps_xx, so its paths have
eps_zz = eps_xx. Each step
ramps linearly to its end strain in NINC fixed increments, and the stress and PEEQ of every increment are
compared with
  * mc_reference.py (all six planes, KKT active-set enumeration, incremental plastic strain) for
    perfectly plastic paths that unload or rotate the principal axes after yielding, and
  * an exact single-plane return with linear cohesion hardening, c = C0 + H * PEEQ.
The tag "patched" decides the exit code: 0 if every case matches, 1 otherwise.
"""
import os
import shutil
import subprocess
import sys
import numpy as np
from mc_reference import MohrCoulomb, drive, to_tensor, to_vec

NINC = 20
TOL = 1e-5          # max |S - S_ref| / max |S_ref|; the .dat prints 7 significant digits
E, NU, C, PHI = 1000.0, 0.25, 1.0, 30.0
H = 100.0           # hardening modulus of the H case
NODES = {
    "C3D8": [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
    "CPE4": [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)],
    "CAX4": [(1, 0, 0), (2, 0, 0), (2, 1, 0), (1, 1, 0)],
}


def T(xx=0, yy=0, zz=0, xy=0, xz=0, yz=0):
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], float)


PATHS = {
    # axes fixed: plastic loading, partial unload, full unload (residual stress), reload
    "unload": [T(-0.01, 0.002), T(-0.005, 0.001), T(), T(-0.012, 0.0024)],
    # principal axes rotate after yielding: tests the rotation of the stored plastic strain
    "rotate": [T(-0.008), T(-0.008, 0, 0, 0.004), T(-0.004, 0.002, 0, 0.008), T()],
    # load, unload, reload, load further; stays on the main plane (sector I)
    "harden": [T(-0.01, 0.002), T(-0.005, 0.001), T(-0.012, 0.0024), T(-0.016, 0.0032)],
    # plane strain (eps_zz = 0): unloading, and axes rotating in the x-y plane
    "pe_unload": [T(-0.01, 0.004), T(-0.005, 0.002), T(), T(-0.012, 0.0048)],
    "pe_rotate": [T(-0.008, 0.002), T(-0.008, 0.002, 0, 0.004), T(-0.004, 0.004, 0, 0.008), T()],
    # axisymmetric (eps_hoop = eps_rr): on the edge sigma_rr = sigma_hoop, then rz shear rotates the axes
    "ax_unload": [T(0.002, -0.01, 0.002), T(0.001, -0.005, 0.001), T(), T(0.0024, -0.012, 0.0024)],
    "ax_rotate": [T(0.002, -0.008, 0.002), T(0.002, -0.008, 0.002, 0.004), T(0.004, -0.004, 0.004, 0.008), T()],
}


def cases():
    for p in ("unload", "rotate"):
        for psi in (0, 10, 30):
            yield f"{p}_psi{psi}", p, psi, False, "C3D8"
    yield "harden_psi10", "harden", 10, True, "C3D8"
    for p, etype in (("pe_unload", "CPE4"), ("pe_rotate", "CPE4"), ("ax_unload", "CAX4"), ("ax_rotate", "CAX4")):
        yield f"{p}_psi10", p, 10, False, etype


def displacement(eps, x, etype):
    if etype == "C3D8":
        return eps @ np.array(x, float)
    assert eps[0, 2] == eps[1, 2] == 0 and eps[2, 2] == (eps[0, 0] if etype == "CAX4" else 0)
    return np.array([eps[0, 0] * x[0], eps[1, 1] * x[1] + 2 * eps[0, 1] * x[0]])


def write_deck(path, steps, psi, hardening, etype):
    hard = [f"{C}, 0.", f"{C + H}, 1."] if hardening else [f"{C}, 0.", f"{C}, 1000."]
    nodes = NODES[etype]
    L = [f"** homogeneous strain path, single {etype}", "*NODE, NSET=Nall"]
    L += [f"{i+1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(nodes)]
    L += [f"*ELEMENT, TYPE={etype}, ELSET=Eall", "1, " + ", ".join(str(i + 1) for i in range(len(nodes))),
          "*MATERIAL, NAME=MC", "*ELASTIC", f"{E}, {NU}", "*MOHR COULOMB", f"{PHI}, {psi}",
          "*MOHR COULOMB HARDENING", *hard, "*SOLID SECTION, ELSET=Eall, MATERIAL=MC"]
    if etype == "CPE4":
        L += ["1."]
    for eps in steps:
        L += ["*STEP, INC=1000", "*STATIC, DIRECT", f"{1.0/NINC}, 1.", "*BOUNDARY"]
        for n, x in enumerate(nodes):
            u = displacement(eps, x, etype)
            L += [f"{n+1}, {d+1}, {d+1}, {u[d]:.10e}" for d in range(len(u))]
        L += ["*EL PRINT, ELSET=Eall", "S, PEEQ", "*END STEP"]
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "job.inp"), "w") as f:
        f.write("\n".join(L) + "\n")


def eps_path(steps):
    out, prev = [], T()
    for eps in steps:
        for i in range(1, NINC + 1):
            e = prev + (eps - prev) * i / NINC
            out.append(np.array([e[0, 0], e[1, 1], e[2, 2], e[0, 1], e[0, 2], e[1, 2]]))
        prev = eps
    return out


def hardening_reference(steps, psi):
    """Backward-Euler return on the main plane with linear cohesion hardening (closed form):
    lambda = (a.s_tr - 2 sqrt(k) (C + H ep0)) / (a.D b + 2 sqrt(k) H dm),  PEEQ += dm * lambda,
    dm = sqrt(2 (m^2+1)/3) (= sqrt(2/3)|d eps_p| for a single plane)."""
    s, sp = np.sin(np.radians(PHI)), np.sin(np.radians(psi))
    k, m = (1 + s) / (1 - s), (1 + sp) / (1 - sp)
    lam_, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    Dp = lam_ * np.ones((3, 3)) + 2 * mu * np.eye(3)
    D = np.zeros((6, 6)); D[:3, :3] = Dp; D[3:, 3:] = 2 * mu * np.eye(3)
    dm = np.sqrt(2 * (m * m + 1) / 3)
    eps_p, ep, out = np.zeros(6), 0.0, []
    for e in eps_path(steps):
        st = D @ (e - eps_p)
        w, Q = np.linalg.eigh(to_tensor(st))              # ascending: w[2] max (tension +), w[0] min
        a, b = np.array([-1.0, 0.0, k]), np.array([-1.0, 0.0, m])
        f = a @ w - 2 * np.sqrt(k) * (C + H * ep)
        if f > 0:
            lam = f / (a @ Dp @ b + 2 * np.sqrt(k) * H * dm)
            wn = w - lam * Dp @ b
            assert wn[2] >= wn[1] >= wn[0], "path left sector I"
            sig = to_vec(Q @ np.diag(wn) @ Q.T)
            eps_p += np.linalg.solve(D, st - sig)
            ep += dm * lam
        else:
            sig = st
        out.append((sig, ep))
    return out


# CalculiX expands an axisymmetric element into a wedge, rotated half clockwise and half counterclockwise
# about the axis. Its off-plane nodes sit at x = r cos(CAX_HALF_ANGLE), so the prescribed u_y = 2 eps_xy r
# gives the expanded element a shear 2 eps_xy / cos(CAX_HALF_ANGLE). The angle is measured (stress error
# 7e-8 at 1 degree, 5e-5 at 0.5, 9e-5 at 1.5), not taken from the manual.
CAX_HALF_ANGLE = np.radians(1.0)


def reference(path, psi, hardening, etype):
    if hardening:
        return hardening_reference(PATHS[path], psi)
    eps = eps_path(PATHS[path])
    if etype == "CAX4":
        eps = [e * np.array([1, 1, 1, 1 / np.cos(CAX_HALF_ANGLE), 1, 1]) for e in eps]
    # PEEQ on edges and at the apex follows the manual's multiplier rule, as mohrcoulomb.f does
    return [(s, p) for s, p, _ in drive(MohrCoulomb(E, NU, PHI, psi, C), eps, peeq_rule="multipliers")]


def read_dat(fn):
    """Stress 6-vector and PEEQ of element 1, integration point 1, per printed increment."""
    S, P, mode = [], [], None
    with open(fn) as f:
        for line in f:
            if "stresses (elem" in line:
                mode = "S"; continue
            if "equivalent plastic strain" in line:
                mode = "P"; continue
            q = line.split()
            if mode and len(q) >= 3 and q[0] == "1" and q[1] == "1":
                if mode == "S":
                    S.append([float(x) for x in q[2:8]])
                else:
                    P.append(float(q[2]))
                mode = None
    return np.array(S), np.array(P)


def run(root, binaries):
    if any(os.path.basename(tag) != tag or tag in ("", ".", "..") for tag, _ in binaries):
        raise ValueError("binary tags must be directory names, not paths")
    if not any(tag == "patched" for tag, _ in binaries):
        raise ValueError("a patched=<binary> argument is required to decide success")
    ok = True
    print(f"{'case':16s} {'binary':8s} {'incs':>7s} {'max|dS|/max|S|':>15s} {'max rel dPEEQ':>13s} {'PEEQ end':>10s} {'reference':>10s}  result")
    for name, path, psi, hardening, etype in cases():
        write_deck(os.path.join(root, name), PATHS[path], psi, hardening, etype)
        ref = reference(path, psi, hardening, etype)
        R = np.array([r[0] for r in ref]); P = np.array([r[1] for r in ref])
        scale = np.abs(R).max()
        for tag, binary in binaries:
            d = os.path.join(root, name, tag)
            # These are generated run directories. Never reuse a previous job's outputs.
            if os.path.exists(d):
                shutil.rmtree(d)
            os.makedirs(d)
            shutil.copyfile(os.path.join(root, name, "job.inp"), os.path.join(d, "job.inp"))
            with open(os.path.join(d, "ccx.log"), "w") as log:
                result = subprocess.run([binary, "job"], cwd=d, stdout=log, stderr=subprocess.STDOUT,
                                        env=dict(os.environ, OMP_NUM_THREADS="1"))
            S, PE = read_dat(os.path.join(d, "job.dat")) if os.path.exists(os.path.join(d, "job.dat")) else ([], [])
            n = min(len(S), len(PE), len(R))
            complete = np.shape(S) == R.shape and np.shape(PE) == P.shape
            if not complete:
                err, pe_err, pe, good = float("nan"), float("nan"), float("nan"), False
            else:
                err = np.abs(S[:n] - R[:n]).max() / scale
                pe_err = (np.abs(PE - P) / np.maximum(np.abs(P), 1e-12)).max()
                pe = PE[n - 1]
                good = result.returncode == 0 and err <= TOL and pe_err <= TOL
            if tag == "patched":
                ok &= good
            note = "ok" if good else ("FAIL" if tag == "patched" else "wrong")
            if result.returncode != 0:
                note += f" (solver exit {result.returncode}; see {d}/ccx.log)"
            if not complete:
                note += f" (expected {len(R)} records, got {len(S)} stress and {len(PE)} PEEQ)"
            print(f"{name:16s} {tag:8s} {n:3d}/{len(R):<3d} {err:15.2e} {pe_err:13.2e} {pe:10.5f} {P[-1]:10.5f}  {note}")
    print("all cases match the references" if ok else "the patched binary does NOT match the references")
    return ok


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    bins = [tuple(a.split("=", 1)) for a in sys.argv[2:]]
    sys.exit(0 if run(sys.argv[1], bins) else 1)
