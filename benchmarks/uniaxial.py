"""Uniaxial tension (patch 0003): two equal principal stresses at the first yield.

One C3D8 on rollers (x = 0, y = 0 and z = 0 faces), pulled in x to 3.5 times the yield strain and returned
to zero displacement; phi = 30, c = 1, E = 1000. The stress state is uniaxial, so sigma2 = sigma3 = 0 exactly
and the return is to the edge sigma2 = sigma3. Without patch 0003 the shear tangent of that edge is 0/0: in
CalculiX 2.21, stock and with patches 0001 and 0002 alike, ccx exits with code 255 at the first yielding
increment and no message ("matrix found to be singular" goes to spooles.out only). Master's eigen-solver
returns the two stresses unequal by round-off, so the quotient is arbitrary instead.

Lateral faces:
  plane  held plane and displaced equally (*EQUATION: one free degree of freedom). Still exact uniaxial
         stress, and no mode of zero stiffness. psi = 30 and 10 must pass.
  free   free. For either dilation angle the exact tangent at the edge is singular
         for eps2 - eps3, the difference of the two flow directions. The yield-normal difference is
         parallel to this vector too, so even symmetrisation preserves this null mode analytically.
         A single element has nothing else to resist it: xfail for a convergence
         error after correct stress output through yield. The non-associated free case may also
         complete by round-off, and must then have correct stresses at every increment.

Closed form, independent of psi and nu: loading sigma11 = min(E eps, st) with the uniaxial tensile strength
st = 2 c cos(phi) / (1 + sin(phi)); unloading sigma11 = E (eps - eps_p), eps_p = eps_max - st/E, ending
at the residual stress -E eps_p = -2.5 st. The other components are zero.
Pass: the run ends with exit 0, every increment printed, every stress component within TOL * st.
Negative control (stock): it stops or hangs at the first yield (2.21), or misses the residual stress or stops
later (master, bug 1).
"""
import os
from pathlib import Path
import re

import numpy as np

from common import Outcome, nonconvergence, read_dat, run_ccx, stage
from riks import accepted
from riks_plateau import fields

E, NU, PHI, C = 1000.0, 0.25, 30.0, 1.0
ST = 2 * C * np.cos(np.radians(PHI)) / (1 + np.sin(np.radians(PHI)))
EMAX = 3.5 * ST / E
NINC = 20
TOL = 1e-5
TIMEOUT = 60   # s; patched runs take well under a second. Stock 2.21 with *EQUATION hangs after the NaN.
NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def deck(psi, lateral):
    L = ["*NODE, NSET=Nall"] + [f"{i+1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(NODES)]
    L += ["*ELEMENT, TYPE=C3D8, ELSET=Eall", "1, 1, 2, 3, 4, 5, 6, 7, 8",
          "*NSET, NSET=X0", "1, 4, 5, 8", "*NSET, NSET=X1", "2, 3, 6, 7",
          "*NSET, NSET=Y0", "1, 2, 5, 6", "*NSET, NSET=Z0", "1, 2, 3, 4",
          "*MATERIAL, NAME=MC", "*ELASTIC", f"{E}, {NU}", "*MOHR COULOMB", f"{PHI}, {psi}",
          "*MOHR COULOMB HARDENING", f"{C}, 0.", "*SOLID SECTION, ELSET=Eall, MATERIAL=MC",
          "*BOUNDARY", "X0, 1, 1, 0.", "Y0, 2, 2, 0.", "Z0, 3, 3, 0."]
    if lateral == "plane":
        # u_y of the y = 1 face and u_z of the z = 1 face all equal u_y of node 7
        L += ["*EQUATION"] + [x for n, d in ((3, 2), (4, 2), (8, 2), (5, 3), (6, 3), (7, 3), (8, 3))
                              for x in ("2", f"{n}, {d}, 1., 7, 2, -1.")]
    for u in (EMAX, 0.0):
        L += ["*STEP, INC=1000", "*STATIC, DIRECT", f"{1.0/NINC}, 1.", "*BOUNDARY", f"X1, 1, 1, {u:.12e}",
              "*EL PRINT, ELSET=Eall", "S, PEEQ", "*END STEP"]
    return L


def closed_form():
    eps = [EMAX * i / NINC for i in range(1, NINC + 1)] + [EMAX * (1 - i / NINC) for i in range(1, NINC + 1)]
    ep = EMAX - ST / E
    s11 = [min(E * e, ST) for e in eps[:NINC]] + [E * (e - ep) for e in eps[NINC:]]
    S = np.zeros((2 * NINC, 6))
    S[:, 0] = s11
    return S


def attempt(root, case, tag, binary, psi, lateral):
    d = stage(root, case, tag, deck(psi, lateral))
    rc = run_ccx(binary, d, timeout=TIMEOUT)
    dat = os.path.join(d, "job.dat")
    S = read_dat(dat)[0] if os.path.exists(dat) else np.zeros((0, 6))
    ref = closed_form()
    n = len(S)
    err = np.abs(S - ref[:n]).max() / ST if 0 < n <= len(ref) and S.shape == (n, 6) else np.inf
    return rc, n, err, d


FIRST_YIELD = int(np.ceil(NINC * ST / (E * EMAX)))   # first increment that yields


def stopped(rc, n):
    return ((f"exit {rc}" if rc is not None else f"timed out after {TIMEOUT} s") + f", {n}/{2 * NINC} increments"
            + (" (stops at the first yield)" if n == FIRST_YIELD - 1 else ""))


def expected_free_stop(directory, rc, count):
    """Accept only the proven free-lateral null mode after correct yielded states.

    SPOOLES may detect this mode directly (255) instead of reaching the native
    convergence stop (201). Keep this exception local to this diagnostic.
    Every printed integration point and accepted STA state must still agree.
    """
    if not FIRST_YIELD <= count < 2*NINC:
        return False
    directory = Path(directory)
    try:
        singular = directory/"spooles.out"
        explicit_singular = (rc == 255 and singular.is_file() and
                             singular.read_text().strip().lower() == "matrix found to be singular")
        if not (nonconvergence(str(directory), rc) or explicit_singular):
            return False
        diagnostics = (directory/"ccx.log").read_text()
        if re.search(r"\b(?:nan|[+-]?inf(?:inity)?)\b", diagnostics, re.IGNORECASE):
            return False
        rows, _ = accepted(str(directory))
        if len(rows) != count:
            return False
        expected_keys = [(1, i) for i in range(1, min(count, NINC)+1)]
        expected_keys += [(2, i) for i in range(1, max(0, count-NINC)+1)]
        if [(int(row[0]), int(row[1])) for row in rows] != expected_keys:
            return False
        times = np.array([float(row[4]) for row in rows])
        if np.max(abs(times-np.arange(1, count+1)/NINC)) > 1.e-9:
            return False
        history = np.zeros((count, 9)); history[:, 2] = times
        stress, peeq = fields(directory, history, 8)
        if (np.max(abs(stress-closed_form()[:count, None, :]))/ST > TOL
                or np.min(peeq) < 0. or np.min(np.diff(peeq, axis=0), initial=0.) < -1.e-10):
            return False
        return True
    except (OSError, ValueError, IndexError):
        return False


def run(root, patched, stock=None):
    out, total = [], 2 * NINC
    for lateral, psi in (("plane", 30), ("plane", 10)):
        case = f"{lateral}_psi{psi}"
        rc, n, err, d = attempt(root, case, "patched", patched, psi, lateral)
        ok = rc == 0 and n == total and err <= TOL
        note = f"{stopped(rc, n)}, stress vs closed form {err:.1e} st (limit {TOL:g}); st = {ST:.6f}"
        if not ok:
            note += f" (see {d})"
        out.append(Outcome(f"uniaxial/{case}", "pass" if ok else "fail", note))
        if stock:
            rc, n, err, d = attempt(root, case, "stock", stock, psi, lateral)
            shows = n < total or rc != 0 or err > 1e-2
            note = (f"stock: {stopped(rc, n)}"
                    + (f", residual stress off by {err:.2f} st (bug 1)" if n == total else ""))
            out.append(Outcome(f"uniaxial/{case}", "ctrl" if shows else "noctrl", note))
    for psi in (10, 30):
        rc, n, err, d = attempt(root, f"free_psi{psi}", "patched", patched, psi, "free")
        done = rc == 0 and n == total and err <= TOL
        expected = err <= TOL and expected_free_stop(d, rc, n)
        status = ("pass" if psi == 10 else "xpass") if done else ("xfail" if expected else "fail")
        out.append(Outcome(f"uniaxial/free_psi{psi}", status,
                           f"{stopped(rc, n)}; free lateral faces: zero-stiffness mode "
                           f"at the edge (KNOWN_ISSUES)" + ("" if done else
                                                            f"; stress up to the stop vs closed form {err:.1e} st")))
    return out
