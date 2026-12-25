"""Apex returns: positive dilation must complete; zero dilation can be inadmissible.

One C3D8, phi = 30: hydrostatic extension towards the apex, then deviatoric extension, then unloading.
  psi = 10, 30  a return satisfying every Mohr-Coulomb condition exists along the whole path (mc_reference
                finds it). Patch 0005 must complete with correct stress and PEEQ;
  psi = 0       part of the path has no admissible return at all, so stopping is the correct answer.
Only psi=0 remains an expected convergence failure, matching stock when supplied.
"""
import os

import numpy as np

from common import MohrCoulomb, Outcome, T, drive, nonconvergence, read_dat, run_ccx, stage

NINC = 20
PATH = [T(0.002, 0.002, 0.002), T(0.003, 0.002, 0.001), T()]
NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def deck(psi):
    L = ["*NODE, NSET=Nall"] + [f"{i+1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(NODES)]
    L += ["*ELEMENT, TYPE=C3D8, ELSET=Eall", "1, 1, 2, 3, 4, 5, 6, 7, 8", "*MATERIAL, NAME=MC", "*ELASTIC",
          "1000., 0.25", "*MOHR COULOMB", f"30., {psi}", "*MOHR COULOMB HARDENING", "1., 0.", "1., 1000.",
          "*SOLID SECTION, ELSET=Eall, MATERIAL=MC"]
    for eps in PATH:
        L += ["*STEP, INC=1000", "*STATIC, DIRECT", f"{1.0/NINC}, 1.", "*BOUNDARY"]
        for n, x in enumerate(NODES):
            u = eps @ np.array(x, float)
            L += [f"{n+1}, {d+1}, {d+1}, {u[d]:.10e}" for d in range(3)]
        L += ["*EL PRINT, ELSET=Eall", "S, PEEQ", "*END STEP"]
    return L


def reached(root, tag, binary, psi):
    """Return exit code, increment count, output validity and convergence-stop evidence."""
    d = stage(root, f"psi{psi}", tag, deck(psi))
    rc = run_ccx(binary, d, timeout=600)
    dat = os.path.join(d, "job.dat")
    S, P = read_dat(dat) if os.path.exists(dat) else ([], [])
    n = len(S)
    valid = np.shape(S) == (n, 6) and np.shape(P) == (n,) and np.isfinite(S).all() and np.isfinite(P).all()
    return rc, n, valid, nonconvergence(d, rc), np.asarray(S), np.asarray(P)


def reference(psi):
    eps = []
    prev = T()
    for e in PATH:
        eps += [prev + (e - prev) * i / NINC for i in range(1, NINC + 1)]
        prev = e
    return drive(MohrCoulomb(1000.0, 0.25, 30.0, psi, 1.0),
                 [np.array([x[0, 0], x[1, 1], x[2, 2], x[0, 1], x[0, 2], x[1, 2]]) for x in eps],
                 peeq_rule="multipliers")


def run(root, patched, stock=None):
    out, total = [], NINC * len(PATH)
    for psi in (0, 10, 30):
        ref = reference(psi)
        exists = all(r[0] is not None for r in ref) and len(ref) == total
        rc, n, valid, convergence_stop, stress, peeq = reached(root, "patched", patched, psi)
        note = (f"patched {n}/{total} increments (exit {rc}); "
                f"reference: {'a valid return exists throughout' if exists else 'no admissible return on part of the path'}")
        if stock:
            rcs, ns, stock_valid, stock_stop, ss, ps = reached(root, "stock", stock, psi)
            note += f"; stock stops at {ns} (exit {rcs})"
            same = ns == n and stock_valid and stock_stop
        else:
            same = True
        if exists:
            expected_stress = np.array([r[0] for r in ref])
            expected_peeq = np.array([r[1] for r in ref])
            complete = rc == 0 and n == total and valid
            ds = np.abs(stress-expected_stress).max() if complete else np.inf
            dp = (np.abs(peeq-expected_peeq)/np.maximum(expected_peeq, 1e-12)).max() if complete else np.inf
            control = True
            if stock:
                control = (0 < ns < total and stock_valid and stock_stop
                           and np.abs(ss-expected_stress[:ns]).max() <= 1e-5
                           and (np.abs(ps-expected_peeq[:ns])/np.maximum(expected_peeq[:ns], 1e-12)).max() <= 1e-5)
            status = "pass" if complete and ds <= 1e-5 and dp <= 1e-5 and control else "fail"
            note += f"; stress/c {ds:.2e}, relative PEEQ {dp:.2e}"
            if not control:
                note += "; stock did not demonstrate the expected pre-fix convergence stop with correct output"
        elif rc == 0 and n == total and valid:
            status = "xpass"
        elif 0 < n < total and valid and convergence_stop and same:
            status = "xfail"
        else:
            status = "fail"
            note += " (expected finite output followed by a convergence error, matching stock when supplied)"
        out.append(Outcome(f"apex/psi{psi}", status, note))
    return out
