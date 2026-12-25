"""Objectivity under NLGEOM: a rigid rotation between loading and reloading must not change the material state.

Case A: F = I+E1 (plastic), I+E2 (slight elastic unload), I+E3 (reload, plastic).
Case B: the same, but between E2 and E3 the element is rigidly rotated by 90 degrees about z in 1-degree
        steps (F = R(theta)(I+E2)), and reloading goes to R(90)(I+E3).
An objective material gives sigma_B = R90 sigma_A R90^T (Cauchy) at the end, and PEEQ_B = PEEQ_A, with PEEQ
unchanged by the rotation itself. Negative control: stock PEEQ grows during the pure rotation.
"""
import os

import numpy as np

from common import Outcome, T, read_dat, rel, run_ccx, stage

E1, E2, E3 = T(-0.01, 0.002), T(-0.0095, 0.0019), T(-0.014, 0.0028)
NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def R(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def deck(Fs, incs):
    L = ["*NODE, NSET=Nall"] + [f"{i+1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(NODES)]
    L += ["*ELEMENT, TYPE=C3D8, ELSET=Eall", "1, 1, 2, 3, 4, 5, 6, 7, 8",
          "*MATERIAL, NAME=MC", "*ELASTIC", "1000., 0.25", "*MOHR COULOMB", "30., 10.",
          "*MOHR COULOMB HARDENING", "1., 0.", "1., 1000.", "*SOLID SECTION, ELSET=Eall, MATERIAL=MC"]
    for F, n in zip(Fs, incs):
        L += ["*STEP, NLGEOM, INC=1000", "*STATIC, DIRECT", f"{1.0/n}, 1.", "*BOUNDARY"]
        for k, x in enumerate(NODES):
            u = (F - np.eye(3)) @ np.array(x, float)
            L += [f"{k+1}, {d+1}, {d+1}, {u[d]:.12e}" for d in range(3)]
        L += ["*EL PRINT, ELSET=Eall", "S, PEEQ", "*END STEP"]
    return L


def t3(s):
    return np.array([[s[0], s[3], s[4]], [s[3], s[1], s[5]], [s[4], s[5], s[2]]])


def measure(root, tag, binary):
    I = np.eye(3)
    A = [I + E1, I + E2, I + E3]
    B = [I + E1, I + E2] + [R(d) @ (I + E2) for d in range(1, 91)] + [R(90) @ (I + E3)]
    res = {}
    for name, Fs, incs in (("A_norot", A, [20, 5, 20]), ("B_rot90", B, [20, 5] + [1] * 90 + [20])):
        d = stage(root, name, tag, deck(Fs, incs))
        rc = run_ccx(binary, d)
        dat = os.path.join(d, "job.dat")
        res[name] = (rc, *read_dat(dat)) if os.path.exists(dat) else (rc, np.zeros((0, 6)), np.zeros(0))
    (ra, SA, PA), (rb, SB, PB) = res["A_norot"], res["B_rot90"]
    if ra != 0 or rb != 0 or len(SA) != 45 or len(SB) != 135:
        return None
    sa, sb = t3(SA[-1]), t3(SB[-1])
    return dict(objectivity=np.abs(sb - R(90) @ sa @ R(90).T).max() / np.abs(sa).max(),
                rotation_stress=np.abs(t3(SB[114]) - R(90) @ t3(SB[24]) @ R(90).T).max() / np.abs(t3(SB[24])).max(),
                peeq_rotation=rel(PB[114], PB[24]), peeq_end=rel(PB[-1], PA[-1]))


def run(root, patched, stock=None):
    m = measure(root, "patched", patched)
    if m is None:
        return [Outcome("nlgeom/objectivity", "fail", "a run did not complete")]
    out = [Outcome("nlgeom/objectivity", "pass" if max(m["objectivity"], m["rotation_stress"]) <= 1e-10 else "fail",
                   f"end stress vs rotated unrotated case {m['objectivity']:.1e}, "
                   f"across the pure rotation {m['rotation_stress']:.1e} (limit 1e-10)"),
           Outcome("nlgeom/peeq", "pass" if max(m["peeq_rotation"], m["peeq_end"]) <= 1e-6 else "fail",
                   f"PEEQ change across the pure rotation {m['peeq_rotation']:.1e}, "
                   f"end vs unrotated {m['peeq_end']:.1e} (limit 1e-6)")]
    if stock:
        s = measure(root, "stock", stock)
        v = np.inf if s is None else s["peeq_rotation"]
        out.append(Outcome("nlgeom/peeq", "ctrl" if np.isfinite(v) and v > 0.1 else "noctrl",
                           f"stock PEEQ change across the pure rotation {v:.2f} (must exceed 0.1)"))
    return out
