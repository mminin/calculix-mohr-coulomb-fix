"""Material assignment of *MOHR COULOMB (patch 0002).

Two C3D8 elements on the same homogeneous strain path, element 1 with material MC (Mohr-Coulomb), element
2 with an elastic material EL, in different orders and with an unused *SURFACE INTERACTION before or after
the materials. The Mohr-Coulomb element must yield exactly as when MC is the only material, the elastic
element must not. Negative controls: stock puts the Mohr-Coulomb constants on EL when it comes last, and
leaves MC elastic whenever there is a surface interaction.
"""
import os

import numpy as np

from common import Outcome, rel, read_dat_elements, run_ccx, stage

NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
STEPS = [np.diag([-0.01, 0.002, 0.0]), np.diag([-0.005, 0.001, 0.0])]
MC = ["*MATERIAL, NAME=MC", "*ELASTIC", "1000., 0.25", "*MOHR COULOMB", "30., 10.",
      "*MOHR COULOMB HARDENING", "1., 0.", "1., 1000."]
EL = ["*MATERIAL, NAME=EL", "*ELASTIC", "1000., 0.25"]
SI = ["*SURFACE INTERACTION, NAME=SI", "*SURFACE BEHAVIOR, PRESSURE-OVERCLOSURE=LINEAR", "1.e6"]
# case: (deck body between elements and sections, has element 2, stock's MC elastic?, stock's EL plastic?)
CASES = {
    "mc_only": (MC, False, False, False),
    "mc_then_el": (MC + EL, True, True, True),
    "el_then_mc": (EL + MC, True, False, False),
    "mc_then_si": (MC + SI, False, True, False),
    "si_then_mc": (SI + MC, False, True, False),
    "mc_el_si": (MC + EL + SI, True, True, False),
}


def deck(body, two):
    nodes = NODES + [(x + 2, y, z) for x, y, z in NODES] if two else NODES
    L = ["*NODE, NSET=Nall"] + [f"{i+1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(nodes)]
    L += ["*ELEMENT, TYPE=C3D8, ELSET=E1", "1, 1, 2, 3, 4, 5, 6, 7, 8"]
    if two:
        L += ["*ELEMENT, TYPE=C3D8, ELSET=E2", "2, 9, 10, 11, 12, 13, 14, 15, 16"]
    L += body + ["*SOLID SECTION, ELSET=E1, MATERIAL=MC"]
    if two:
        L += ["*SOLID SECTION, ELSET=E2, MATERIAL=EL"]
    for eps in STEPS:
        L += ["*STEP, INC=1000", "*STATIC, DIRECT", "0.1, 1.", "*BOUNDARY"]
        for n, x in enumerate(nodes):
            u = eps @ np.array(x, float)
            L += [f"{n+1}, {d+1}, {d+1}, {u[d]:.10e}" for d in range(3)]
        L += ["*EL PRINT, ELSET=E1", "S, PEEQ"] + (["*EL PRINT, ELSET=E2", "S, PEEQ"] if two else [])
        L += ["*END STEP"]
    return L


def peeq(root, tag, binary):
    """{case: (PEEQ of MC element, PEEQ of EL element or None)} at the end, None for a failed run."""
    out = {}
    for case, (body, two, _, _) in CASES.items():
        d = stage(root, case, tag, deck(body, two))
        rc = run_ccx(binary, d)
        dat = os.path.join(d, "job.dat")
        r = read_dat_elements(dat) if rc == 0 and os.path.exists(dat) else {}
        if 1 not in r or len(r[1][1]) != 20 or (two and (2 not in r or len(r[2][1]) != 20)):
            out[case] = None
            continue
        out[case] = (r[1][1][-1], r[2][1][-1] if two else None)
    return out


def run(root, patched, stock=None):
    p = peeq(root, "patched", patched)
    out = []
    ref = p["mc_only"][0] if p["mc_only"] else None
    if not ref or ref <= 0:
        return [Outcome("keywords/mc_only", "fail", f"the single-material run does not yield: {p['mc_only']}")]
    for case, (_, two, _, _) in CASES.items():
        r = p[case]
        if r is None:
            out.append(Outcome(f"keywords/{case}", "fail", "run failed or output incomplete"))
            continue
        good = rel(r[0], ref) <= 1e-6 and (not two or r[1] == 0.0)
        out.append(Outcome(f"keywords/{case}", "pass" if good else "fail",
                           f"PEEQ MC {r[0]:.6e} (single-material {ref:.6e})" + (f", EL {r[1]:.6e} (must be 0)" if two else "")))
    if stock:
        s = peeq(root, "stock", stock)
        for case, (_, two, mc_elastic, el_plastic) in CASES.items():
            if not (mc_elastic or el_plastic):
                continue
            r = s[case]
            shown = r is not None and (not mc_elastic or r[0] == 0.0) and (not el_plastic or r[1] > 0.0)
            out.append(Outcome(f"keywords/{case}", "ctrl" if shown else "noctrl",
                               f"stock: PEEQ MC {r[0]:.3e}" + (f", EL {r[1]:.3e}" if two else "") if r else "stock: run failed"))
    return out
