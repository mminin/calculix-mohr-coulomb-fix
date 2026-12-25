"""CalculiX against code_aster's own Mohr-Coulomb law (EDF), an implementation by other authors.

code_aster's MOHR_COULOMB (non-associated, perfectly plastic, sharp yield surface, analytical integration)
runs as a material point (SIMU_POINT_MAT) through the strain path of every perfectly plastic case of
verify/element.py, with the same increments. For CAX4 it gets the shear the expanded element actually sees
(see CAX_HALF_ANGLE in verify/element.py). Stresses are compared increment by increment; PEEQ is not, because
code_aster's equivalent plastic strain (internal variable V2, EPSPEQ) is defined differently.

Needs docker and the image in ASTER_IMAGE (default simvia/code_aster:stable, code_aster 17.4.0 when
checked). Not part of the default benchmark list: run with only=aster.
"""
import json
import os
import subprocess

import numpy as np

from common import Outcome, fresh, read_dat, run_ccx, write  # also puts verify/ on the path
import element as el  # noqa: E402

IMAGE = os.environ.get("ASTER_IMAGE", "simvia/code_aster:stable")
TOL = 1e-5
COMPONENTS = ("SIXX", "SIYY", "SIZZ", "SIXY", "SIXZ", "SIYZ")


def plastic_cases():
    return [c for c in el.cases() if not c[3]]          # code_aster's MOHR_COULOMB has no hardening


def strain_ends(path, etype):
    """Total strain 6-vectors (tensor shear) at the start and the end of every step, as the ip sees them."""
    ends = [np.zeros(6)] + [np.array([e[0, 0], e[1, 1], e[2, 2], e[0, 1], e[0, 2], e[1, 2]]) for e in el.PATHS[path]]
    if etype == "CAX4":
        ends = [e * np.array([1, 1, 1, 1 / np.cos(el.CAX_HALF_ANGLE), 1, 1]) for e in ends]
    return ends


def command_file(cases):
    L = ["import json", "from code_aster.Commands import *", "",
         'DEBUT(CODE="OUI", ERREUR=_F(ALARME="EXCEPTION"))']
    for name, path, psi, _, etype in cases:
        ends = strain_ends(path, etype)
        L += [f"# {name}",
              f"mat = DEFI_MATERIAU(ELAS=_F(E={el.E}, NU={el.NU}), "
              f"MOHR_COULOMB=_F(PHI={el.PHI}, ANGDIL={float(psi)}, COHESION={el.C}))", "f = {}"]
        for k, comp in enumerate(("EPXX", "EPYY", "EPZZ", "EPXY", "EPXZ", "EPYZ")):
            vale = ", ".join(f"{float(t)}, {e[k]:.17e}" for t, e in enumerate(ends))
            L += [f'f["{comp}"] = DEFI_FONCTION(NOM_PARA="INST", VALE=({vale}), PROL_DROITE="CONSTANT")']
        n = len(ends) - 1
        L += [f"times = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A={float(n)}, NOMBRE={n * el.NINC}))",
              'tab = SIMU_POINT_MAT(COMPORTEMENT=_F(RELATION="MOHR_COULOMB"), MATER=mat, '
              'INCREMENT=_F(LIST_INST=times), EPSI_IMPOSE=_F(**f))',
              "t = tab.EXTR_TABLE().values()",
              f'json.dump({{k: [float(v) for v in t[k]] for k in {list(("INST",) + COMPONENTS)}}}, '
              f'open("/work/{name}.json", "w"))']
    return L + ["FIN()"]


def run_aster(d, cases):
    write(os.path.join(d, "points.py"), command_file(cases))
    os.chmod(d, 0o777)                  # the container runs as its own user
    with open(os.path.join(d, "aster.log"), "w") as log:
        rc = subprocess.run(["docker", "run", "--rm", "-v", f"{d}:/work", "-w", "/work", IMAGE, "bash", "-c",
                             "source /opt/activate.sh >/dev/null 2>&1; run_aster --version; run_aster points.py"],
                            stdout=log, stderr=subprocess.STDOUT).returncode
    out = {}
    for name, *_ in cases:
        fn = os.path.join(d, f"{name}.json")
        if os.path.exists(fn):
            with open(fn) as f:
                t = json.load(f)
            out[name] = np.array([[t[c][i] for c in COMPONENTS] for i in range(1, len(t["INST"]))])
    return rc, out


def run(root, patched, stock=None):
    cases = plastic_cases()
    rc, A = run_aster(fresh(os.path.join(root, "aster")), cases)
    with open(os.path.join(root, "aster", "aster.log")) as f:
        version = next((l.strip() for l in f if l.startswith("code_aster ")), "version unknown")
    out = []
    for name, path, psi, hardening, etype in cases:
        if name not in A or len(A[name]) != el.NINC * len(el.PATHS[path]):
            out.append(Outcome(f"aster/{name}", "fail", f"code_aster run missing or incomplete (exit {rc})"))
            continue
        a = A[name]
        scale = np.abs(a).max()
        R = np.array([r[0] for r in el.reference(path, psi, hardening, etype)])
        errs = {}
        for tag, binary in (("patched", patched), ("stock", stock)):
            if not binary:
                continue
            d = fresh(os.path.join(root, name, tag))
            el.write_deck(d, el.PATHS[path], psi, hardening, etype)
            code = run_ccx(binary, d)
            S, _ = read_dat(os.path.join(d, "job.dat")) if os.path.exists(os.path.join(d, "job.dat")) else (np.zeros((0, 6)), None)
            errs[tag] = np.abs(S - a).max() / scale if code == 0 and S.shape == a.shape else np.inf
        out.append(Outcome(f"aster/{name}", "pass" if errs["patched"] <= TOL else "fail",
                           f"patched vs {version}: {errs['patched']:.1e} (limit {TOL:g}); "
                           f"code_aster vs mc_reference: {np.abs(R - a).max() / scale:.1e}"))
        if stock:
            v = errs["stock"]
            out.append(Outcome(f"aster/{name}", "ctrl" if np.isfinite(v) and v > 1e-3 else "noctrl",
                               f"stock vs code_aster: {v:.1e} (must exceed 1e-3)"))
    return out
