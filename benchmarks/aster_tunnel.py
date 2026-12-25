"""A boundary-value problem with unloading: CalculiX against code_aster on the same mesh.

The circular opening of tunnel.py (same structured mesh, phi = psi = 30), with the internal pressure first
reduced from P0 to PI (excavation, monotonic) and then raised back to P0 (support pressure restored: the
plastic zone unloads elastically). 100 fixed increments in both codes. CalculiX's CPE8 becomes a 27-point
C3D20 internally, code_aster's QUAD8 (D_PLAN) is integrated differently, so the two never agree exactly:
  * at the end of the excavation (monotonic, where stock is right too), every binary's difference from
    code_aster is the discretization baseline;
  * after the reload, patched must stay within 3x its baseline, and stock must depart by more than 10x
    patched's difference (negative control).
Compared: radial wall displacement, and radial and hoop stress at the nodes on y = 0 with r < 10 (relative
to P0).

The mesh has NR_BVP = 240 radial elements, twice tunnel.py's. On reloading, a zone next to the wall yields
again in the reverse direction, and with 120 elements the two codes resolve its moving front differently:
the stress gap after the reload is 5x the excavation baseline (1.0e-2 against 1.9e-3 P0). With 240 and 480
elements it is 2.1e-3 and 2.0e-3 P0, at the baseline level (2.6e-3, 1.4e-3), and the wall displacements
agree to 1e-6 and 7e-5. That refinement study (2026-11-01, TESTING.md) is why this check uses 240. Not in the default benchmark list: run with only=aster_tunnel (needs docker, see aster.py).
"""
import json
import os
import subprocess

import numpy as np

import tunnel as tn
from aster import IMAGE
from common import Outcome, fresh, run_ccx, write

NSTEP = 100
NR_BVP, H0_BVP = 240, 0.01


def ccx_deck(nr=NR_BVP, h0=H0_BVP):
    L = tn.deck(30, nr, h0)
    i = L.index("*STEP, INC=1000")
    L[L.index(f"0., 1., 1., {tn.PI/tn.P0}")] = f"0., 1., 1., {tn.PI/tn.P0}, 2., 1."
    L[L.index("0., 1., 1., 1.")] = "0., 1., 2., 1."
    L[i + 1:i + 3] = ["*STATIC, DIRECT", f"{2.0 / NSTEP}, 2."]
    j = L.index("*NODE FILE")
    L[j:j + 4] = ["*NODE FILE, FREQUENCY=50", "U", "*EL FILE, FREQUENCY=50", "S"]
    return L


def mail(nr=NR_BVP, h0=H0_BVP):
    """The same mesh in code_aster's ASCII .mail format, with SEG3 edges for the pressures."""
    X, conn, inner, outer, x0, y0 = tn.mesh(nr, h0)
    edges = {4: (3, 0, 7), 2: (1, 2, 5)}                    # face -> (end, end, middle) node indices
    L = ["TITRE", "circular opening", "FINSF", "COOR_2D"] + [f"N{n} {X[n][0]:.15e} {X[n][1]:.15e}" for n in sorted(X)]
    L += ["FINSF", "QUAD8"] + [f"M{e+1} " + " ".join(f"N{n}" for n in nn) for e, nn in enumerate(conn)] + ["FINSF"]
    segs, k = {"INNER": [], "OUTER": []}, len(conn)
    L += ["SEG3"]
    for grp, faces in (("INNER", inner), ("OUTER", outer)):
        for e, f in faces:
            k += 1
            nn = conn[e - 1]
            L.append(f"M{k} " + " ".join(f"N{nn[i]}" for i in edges[f]))
            segs[grp].append(k)
    L += ["FINSF", "GROUP_MA", "SOIL"] + [f"M{e+1}" for e in range(len(conn))] + ["FINSF"]
    for grp, ms in segs.items():
        L += ["GROUP_MA", grp] + [f"M{m}" for m in ms] + ["FINSF"]
    for grp, ns in (("X0", x0), ("Y0", y0)):
        L += ["GROUP_NO", grp] + [f"N{n}" for n in ns] + ["FINSF"]
    return L + ["FIN"]


def command_file():
    return ["import json", "from code_aster.Commands import *", "",
            'DEBUT(CODE="OUI", ERREUR=_F(ALARME="EXCEPTION"))',
            'mesh = LIRE_MAILLAGE(FORMAT="ASTER", UNITE=DEFI_FICHIER(ACTION="ASSOCIER", FICHIER="/work/tunnel.mail", ACCES="OLD"))',
            'model = AFFE_MODELE(MAILLAGE=mesh, AFFE=_F(TOUT="OUI", PHENOMENE="MECANIQUE", MODELISATION="D_PLAN"))',
            f"mat = DEFI_MATERIAU(ELAS=_F(E={tn.E}, NU={tn.NU}), MOHR_COULOMB=_F(PHI={tn.PHI}, ANGDIL=30.0, COHESION={tn.C}))",
            'fmat = AFFE_MATERIAU(MAILLAGE=mesh, AFFE=_F(GROUP_MA="SOIL", MATER=mat))',
            'fix = AFFE_CHAR_MECA(MODELE=model, DDL_IMPO=(_F(GROUP_NO="X0", DX=0.0), _F(GROUP_NO="Y0", DY=0.0)))',
            f'p_out = AFFE_CHAR_MECA(MODELE=model, PRES_REP=_F(GROUP_MA="OUTER", PRES={tn.P0}))',
            f'p_in = AFFE_CHAR_MECA(MODELE=model, PRES_REP=_F(GROUP_MA="INNER", PRES={tn.P0}))',
            'hold = DEFI_FONCTION(NOM_PARA="INST", VALE=(0.0, 1.0, 2.0, 1.0))',
            f'unload = DEFI_FONCTION(NOM_PARA="INST", VALE=(0.0, 1.0, 1.0, {tn.PI / tn.P0}, 2.0, 1.0))',
            f'sig0 = CREA_CHAMP(TYPE_CHAM="ELGA_SIEF_R", OPERATION="AFFE", MODELE=model, PROL_ZERO="OUI", '
            f'AFFE=_F(GROUP_MA="SOIL", NOM_CMP=("SIXX", "SIYY", "SIZZ", "SIXY"), VALE=({-tn.P0}, {-tn.P0}, {-tn.P0}, 0.0)))',
            f'times = DEFI_LIST_REEL(DEBUT=0.0, INTERVALLE=_F(JUSQU_A=2.0, NOMBRE={NSTEP}))',
            'resu = STAT_NON_LINE(MODELE=model, CHAM_MATER=fmat, EXCIT=(_F(CHARGE=fix), _F(CHARGE=p_out, FONC_MULT=hold), '
            '_F(CHARGE=p_in, FONC_MULT=unload)), COMPORTEMENT=_F(RELATION="MOHR_COULOMB"), ETAT_INIT=_F(SIGM=sig0), '
            'INCREMENT=_F(LIST_INST=times), NEWTON=_F(REAC_ITER=1), CONVERGENCE=_F(ITER_GLOB_MAXI=50))',
            'resu = CALC_CHAMP(reuse=resu, RESULTAT=resu, CONTRAINTE="SIGM_NOEU")',
            'tu = POST_RELEVE_T(ACTION=_F(INTITULE="U", GROUP_NO="Y0", RESULTAT=resu, NOM_CHAM="DEPL", '
            'NOM_CMP=("DX", "DY"), INST=(1.0, 2.0), OPERATION="EXTRACTION"))',
            'ts = POST_RELEVE_T(ACTION=_F(INTITULE="S", GROUP_NO="Y0", RESULTAT=resu, NOM_CHAM="SIGM_NOEU", '
            'NOM_CMP=("SIXX", "SIYY", "SIZZ", "SIXY"), INST=(1.0, 2.0), OPERATION="EXTRACTION"))',
            "out = {}",
            "for key, t in (('U', tu), ('S', ts)):",
            "    v = t.EXTR_TABLE().values()",
            "    out[key] = {k: [x if isinstance(x, str) else float(x) for x in v[k]] for k in v if k in "
            "('NOEUD', 'INST', 'COOR_X', 'DX', 'SIXX', 'SIYY')}",
            "json.dump(out, open('/work/tunnel.json', 'w'))",
            "FIN()"]


def ccx_profile(frd):
    """{time index 0, 1: (r, u_r at r = RI, s_r, s_t on y = 0)} from CalculiX's .frd."""
    xy, B = tn.frd_blocks(frd)
    ns = sorted((n for n in xy if abs(xy[n][1]) < 1e-9), key=lambda n: xy[n][0])
    r = np.array([xy[n][0] for n in ns])
    out = {}
    for k in (0, 1):
        if ("DISP", k) not in B or ("STRESS", k) not in B:
            return None
        S, U = B["STRESS", k], B["DISP", k]
        out[k] = (r, U[ns[0]][0], -np.array([S[n][0] for n in ns]), -np.array([S[n][1] for n in ns]))
    return out


def aster_profile(fn):
    with open(fn) as f:
        t = json.load(f)
    out = {}
    for k, inst in ((0, 1.0), (1, 2.0)):
        iu = [i for i, x in enumerate(t["U"]["INST"]) if abs(x - inst) < 1e-9]
        is_ = [i for i, x in enumerate(t["S"]["INST"]) if abs(x - inst) < 1e-9]
        ru = np.array([t["U"]["COOR_X"][i] for i in iu]); ux = np.array([t["U"]["DX"][i] for i in iu])
        rs = np.array([t["S"]["COOR_X"][i] for i in is_])
        o = np.argsort(rs)
        out[k] = (rs[o], ux[np.argmin(np.abs(ru - tn.RI))], -np.array([t["S"]["SIXX"][i] for i in is_])[o],
                  -np.array([t["S"]["SIYY"][i] for i in is_])[o])
    return out


def differences(c, a):
    """Per stage: relative wall-displacement difference, max stress difference / P0 for r < 10."""
    d = {}
    for k in (0, 1):
        r, u, sr, st = c[k]
        ra, ua, sra, sta = a[k]
        m = r < 10.0
        s = max(np.abs(sr[m] - np.interp(r[m], ra, sra)).max(), np.abs(st[m] - np.interp(r[m], ra, sta)).max()) / tn.P0
        d[k] = (abs(u - ua) / abs(ua), s)
    return d


def run(root, patched, stock=None):
    d = fresh(os.path.join(root, "aster"))
    write(os.path.join(d, "tunnel.mail"), mail())
    write(os.path.join(d, "tunnel.py"), command_file())
    os.chmod(d, 0o777)
    with open(os.path.join(d, "aster.log"), "w") as log:
        rc = subprocess.run(["docker", "run", "--rm", "-v", f"{d}:/work", "-w", "/work", IMAGE, "bash", "-c",
                             "source /opt/activate.sh >/dev/null 2>&1; run_aster tunnel.py"],
                            stdout=log, stderr=subprocess.STDOUT).returncode
    if not os.path.exists(os.path.join(d, "tunnel.json")):
        return [Outcome("aster_tunnel/run", "fail", f"code_aster exit {rc}, see {d}/aster.log")]
    A = aster_profile(os.path.join(d, "tunnel.json"))
    res = {}
    for tag, binary in (("patched", patched), ("stock", stock)):
        if not binary:
            continue
        dd = fresh(os.path.join(root, tag))
        write(os.path.join(dd, "job.inp"), ccx_deck())
        code = run_ccx(binary, dd, threads=4, timeout=3600)
        c = ccx_profile(os.path.join(dd, "job.frd")) if code == 0 and os.path.exists(os.path.join(dd, "job.frd")) else None
        res[tag] = differences(c, A) if c else None
    if res["patched"] is None:
        return [Outcome("aster_tunnel/run", "fail", "the patched CalculiX run failed")]
    (u0, s0), (u1, s1) = res["patched"][0], res["patched"][1]
    w = f"wall u {u0:.2%} -> {u1:.2%}, stress {s0:.1e} -> {s1:.1e} P0 (excavated -> reloaded)"
    good = u1 <= 3 * max(u0, 1e-4) and s1 <= 3 * max(s0, 1e-4)
    out = [Outcome("aster_tunnel/patched", "pass" if good else "fail", f"patched vs code_aster: {w}; limit 3x baseline")]
    if stock:
        r = res["stock"]
        if r is None:
            out.append(Outcome("aster_tunnel/stock", "noctrl", "the stock CalculiX run failed"))
        else:
            (su0, ss0), (su1, ss1) = r[0], r[1]
            shown = su1 > 10 * max(u1, 1e-4) or ss1 > 10 * max(s1, 1e-4)
            out.append(Outcome("aster_tunnel/stock", "ctrl" if shown else "noctrl",
                               f"stock vs code_aster: wall u {su0:.2%} -> {su1:.2%}, stress {ss0:.1e} -> {ss1:.1e} P0 "
                               "(must depart by >10x patched after the reload)"))
    return out
