"""Issue 022: the native HYPERBOLIC return against the independent reference.

  python3 verify/hyperbolic_point.py build TARGET PATCHED_SRC LIB.so
  python3 verify/hyperbolic_point.py check LIB.so [--json OUT.json]

Drives mohrcoulomb_full (flag elcon(5) = 1) along strain paths and compares, at every
increment: stress, PEEQ and plastic strain with verify/hyperbolic_reference.py; the native
full tangent (symmetric part + skew) with finite differences of the native return itself
and of the reference. Case A material (issue 020): E 30 GPa, nu 0.25, phi 68.7171,
c 1.833498 MPa, sigma_t = 0.2840254 c, psi 15 (and psi = phi), plus a softening table.
"""
import argparse
import ctypes as ct
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hyperbolic_reference import HyperbolicReference  # noqa: E402
from material_point import build_library  # noqa: E402

RATIO = 0.2840254
E, NU, PHI, C = 30e9, 0.25, 68.7171, 1.833498e6


class NativeHyperbolic:
    def __init__(self, library, psi, table=None):
        k = (1 + math.sin(math.radians(PHI))) / (1 - math.sin(math.radians(PHI)))
        m = (1 + math.sin(math.radians(psi))) / (1 - math.sin(math.radians(psi)))
        self.constants = np.array([E, NU, k, m, 1.0, 0.0, 0.0], dtype=np.float64)   # 0025: no eccentricities
        self.hardening = np.zeros(802)
        table = [(0.0, C)] if table is None else table
        for i, (x, y) in enumerate(table):
            self.hardening[2 * i], self.hardening[2 * i + 1] = x, y
        self.hardening[800] = len(table)
        self.lib = ct.CDLL(str(Path(library).resolve()))
        self.fun = self.lib.mohrcoulomb_full_
        arr = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
        ints = np.ctypeslib.ndpointer(dtype=np.int32, ndim=1, flags="C_CONTIGUOUS")
        i_, r_ = ct.POINTER(ct.c_int), ct.POINTER(ct.c_double)
        self.fun.argtypes = [arr] * 6 + [i_, arr, arr, i_, r_, r_, r_, i_, i_, i_, ints, r_, arr]
        self.fun.restype = None

    def update(self, strain, state):
        strain = np.ascontiguousarray(strain, dtype=np.float64)
        initial = np.ascontiguousarray(state, dtype=np.float64)
        out, packed, beta, stress, skew = np.zeros(7), np.zeros(21), np.zeros(6), np.zeros(6), np.zeros(15)
        icmd, el, iel, iint, nst = (ct.c_int(v) for v in (1, 0, 1, 1, 7))
        dt, tm, tt, cut = (ct.c_double(v) for v in (1, 1, 0, 1))
        self.fun(self.constants, self.hardening, out, initial, packed, strain, ct.byref(icmd), beta, stress,
                 ct.byref(el), ct.byref(dt), ct.byref(tm), ct.byref(tt), ct.byref(iel), ct.byref(iint),
                 ct.byref(nst), np.array([1, 3, 1], dtype=np.int32), ct.byref(cut), skew)
        t = np.zeros((6, 6))
        k = 0
        for j in range(6):
            for i in range(j + 1):
                t[i, j] = t[j, i] = packed[k]
                k += 1
        k = 0
        for j in range(1, 6):
            for i in range(j):
                t[i, j] += skew[k]
                t[j, i] -= skew[k]
                k += 1
        return stress, out, t, cut.value


def fd(update, strain, state, h):
    cols = []
    for e in np.eye(6) * h:
        cols.append((update(strain + e, state)[0] - update(strain - e, state)[0]) / (2 * h))
    d = np.column_stack(cols)
    d[:, 3:] /= 2          # derivative w.r.t. tensor shear strain -> engineering convention of the tangent
    return d


def which_piece(ref, stress, peeq):
    """'hyperbola' or 'cap': side of the junction of the returned largest Mohr circle."""
    t = np.array([[stress[0], stress[3], stress[4]], [stress[3], stress[1], stress[5]], [stress[4], stress[5], stress[2]]])
    w = np.linalg.eigvalsh(t)
    m0 = ref.strength(ref.cohesion(peeq))[2]
    return "hyperbola" if -(w[0] + w[2]) / 2 >= m0 else "cap"


def trial_strain(s1, s2, s3):
    """Tensor strain whose elastic stress is diag(s1, s2, s3) MPa."""
    lam, g2 = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (1 + NU)
    d = lam * np.ones((3, 3)) + g2 * np.eye(3)
    return np.r_[np.linalg.solve(d, np.array([s1, s2, s3]) * 1e6), 0, 0, 0]


def paths():
    """(name, psi, table, list of total tensor strains)."""
    u = 1e-4
    lin = lambda a, b, n: [a + (b - a) * s for s in np.linspace(0, 1, n + 1)[1:]]
    out = []
    for psi in (15.0, PHI):
        tag = "psi15" if psi == 15.0 else "assoc"
        z = np.zeros(6)
        v = lambda *a: np.array(a + (0.0,) * (6 - len(a))) * 1e-3
        ex = v(1)
        out.append((f"uniaxial_strain_tension_{tag}", psi, None, lin(z, 0.03 * ex, 12) + lin(0.03 * ex, -0.01 * ex, 8)))
        out.append((f"biaxial_tension_{tag}", psi, None, lin(z, v(0.03, 0.03), 12)))
        out.append((f"hydrostatic_tension_{tag}", psi, None, lin(z, v(0.02, 0.02, 0.02), 10) + lin(v(0.02, 0.02, 0.02), z, 6)))
        a = v(-1.0, 0.5)
        out.append((f"compression_shear_{tag}", psi, None, lin(z, 2 * a, 24) + lin(2 * a, 1.2 * a, 6) + lin(1.2 * a, 2.4 * a, 6)))
        a = v(0.025)
        out.append((f"cap_to_hyperbola_{tag}", psi, None, lin(z, a, 6) + lin(a, v(0.025, -2.0), 30)))
        # paths defined by elastic trial stresses (MPa): this rock is very strong under
        # confinement, so the edges need large deviators at modest mean stress
        out.append((f"edge_s1_eq_s2_{tag}", psi, None, lin(z, trial_strain(-0.5, -0.5, -75), 24)))
        out.append((f"edge_s2_eq_s3_{tag}", psi, None, lin(z, trial_strain(0.0, -65, -65), 24)))
        out.append((f"confined_compression_{tag}", psi, None, lin(z, trial_strain(-1, -20, -100), 24)))
        j = v(0.3, 0.0, -0.25)            # tension with compression: returns end on the junction line
        out.append((f"junction_{tag}", psi, None, lin(z, j, 16) + lin(j, 0.6 * j, 4) + lin(0.6 * j, 1.4 * j, 8)))
        # yield on the hyperbola, then rotate the principal axes by 45 degrees about z
        r1 = v(-2.0, 1.0)
        r2 = v(-0.5, -0.5, 0, -1.5)
        out.append((f"rotation_{tag}", psi, None, lin(z, r1, 16) + lin(r1, r2, 16)))
    table = [(0.0, C), (2e-4, 0.6 * C), (6e-4, 0.4 * C)]
    sh = np.array([-1, 0.5, 0, 0, 0, 0.0])
    out.append(("softening_compression_shear_psi15", 15.0, table, [s * 1e-3 * sh for s in np.linspace(0.1, 2.5, 30)]))
    ex = np.array([1, 0, 0, 0, 0, 0.0])
    out.append(("softening_tension_psi15", 15.0, table, [s * 1e-4 * ex for s in np.linspace(0.02, 0.6, 15)]))
    return out


def check(library, out_json=None, only=None):
    os.environ.pop("CCX_MC_TCUT", None)
    os.environ["CCX_MC_TCUT_RATIO"] = str(RATIO)
    report, worst = [], {"stress": 0.0, "peeq": 0.0, "epl": 0.0, "tangent_self": 0.0, "tangent_ref": 0.0}
    for name, psi, table, strains in paths():
        if only and not any(o in name for o in only.split(",")):
            continue
        nat = NativeHyperbolic(library, psi, table)
        ref = HyperbolicReference(E, NU, PHI, psi, C, ratio=RATIO, table=table)
        sn, sr = np.zeros(7), np.zeros(7)
        rows = []
        for n, strain in enumerate(strains):
            s_n, out_n, t_n, cut = nat.update(strain, sn)
            if cut < 1:
                raise SystemExit(f"{name}: native cutback request at increment {n + 1}")
            s_r, out_r, active = ref.update(strain, sr)
            scale = max(np.abs(s_r).max(), C)
            ds = np.abs(s_n - s_r).max() / scale
            dp = abs(out_n[0] - out_r[0]) / max(abs(out_r[0]), 1e-9)
            de = np.abs(out_n[1:] - out_r[1:]).max() / max(np.abs(out_r[1:]).max(), 1e-9)
            piece = which_piece(ref, s_r, out_r[0]) if active else ""
            row = {"inc": n + 1, "plastic": bool(active), "piece": piece, "active": [list(a) for a in active],
                   "stress_rel": ds, "peeq": out_r[0], "peeq_rel": dp, "epl_rel": de}
            if active:
                h = 1e-10
                f_self = fd(nat.update, strain, sn, h)
                f_ref = fd(lambda e, st: ref.update(e, st)[:1], strain, sr, h)
                tsc = E                 # the tip tangent is exactly zero (perfect plasticity)
                row["tangent_self"] = np.abs(t_n - f_self).max() / tsc
                row["tangent_ref"] = np.abs(t_n - f_ref).max() / tsc
                row["skew"] = float(np.abs(t_n - t_n.T).max() / tsc)
                worst["tangent_self"] = max(worst["tangent_self"], row["tangent_self"])
                worst["tangent_ref"] = max(worst["tangent_ref"], row["tangent_ref"])
            worst["stress"] = max(worst["stress"], ds)
            if out_r[0] > 1e-9:
                worst["peeq"] = max(worst["peeq"], dp)
                worst["epl"] = max(worst["epl"], de)
            rows.append(row)
            sn, sr = out_n, out_r
        plastic = sum(r["plastic"] for r in rows)
        sets = sorted({tuple(map(tuple, r["active"])) for r in rows if r["plastic"]})
        hyp = sum(r["piece"] == "hyperbola" for r in rows)
        print(f"{name:38s} incs {len(rows):3d} plastic {plastic:3d} (hyperbola {hyp:3d})  max stress {max(r['stress_rel'] for r in rows):.2e}"
              f"  tangent self {max([r.get('tangent_self', 0) for r in rows]):.2e}"
              f" ref {max([r.get('tangent_ref', 0) for r in rows]):.2e}  sets {sets}")
        report.append({"path": name, "psi": psi, "table": table, "rows": rows})
    print("worst", json.dumps(worst))
    if out_json:
        Path(out_json).write_text(json.dumps({"worst": worst, "paths": report}, indent=1))
    return worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("target"); b.add_argument("source"); b.add_argument("output")
    c = sub.add_parser("check"); c.add_argument("library"); c.add_argument("--json"); c.add_argument("--only")
    a = ap.parse_args()
    if a.cmd == "build":
        print(json.dumps(build_library(a.target, a.source, a.output), indent=2))
    else:
        w = check(a.library, a.json, a.only)
        ok = w["stress"] < 1e-8 and w["peeq"] < 1e-6 and w["epl"] < 1e-6 and w["tangent_self"] < 1e-4 and w["tangent_ref"] < 1e-3
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
