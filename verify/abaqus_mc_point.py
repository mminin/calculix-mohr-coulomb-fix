"""Issue 024: the native Abaqus-flow-potential return against the independent reference.

  python3 verify/abaqus_mc_point.py build TARGET PATCHED_SRC LIB.so
  python3 verify/abaqus_mc_point.py check LIB.so [--json OUT.json] [--only NAMES]

Drives mohrcoulomb_full with elcon(6) = eps > 0 (and elcon(7) = e, 0 = Abaqus default) along
strain paths and compares, at every increment: stress, PEEQ and plastic strain with
verify/abaqus_mc_reference.py; the native full tangent (symmetric part + skew) with finite
differences of the native return itself and of the reference. Case A material (issue 020):
E 30 GPa, nu 0.25, phi 68.7171, c 1.833498 MPa, psi 15 and psi = phi, with and without the
cut-off cap sigma_t = 0.2840254 c, other eccentricities, and a softening table.
"""
import argparse
import ctypes as ct
import json
import math
import os
import hashlib
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abaqus_mc_reference import AbaqusMCReference  # noqa: E402
from material_point import build_library  # noqa: E402

RATIO = 0.2840254
E, NU, PHI, C = 30e9, 0.25, 68.7171, 1.833498e6
LIMITS = dict(stress=1e-8, peeq=1e-6, epl=1e-6, tangent_self=1e-4, tangent_ref=1e-3)


def within_limits(worst):
    return set(worst) == set(LIMITS) and all(np.isfinite(worst[k]) and 0 <= worst[k] < v for k,v in LIMITS.items())


class NativeAbaqusMC:
    def __init__(self, library, psi, eps=0.1, e=0.0, table=None):
        k = (1 + math.sin(math.radians(PHI))) / (1 - math.sin(math.radians(PHI)))
        m = (1 + math.sin(math.radians(psi))) / (1 - math.sin(math.radians(psi)))
        self.constants = np.array([E, NU, k, m, 0.0, eps, e], dtype=np.float64)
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


def trial_strain(s1, s2, s3):
    """Tensor strain whose elastic stress is diag(s1, s2, s3) MPa."""
    lam, g2 = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (1 + NU)
    d = lam * np.ones((3, 3)) + g2 * np.eye(3)
    return np.r_[np.linalg.solve(d, np.array([s1, s2, s3]) * 1e6), 0, 0, 0]


def paths():
    """(name, psi, cap, eps, e, table, list of total tensor strains)."""
    lin = lambda a, b, n: [a + (b - a) * s for s in np.linspace(0, 1, n + 1)[1:]]
    z = np.zeros(6)
    v = lambda *a: np.array(a + (0.0,) * (6 - len(a))) * 1e-3
    out = []
    for psi in (15.0, PHI):
        tag = "psi15" if psi == 15.0 else "assoc"
        for cap in (True, False):
            ct_ = tag + ("_cap" if cap else "_nocap")
            a = v(-1.0, 0.5)
            out.append((f"compression_shear_{ct_}", psi, cap, 0.1, 0.0, None,
                        lin(z, 2 * a, 24) + lin(2 * a, 1.2 * a, 6) + lin(1.2 * a, 2.4 * a, 6)))
            # near-edge paths: exactly tied trials sit on a meridian, where the response depends on
            # the direction of the increment (no unique tangent); ties are broken by ~1e-4
            out.append((f"edge_s1_eq_s2_{ct_}", psi, cap, 0.1, 0.0, None, lin(z, trial_strain(-0.5, -0.5075, -75), 24)))
            out.append((f"edge_s2_eq_s3_{ct_}", psi, cap, 0.1, 0.0, None, lin(z, trial_strain(0.0, -65, -65.0065), 24)))
            out.append((f"confined_compression_{ct_}", psi, cap, 0.1, 0.0, None, lin(z, trial_strain(-1, -20, -100), 24)))
            ex = v(1, 0, 1e-4)
            out.append((f"uniaxial_strain_tension_{ct_}", psi, cap, 0.1, 0.0, None,
                        lin(z, 0.03 * ex, 12) + lin(0.03 * ex, -0.01 * ex, 8)))
            out.append((f"biaxial_tension_{ct_}", psi, cap, 0.1, 0.0, None, lin(z, v(0.03, 0.03003), 12)))
            out.append((f"hydrostatic_tension_{ct_}", psi, cap, 0.1, 0.0, None,
                        lin(z, v(0.02, 0.02, 0.02), 10) + lin(v(0.02, 0.02, 0.02), z, 6)))
            j = v(0.3, 0.0, -0.25)            # tension with compression: Mohr-Coulomb and the cap together
            out.append((f"tension_compression_{ct_}", psi, cap, 0.1, 0.0, None,
                        lin(z, j, 16) + lin(j, 0.6 * j, 4) + lin(0.6 * j, 1.4 * j, 8)))
            r1, r2 = v(-2.0, 1.0), v(-0.5, -0.5, 0, -1.5)   # yield, then rotate the principal axes
            out.append((f"rotation_{ct_}", psi, cap, 0.1, 0.0, None, lin(z, r1, 16) + lin(r1, r2, 16)))
    # other eccentricities (Abaqus: 1/2 < e <= 1, eps > 0)
    a = v(-1.0, 0.5)
    for eps, e in ((0.3, 0.0), (1.0, 0.0), (0.1, 0.7), (0.1, 1.0)):
        out.append((f"compression_shear_psi15_cap_eps{eps}_e{e}", 15.0, True, eps, e, None, lin(z, 2 * a, 24)))
        out.append((f"tension_compression_psi15_cap_eps{eps}_e{e}", 15.0, True, eps, e, None, lin(z, v(0.3, 0.0, -0.25), 16)))
    table = [(0.0, C), (2e-4, 0.6 * C), (6e-4, 0.4 * C)]
    sh = np.array([-1, 0.5, 0, 0, 0, 0.0])
    for cap in (True, False):
        ct_ = "cap" if cap else "nocap"
        out.append((f"softening_compression_shear_psi15_{ct_}", 15.0, cap, 0.1, 0.0, table,
                    [s * 1e-3 * sh for s in np.linspace(0.1, 2.5, 30)]))
    ex = np.array([1, 0, 1e-4, 0, 0, 0.0])
    out.append(("softening_tension_psi15_cap", 15.0, True, 0.1, 0.0, table, [s * 1e-4 * ex for s in np.linspace(0.02, 0.6, 15)]))
    return out


def check(library, out_json=None, only=None, with_cap=True):
    """The native cut-off configuration is cached once per process (pthread_once), so one
    process checks either the paths with the cap (CCX_MC_TCUT_RATIO set) or those without."""
    os.environ.pop("CCX_MC_TCUT", None)
    os.environ.pop("CCX_MC_TCUT_RATIO", None)
    if with_cap:
        os.environ["CCX_MC_TCUT_RATIO"] = str(RATIO)
    report, worst = [], {"stress": 0.0, "peeq": 0.0, "epl": 0.0, "tangent_self": 0.0, "tangent_ref": 0.0}
    for name, psi, cap, eps, e, table, strains in paths():
        if cap != with_cap or (only and not any(o in name for o in only.split(","))):
            continue
        nat = NativeAbaqusMC(library, psi, eps, e, table)
        ref = AbaqusMCReference(E, NU, PHI, psi, C, eps=eps, e=(e or None), ratio=RATIO if cap else None, table=table)
        sn, sr = np.zeros(7), np.zeros(7)
        rows = []
        for n, strain in enumerate(strains):
            s_n, out_n, t_n, cut = nat.update(strain, sn)
            if not np.isfinite(cut) or cut <= 0 or not all(np.isfinite(x).all() for x in (s_n,out_n,t_n)):
                raise SystemExit(f"{name}: invalid native result at increment {n + 1}")
            if cut < 1:
                raise SystemExit(f"{name}: native cutback request at increment {n + 1}")
            s_r, out_r, active = ref.update(strain, sr)
            if not all(np.isfinite(x).all() for x in (s_r,out_r)):
                raise SystemExit(f"{name}: nonfinite reference at increment {n + 1}")
            scale = max(np.abs(s_r).max(), C)
            ds = np.abs(s_n - s_r).max() / scale
            dp = abs(out_n[0] - out_r[0]) / max(abs(out_r[0]), 1e-9)
            de = np.abs(out_n[1:] - out_r[1:]).max() / max(np.abs(out_r[1:]).max(), 1e-9)
            row = {"inc": n + 1, "plastic": bool(active), "active": list(active),
                   "stress_rel": ds, "peeq": out_r[0], "peeq_rel": dp, "epl_rel": de}
            # at returned states with two (nearly) equal principal stresses the response depends
            # on the direction of the strain increment (an edge or vertex of the sharp yield
            # surface): no unique tangent exists and central differences average two one-sided
            # slopes, so the tangent is compared only away from such ties
            t3 = np.array([[s_r[0], s_r[3], s_r[4]], [s_r[3], s_r[1], s_r[5]], [s_r[4], s_r[5], s_r[2]]])
            wv = np.linalg.eigvalsh(t3)
            tie = active and min(wv[1] - wv[0], wv[2] - wv[1]) < 1e-6 * max(np.abs(wv).max(), C)
            row["tie"] = bool(tie)
            if active and not tie:
                h = 1e-10
                f_self = fd(nat.update, strain, sn, h)
                f_ref = fd(lambda x, st: ref.update(x, st)[:1], strain, sr, h)
                if not all(np.isfinite(x).all() for x in (f_self,f_ref)):
                    raise SystemExit(f"{name}: nonfinite tangent comparison at increment {n + 1}")
                row["tangent_self"] = np.abs(t_n - f_self).max() / E
                row["tangent_ref"] = np.abs(t_n - f_ref).max() / E
                row["skew"] = float(np.abs(t_n - t_n.T).max() / E)
                worst["tangent_self"] = max(worst["tangent_self"], row["tangent_self"])
                worst["tangent_ref"] = max(worst["tangent_ref"], row["tangent_ref"])
            worst["stress"] = max(worst["stress"], ds)
            if out_r[0] > 1e-9:
                worst["peeq"] = max(worst["peeq"], dp)
                worst["epl"] = max(worst["epl"], de)
            rows.append(row)
            sn, sr = out_n, out_r
        plastic = sum(r["plastic"] for r in rows)
        sets = sorted({tuple(r["active"]) for r in rows if r["plastic"]})
        ties = sum(r.get("tie", False) for r in rows)
        print(f"{name:46s} incs {len(rows):3d} plastic {plastic:3d}  max stress {max(r['stress_rel'] for r in rows):.2e}"
              f"  tangent self {max([r.get('tangent_self', 0) for r in rows]):.2e}"
              f" ref {max([r.get('tangent_ref', 0) for r in rows]):.2e}"
              f" skew {max([r.get('skew', 0) for r in rows]):.2e} ties {ties}  sets {sets}", flush=True)
        report.append({"path": name, "psi": psi, "cap": cap, "eps": eps, "e": e, "table": table, "rows": rows})
    if not report:
        raise SystemExit('no material paths selected')
    print("worst", json.dumps(worst))
    if out_json:
        Path(out_json).write_text(json.dumps({"worst": worst, "paths": report}, indent=1))
    return worst


def check_both(library, out_json=None, only=None, timeout=1800):
    """Run cap/no-cap in isolated processes and preserve complete path coverage."""
    selected = [p for p in paths() if not only or any(o in p[0] for o in only.split(','))]
    if not selected or not np.isfinite(timeout) or timeout <= 0:
        raise ValueError('no paths selected or invalid timeout')
    report = dict(passed=False, full_suite=only is None, paths=[], worst={}, phases=[],
                  expected_paths=len(selected), library_sha256=hashlib.sha256(Path(library).read_bytes()).hexdigest())
    try:
        with tempfile.TemporaryDirectory(prefix='ccx-mw-paths-') as temporary:
            for cap in (True, False):
                expected = [p[0] for p in selected if p[2] == cap]
                if not expected:
                    continue
                output = Path(temporary)/('cap.json' if cap else 'no-cap.json')
                command = [sys.executable, str(Path(__file__).resolve()), 'check', str(Path(library).resolve()),
                           '--cap', 'yes' if cap else 'no', '--json', str(output)]
                if only:
                    command += ['--only', only]
                phase = dict(cap=cap, command=command, timeout=False)
                report['phases'].append(phase)
                start = time.monotonic()
                try:
                    phase['exit'] = subprocess.run(command, timeout=timeout).returncode
                except subprocess.TimeoutExpired:
                    phase.update(exit=None, timeout=True)
                phase['elapsed_seconds'] = time.monotonic()-start
                if phase['timeout'] or phase['exit'] != 0:
                    return report
                data = json.loads(output.read_text())
                if [p['path'] for p in data['paths']] != expected or any(p['cap'] != cap for p in data['paths']):
                    raise ValueError('child material path coverage differs from the selected suite')
                if not within_limits(data['worst']):
                    raise ValueError('child material comparisons exceed limits or are incomplete')
                report['paths'].extend(data['paths'])
                for key, value in data['worst'].items():
                    if not np.isfinite(value):
                        raise ValueError('nonfinite material comparison')
                    report['worst'][key] = max(report['worst'].get(key, 0.), value)
        report['passed'] = len(report['paths']) == len(selected)
        return report
    finally:
        if out_json:
            Path(out_json).write_text(json.dumps(report, indent=1, allow_nan=False)+'\n')


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("target"); b.add_argument("source"); b.add_argument("output")
    c = sub.add_parser("check"); c.add_argument("library"); c.add_argument("--json"); c.add_argument("--only")
    c.add_argument("--cap", choices=("both", "yes", "no"), default="both")
    c.add_argument("--timeout", type=float, default=1800, help='seconds per isolated cap configuration')
    a = ap.parse_args()
    if a.cmd == "build":
        print(json.dumps(build_library(a.target, a.source, a.output), indent=2))
    else:
        if a.cap == 'both':
            result = check_both(a.library, a.json, a.only, a.timeout)
            print('PASS' if result['passed'] else 'FAIL', len(result['paths']), 'paths')
            sys.exit(0 if result['passed'] else 1)
        w = check(a.library, a.json, a.only, a.cap == "yes")
        ok = within_limits(w)
        print("PASS" if ok else "FAIL")
        sys.exit(0 if ok else 1)
