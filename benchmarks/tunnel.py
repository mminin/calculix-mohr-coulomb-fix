"""Circular opening in Mohr-Coulomb rock, plane strain: CalculiX against the closed-form solution, and the
same model at 1, 4 and 16 OpenMP threads.

A hole of radius RI in a quarter annulus to RO (symmetry on x = 0 and y = 0), structured CPE8 mesh. In-situ
stress hydrostatic, sigma = -P0 in all three directions (*INITIAL CONDITIONS, TYPE=STRESS). One step: the
outer pressure stays at P0 and the internal pressure ramps P0 -> PI. Closed form (compression positive,
perfectly plastic, small strain; Salencon 1969, Brown et al. 1983):
  k = (1+sin phi)/(1-sin phi), sc = 2c cos(phi)/(1-sin(phi)), p_cr = (2 P0 - sc)/(1+k)
  plastic zone RI < r < R: s_r = (PI + sc/(k-1)) (r/RI)^(k-1) - sc/(k-1), s_t = k s_r + sc
  R = RI [(p_cr + sc/(k-1)) / (PI + sc/(k-1))]^(1/(k-1))
  elastic zone: s_r = P0 - (P0-p_cr)(R/r)^2, s_t = P0 + (P0-p_cr)(R/r)^2
Displacement: elastic zone u = -(P0-p_cr) R^2/(2 G r) (outward +); plastic zone from the flow rule
eps_r^p + m eps_t^p = 0 (m = (1+sin psi)/(1-sin psi)), integrated inward from R. RO/R > 30, so the finite
outer boundary changes the stresses by less than 1e-3.

All three dilation angles must complete and match the closed form. Before
patch 0006, the non-associated cases stopped before the end of unloading.
The loading is monotonic with fixed principal axes, so stock's associated
stress return is right too and is not a useful negative control here.
"""
import os

import numpy as np

from common import Outcome, last_time, run_ccx, stage
import frd_binary

RI, RO = 1.0, 50.0
E, NU, C, PHI = 5000.0, 0.25, 1.0, 30.0
P0, PI = 10.0, 1.0
NR, NT, H0 = 120, 24, 0.02       # radial elements, circumferential elements, first radial size
NIP = 27                         # CPE8 is expanded to C3D20 (3x3x3 integration points)


def analytic(psi):
    s = np.sin(np.radians(PHI))
    k, sc = (1 + s) / (1 - s), 2 * C * np.cos(np.radians(PHI)) / (1 - s)
    m = (1 + np.sin(np.radians(psi))) / (1 - np.sin(np.radians(psi)))
    pcr = (2 * P0 - sc) / (1 + k)
    a = sc / (k - 1)
    R = RI * ((pcr + a) / (PI + a)) ** (1 / (k - 1))
    G = E / (2 * (1 + NU))

    def stress(r):
        r = np.asarray(r, float)
        sr = np.where(r < R, (PI + a) * (r / RI) ** (k - 1) - a, P0 - (P0 - pcr) * (R / r) ** 2)
        st = np.where(r < R, k * sr + sc, P0 + (P0 - pcr) * (R / r) ** 2)
        return sr, st

    def du(r, u):               # du/dr = eps_r = eps_r^e + eps_r^p, eps_r^p = -m eps_t^p = -m (u/r - eps_t^e)
        sr, st = stress(r)
        dsr, dst = -(sr - P0), -(st - P0)            # tension-positive stress change
        er = ((1 - NU ** 2) * dsr - NU * (1 + NU) * dst) / E
        et = ((1 - NU ** 2) * dst - NU * (1 + NU) * dsr) / E
        return er + m * et - m * u / r

    # classical RK4 inward from R; 20000 steps make the integration error negligible (< 1e-10 relative)
    n, u, r = 20000, -(P0 - pcr) * R / (2 * G), R
    h = (RI - R) / n
    for _ in range(n):
        k1 = du(r, u); k2 = du(r + h / 2, u + h * k1 / 2); k3 = du(r + h / 2, u + h * k2 / 2); k4 = du(r + h, u + h * k3)
        u += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        r += h
    return dict(R=R, stress=stress, u_wall=u)


def mesh(nr=NR, h0=H0):
    """Structured quarter annulus: corner and mid-side nodes on a polar grid, arcs exact. nr radial elements,
    the first of size h0, growing geometrically."""
    lo, hi = 1.0 + 1e-9, 2.0          # geometric progression with first size h0: h0 (q^nr - 1)/(q - 1) = RO - RI
    for _ in range(200):
        q = 0.5 * (lo + hi)
        lo, hi = (lo, q) if h0 * (q ** nr - 1) / (q - 1) > RO - RI else (q, hi)
    rc = RI + h0 * (q ** np.arange(nr + 1) - 1) / (q - 1)
    rc[-1] = RO
    rr = np.empty(2 * nr + 1); rr[0::2] = rc; rr[1::2] = 0.5 * (rc[:-1] + rc[1:])
    th = np.linspace(0.0, np.pi / 2, 2 * NT + 1)
    nid, X = {}, {}
    for i in range(2 * nr + 1):
        for j in range(2 * NT + 1):
            if i % 2 and j % 2:
                continue                  # no centre nodes in 8-node elements
            nid[i, j] = len(nid) + 1
            X[nid[i, j]] = (rr[i] * np.cos(th[j]), rr[i] * np.sin(th[j]))
    for i in range(2 * nr + 1):
        X[nid[i, 2 * NT]] = (0.0, rr[i])         # exactly on x = 0 (cos(pi/2) is 6e-17)
    conn = []
    for a in range(nr):
        for b in range(NT):
            i, j = 2 * a, 2 * b      # counter-clockwise: (r, th), (r+, th), (r+, th+), (r, th+), then mid-sides
            conn.append([nid[i, j], nid[i + 2, j], nid[i + 2, j + 2], nid[i, j + 2],
                         nid[i + 1, j], nid[i + 2, j + 1], nid[i + 1, j + 2], nid[i, j + 1]])
    inner = [(e + 1, 4) for e in range(len(conn)) if e // NT == 0]          # face 4: nodes 4-1, r = RI
    outer = [(e + 1, 2) for e in range(len(conn)) if e // NT == nr - 1]     # face 2: nodes 2-3, r = RO
    x0 = [nid[i, 2 * NT] for i in range(2 * nr + 1)]
    y0 = [nid[i, 0] for i in range(2 * nr + 1)]
    return X, conn, inner, outer, x0, y0


def deck(psi, nr=NR, h0=H0, *, double=False):
    X, conn, inner, outer, x0, y0 = mesh(nr, h0)
    L = ["** circular opening in Mohr-Coulomb rock, plane strain", "*NODE, NSET=Nall"]
    L += [f"{n}, {X[n][0]:.12e}, {X[n][1]:.12e}" for n in sorted(X)]
    L += ["*ELEMENT, TYPE=CPE8, ELSET=Eall"] + [f"{e+1}, " + ", ".join(map(str, nn)) for e, nn in enumerate(conn)]
    L += ["*NSET, NSET=X0"] + [f"{n}," for n in x0] + ["*NSET, NSET=Y0"] + [f"{n}," for n in y0]
    L += ["*MATERIAL, NAME=MC", "*ELASTIC", f"{E}, {NU}", "*MOHR COULOMB", f"{PHI}, {psi}",
          "*MOHR COULOMB HARDENING", f"{C}, 0.", f"{C}, 1000.", "*SOLID SECTION, ELSET=Eall, MATERIAL=MC", "1.",
          "*BOUNDARY", "X0, 1, 1, 0.", "Y0, 2, 2, 0.",
          "*AMPLITUDE, NAME=HOLD", "0., 1., 1., 1.", "*AMPLITUDE, NAME=UNLOAD", f"0., 1., 1., {PI/P0}",
          "*INITIAL CONDITIONS, TYPE=STRESS"]
    L += [f"{e+1}, {ip}, {-P0}, {-P0}, {-P0}, 0., 0., 0." for e in range(len(conn)) for ip in range(1, NIP + 1)]
    L += ["*STEP, INC=1000", "*STATIC", "0.02, 1., 1e-6, 0.05", "*DLOAD, AMPLITUDE=HOLD"]
    L += [f"{e}, P{f}, {P0}" for e, f in outer] + ["*DLOAD, AMPLITUDE=UNLOAD"] + [f"{e}, P{f}, {P0}" for e, f in inner]
    return L + ["*NODE OUTPUT,DOUBLE" if double else "*NODE FILE", "U",
                "*ELEMENT OUTPUT,DOUBLE" if double else "*EL FILE", "S, PEEQ", "*END STEP"]


def frd_blocks(fn):
    """Nodal coordinates and every result block, keyed (name, occurrence)."""
    xy, out, cur, name = {}, {}, None, None
    with open(fn, errors="replace") as f:
        for line in f:
            if line.startswith("    2C"):
                name, cur = "COORD", {}; continue
            if line.startswith(" -4"):
                name = line.split()[1]; cur = {}; continue
            if line.startswith(" -3"):
                if name == "COORD":
                    xy = cur
                elif name:
                    k = 0
                    while (name, k) in out:
                        k += 1
                    out[name, k] = cur
                name = None; continue
            if line.startswith(" -1") and name:
                n = int(line[3:13])
                cur[n] = [float(line[13 + 12 * i:25 + 12 * i]) for i in range((len(line.rstrip()) - 13) // 12)]
    return xy, out


def last(blocks, name):
    k = max(i for (n, i) in blocks if n == name)
    return blocks[name, k]


def closed_form_errors(fn, psi, *, double=False):
    if double:
        nodes, _, frames = frd_binary.read(fn)
        xy = dict(zip(nodes['id'], nodes['value']))
        B = {}
        for frame in frames:
            occurrence = sum(k[0] == frame.name for k in B)
            B[frame.name, occurrence] = dict(zip(frame.ids, frame.values))
    else:
        xy, B = frd_blocks(fn)
    S, U, PE = last(B, "STRESS"), last(B, "DISP"), last(B, "PE")
    ns = sorted((n for n in xy if abs(xy[n][1]) < 1e-9), key=lambda n: xy[n][0])     # the line y = 0
    r = np.array([xy[n][0] for n in ns])
    sr, st = -np.array([S[n][0] for n in ns]), -np.array([S[n][1] for n in ns])
    pe = np.array([PE[n][0] for n in ns])
    A = analytic(psi)
    ar, at = A["stress"](r)
    m = r < 10.0
    yl = np.where(pe > 1e-7)[0]
    i = yl.max() if len(yl) else 0
    R = r[i] + (r[i + 1] - r[i]) * pe[i] / max(pe[i] - pe[i + 1], 1e-30) if len(yl) else RI
    return dict(R=abs(R - A["R"]) / A["R"], sr=np.abs(sr[m] - ar[m]).max() / P0, st=np.abs(st[m] - at[m]).max() / P0,
                u=abs(U[ns[0]][0] - A["u_wall"]) / abs(A["u_wall"]))


def run(root, patched, stock=None, threads=(1, 4, 16)):
    out = []
    # psi = 30 against the closed form, then the same deck at other thread counts
    runs = {}
    for t in threads:
        d = stage(root, "psi30", f"patched_t{t}", deck(30, double=True))
        runs[t] = (run_ccx(patched, d, threads=t, timeout=3600), d)
    rc, d = runs[threads[0]]
    if rc != 0 or last_time(os.path.join(d, "job.sta")) < 1.0 - 1e-9:
        out.append(Outcome("tunnel/psi30", "fail", f"did not reach the end of the unloading (exit {rc})"))
    else:
        try:
            e = closed_form_errors(os.path.join(d, "job.frd"), 30, double=True)
            good = e["R"] <= 5e-3 and e["sr"] <= 1e-2 and e["st"] <= 2e-2 and e["u"] <= 5e-3
            out.append(Outcome("tunnel/psi30", "pass" if good else "fail",
                               f"plastic radius {e['R']:.2%}, wall displacement {e['u']:.2%}, max stress error "
                               f"s_r {e['sr']:.1e} p0, s_t {e['st']:.1e} p0 (limits 0.5 %, 0.5 %, 1e-2, 2e-2; r < 10)"))
        except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError) as error:
            out.append(Outcome("tunnel/psi30", "fail", f"invalid full-precision closed-form comparison: {error}"))
        for t in threads[1:]:
            rct, dt = runs[t]
            if rct != 0 or last_time(os.path.join(dt, "job.sta")) < 1.0 - 1e-9:
                out.append(Outcome(f"openmp/{t}_threads", "fail", f"incomplete unloading (exit {rct})")); continue
            try:
                result = frd_binary.compare(os.path.join(dt, "job.frd"), os.path.join(d, "job.frd"))
                detail = (f"vs {threads[0]} thread(s), binary double: " +
                          ", ".join(f"{k} {v:.1e}" for k, v in sorted(result['double_relative_errors'].items())) +
                          " (DISP/PE equal at native ASCII precision; double STRESS <= 1e-10)")
                out.append(Outcome(f"openmp/{t}_threads", "pass" if result['passed'] else "fail", detail))
            except (OSError, ValueError) as error:
                out.append(Outcome(f"openmp/{t}_threads", "fail", f"invalid full-precision comparison: {error}"))
    for psi in (0, 10):
        d = stage(root, f"psi{psi}", "patched", deck(psi))
        rc = run_ccx(patched, d, threads=4, timeout=1800)
        t = last_time(os.path.join(d, "job.sta"))
        done = rc == 0 and t >= 1.0 - 1e-9
        status = "fail"
        detail = ""
        if done:
            try:
                errors = closed_form_errors(os.path.join(d, "job.frd"), psi)
                good = (np.isfinite(list(errors.values())).all() and errors["R"] <= 5e-3
                        and errors["sr"] <= 1e-2 and errors["st"] <= 2e-2 and errors["u"] <= 5e-3)
                status = "pass" if good else "fail"
                detail = (f"; plastic radius {errors['R']:.2%}, wall displacement {errors['u']:.2%}, "
                          f"stress s_r {errors['sr']:.2e} p0, s_t {errors['st']:.2e} p0")
            except (OSError, KeyError, ValueError, IndexError, ZeroDivisionError) as error:
                detail = f"; missing or invalid closed-form comparison: {error}"
        out.append(Outcome(f"tunnel/psi{psi}", status,
                           f"reached {t:.1%} of the unloading ({'timeout' if rc is None else f'exit {rc}'})" + detail))
    return out
