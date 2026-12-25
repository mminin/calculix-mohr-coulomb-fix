"""State handling and other analysis types: restart, initial conditions, temperature, explicit dynamics.

All cases use the path of verify's unload_psi10 (load, partial unload, unload to zero, reload) on one C3D8
with all nodes displacement driven:
  R_full     continuous run, 4 steps; against mc_reference (same increments)
  R_write    step 1 only, *RESTART, WRITE  } R_read must reproduce R_full steps 2-4 exactly
  R_read     *RESTART, READ, steps 2-4     }
  S_solution *INITIAL CONDITIONS, TYPE=SOLUTION with PEEQ and eps_p after step 1 (from the reference), then
             steps 2-4: the stresses must equal R_full's
  P_plastic  the same with TYPE=PLASTIC STRAIN (CalculiX restarts PEEQ at 0 there, so only stresses count)
  T_temp     E(T) 1000 at T=0, 500 at T=100, expansion 1e-4; T ramps 0 -> 50 in step 2, 50 -> 100 in step 4;
             against a reference with D(T_n+1) and thermal strain alpha*T
  X_explicit the 4 steps in *DYNAMIC, EXPLICIT. *BOUNDARY acts at the start of a dynamic step, so the
             reference is one return per step, compared at the step ends
Negative controls (stock must be wrong): R_full, S_solution, P_plastic, T_temp, X_explicit.
"""
import os
import shutil

import numpy as np

from common import MohrCoulomb, Outcome, T, drive, read_dat, rel, run_ccx, stage, to_tensor

NINC = 20
PSI, PHI, C, NU, E0 = 10.0, 30.0, 1.0, 0.25, 1000.0
STEPS = [T(-0.01, 0.002), T(-0.005, 0.001), T(), T(-0.012, 0.0024)]
ALPHA = 1e-4
TEMPS = [0.0, 50.0, 50.0, 100.0]          # temperature at the end of each step (T_temp)
NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
TOL = 1e-5        # against a reference (7 printed digits)
EXACT = 1e-10     # between two CalculiX runs that must agree


def E_of(Tc):
    return E0 + (500.0 - E0) * Tc / 100.0


def vec(e):
    return np.array([e[0, 0], e[1, 1], e[2, 2], e[0, 1], e[0, 2], e[1, 2]])


def eps_path(steps):
    out, prev = [], T()
    for eps in steps:
        out += [vec(prev + (eps - prev) * i / NINC) for i in range(1, NINC + 1)]
        prev = eps
    return out


def header(elastic_lines, extra_mat=(), density=False, mc_temps=None):
    L = ["*NODE, NSET=Nall"] + [f"{i+1}, {x}, {y}, {z}" for i, (x, y, z) in enumerate(NODES)]
    L += ["*ELEMENT, TYPE=C3D8, ELSET=Eall", "1, 1, 2, 3, 4, 5, 6, 7, 8", "*MATERIAL, NAME=MC", "*ELASTIC"]
    L += list(elastic_lines)
    if mc_temps is None:
        L += ["*MOHR COULOMB", f"{PHI}, {PSI}", "*MOHR COULOMB HARDENING", f"{C}, 0.", f"{C}, 1000."]
    else:   # the same temperature points on every material card, or E is not interpolated
        L += ["*MOHR COULOMB"] + [f"{PHI}, {PSI}, {Tc}" for Tc in mc_temps]
        L += ["*MOHR COULOMB HARDENING"] + [f"{C}, {pe}, {Tc}" for Tc in mc_temps for pe in (0., 1000.)]
    L += list(extra_mat)
    if density:
        L += ["*DENSITY", "1.e-6"]
    return L + ["*SOLID SECTION, ELSET=Eall, MATERIAL=MC"]


def step(eps, kind="static", extra=()):
    L = ["*STEP, INC=100000"]
    L += ["*STATIC, DIRECT", f"{1.0/NINC}, 1."] if kind == "static" else ["*DYNAMIC, EXPLICIT", "1.e-4, 1."]
    L += ["*BOUNDARY"]
    for n, x in enumerate(NODES):
        u = eps @ np.array(x, float)
        L += [f"{n+1}, {d+1}, {d+1}, {u[d]:.12e}" for d in range(3)]
    L += list(extra)
    L += ["*EL PRINT, ELSET=Eall" + ("" if kind == "static" else ", FREQUENCY=10000"), "S, PEEQ", "*END STEP"]
    return L


def state_after_step1():
    """eps_p and PEEQ after step 1 from the reference (same increments as CalculiX)."""
    mat = MohrCoulomb(E0, NU, PHI, PSI, C)
    D = mat.D6()
    eps_p, peeq = np.zeros(6), 0.0
    for e in eps_path(STEPS[:1]):
        st = D @ (e - eps_p)
        sig, _, _ = mat.update(st)
        dep = np.linalg.solve(D, st - sig)
        eps_p += dep
        t = to_tensor(dep)
        peeq += np.sqrt(2 / 3 * np.sum(t * t))
    return eps_p, peeq


def decks():
    el = ["1000., 0.25"]
    full = header(el)
    for s in STEPS:
        full += step(s)
    rw = header(el) + step(STEPS[0])
    rw.insert(rw.index("*STEP, INC=100000") + 1, "*RESTART, WRITE")
    rr = ["*RESTART, READ"]
    for s in STEPS[1:]:
        rr += step(s)
    ep0, pe0 = state_after_step1()
    # *DEPVAR sizes the state variables at read time; TYPE=SOLUTION takes 6 values on the first line
    # (PEEQ and eps_p 11, 22, 33, 12, 13) and the 7th (eps_p 23) on the next
    sol = header(el, extra_mat=["*DEPVAR", "7"]) + ["*INITIAL CONDITIONS, TYPE=SOLUTION"]
    for ip in range(1, 9):
        sol += [f"1, {ip}, {pe0:.12e}, " + ", ".join(f"{v:.12e}" for v in ep0[:5]), f"{ep0[5]:.12e}"]
    pl = header(el) + ["*INITIAL CONDITIONS, TYPE=PLASTIC STRAIN"]
    pl += [f"1, {ip}, " + ", ".join(f"{v:.12e}" for v in ep0) for ip in range(1, 9)]
    for s in STEPS[1:]:
        sol += step(s)
        pl += step(s)
    tt = header(["1000., 0.25, 0.", "500., 0.25, 100."], ["*EXPANSION", f"{ALPHA}"], mc_temps=[0., 100.])
    tt += ["*INITIAL CONDITIONS, TYPE=TEMPERATURE", "Nall, 0."]
    for s, Tc in zip(STEPS, TEMPS):
        tt += step(s, extra=["*TEMPERATURE", f"Nall, {Tc}"])
    xe = header(el, density=True)
    for s in STEPS:
        xe += step(s, kind="explicit")
    return dict(R_full=full, R_write=rw, R_read=rr, S_solution=sol, P_plastic=pl, T_temp=tt, X_explicit=xe)


def temperature_reference():
    out, eps_p, prev, prevT = [], np.zeros(6), T(), 0.0
    for s, Tend in zip(STEPS, TEMPS):
        for i in range(1, NINC + 1):
            Tc = prevT + (Tend - prevT) * i / NINC
            mat = MohrCoulomb(E_of(Tc), NU, PHI, PSI, C)
            D = mat.D6()
            e_mech = vec(prev + (s - prev) * i / NINC) - ALPHA * Tc * np.array([1, 1, 1, 0, 0, 0.])
            st = D @ (e_mech - eps_p)
            sig, _, _ = mat.update(st)
            eps_p += np.linalg.solve(D, st - sig)
            out.append(sig)
        prev, prevT = s, Tend
    return np.array(out)


def explicit_records(fn):
    """(time, stress of element 1 ip 1, PEEQ) for every printed increment of an explicit run."""
    d, tcur, mode = [], None, None
    with open(fn) as f:
        for line in f:
            if "stresses (elem" in line:
                tcur = float(line.split()[-1]); mode = "S"; continue
            if "equivalent plastic" in line:
                mode = "P"; continue
            q = line.split()
            if mode == "S" and len(q) == 8 and q[1] == "1":
                d.append([tcur, np.array([float(x) for x in q[2:8]]), None]); mode = None
            elif mode == "P" and len(q) == 3 and q[1] == "1":
                d[-1][2] = float(q[2]); mode = None
    return d


def run_binary(root, tag, binary):
    """Run every case with one binary; return {case: (exit code, stresses, PEEQ)}."""
    res = {}
    D = decks()
    for case in ("R_full", "R_write", "S_solution", "P_plastic", "T_temp", "X_explicit"):
        d = stage(root, case, tag, D[case])
        rc = run_ccx(binary, d)
        dat = os.path.join(d, "job.dat")
        res[case] = (rc, *read_dat(dat)) if os.path.exists(dat) else (rc, np.zeros((0, 6)), np.zeros(0))
    d = stage(root, "R_read", tag, D["R_read"])
    rout = os.path.join(root, "R_write", tag, "job.rout")
    if os.path.exists(rout):
        shutil.copyfile(rout, os.path.join(d, "job.rin"))
    rc = run_ccx(binary, d)
    dat = os.path.join(d, "job.dat")
    res["R_read"] = (rc, *read_dat(dat)) if os.path.exists(dat) else (rc, np.zeros((0, 6)), np.zeros(0))
    res["X_records"] = explicit_records(os.path.join(root, "X_explicit", tag, "job.dat")) \
        if os.path.exists(os.path.join(root, "X_explicit", tag, "job.dat")) else []
    return res


def measures(res):
    """The numbers every criterion is built from; inf where a run is incomplete."""
    mat = MohrCoulomb(E0, NU, PHI, PSI, C)
    ref = drive(mat, eps_path(STEPS))
    R = np.array([r[0] for r in ref])
    scale = np.abs(R).max()
    m = {}
    rc, S, P = res["R_full"]
    full_ok = rc == 0 and S.shape == R.shape
    m["R_full"] = np.abs(S - R).max() / scale if full_ok else np.inf
    m["R_full_peeq"] = rel(P[-1], ref[-1][1]) if full_ok else np.inf
    for case in ("R_read", "S_solution", "P_plastic"):
        rc, Sx, Px = res[case]
        if rc != 0 or not full_ok or Sx.shape != (3 * NINC, 6):
            m[case] = np.inf; m[case + "_peeq"] = np.inf
            continue
        # a restart continues from the step-1 strain, so every increment of steps 2-4 must agree; the
        # initial-condition runs start step 2 from zero total strain (elastic, carrying eps_p), so only the
        # end of step 2 and every increment of steps 3-4 can
        first = 0 if case == "R_read" else NINC - 1
        m[case] = np.abs(Sx[first:] - S[NINC + first:]).max() / scale
        m[case + "_peeq"] = rel(Px[-1], P[-1])
    tref = temperature_reference()
    rc, St, _ = res["T_temp"]
    m["T_temp"] = np.abs(St - tref).max() / np.abs(tref).max() if rc == 0 and St.shape == tref.shape else np.inf
    refx = drive(mat, [vec(s) for s in STEPS])
    sc = max(np.abs(r[0]).max() for r in refx)
    ends = [x for x in res["X_records"] if abs(x[0] - round(x[0])) < 1e-6 and round(x[0]) >= 1]
    if res["X_explicit"][0] == 0 and len(ends) == len(STEPS):
        m["X_explicit"] = max(np.abs(x[1] - refx[k][0]).max() / sc for k, x in enumerate(ends))
        m["X_explicit_peeq"] = rel(ends[-1][2], refx[-1][1])
    else:
        m["X_explicit"] = m["X_explicit_peeq"] = np.inf
    return m


def run(root, patched, stock=None):
    mp = measures(run_binary(root, "patched", patched))
    out = []

    def check(name, value, limit, what):
        out.append(Outcome(f"state/{name}", "pass" if value <= limit else "fail", f"{what}: {value:.2e} (limit {limit:g})"))

    check("R_full", mp["R_full"], TOL, "stress vs reference")
    check("R_full_peeq", mp["R_full_peeq"], TOL, "final PEEQ vs reference, relative")
    check("restart", max(mp["R_read"], mp["R_read_peeq"]), EXACT, "restarted run vs continuous run")
    check("initial_solution", max(mp["S_solution"], mp["S_solution_peeq"]), EXACT,
          "TYPE=SOLUTION start vs continuous run (stress, PEEQ)")
    check("initial_plastic_strain", mp["P_plastic"], EXACT, "TYPE=PLASTIC STRAIN start vs continuous run (stress)")
    check("temperature", mp["T_temp"], TOL, "E(T) and expansion vs reference")
    check("explicit", max(mp["X_explicit"], mp["X_explicit_peeq"]), TOL, "explicit step ends vs reference (stress, PEEQ)")
    if stock:
        ms = measures(run_binary(root, "stock", stock))
        for name, key in (("R_full", "R_full"), ("initial_solution", "S_solution"),
                          ("initial_plastic_strain", "P_plastic"), ("temperature", "T_temp"),
                          ("explicit", "X_explicit_peeq")):
            v = ms[key]
            out.append(Outcome(f"state/{name}", "ctrl" if np.isfinite(v) and v > 1e-3 else "noctrl",
                               f"stock: {v:.2e} (must exceed 1e-3)"))
    return out
