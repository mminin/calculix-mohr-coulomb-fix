#!/usr/bin/env python3
"""Validation of the relaxation prototype (issue 023, stage 1).

usage: validate.py elastic|tunnel|cycle LIBRARY CCX WORKDIR [--nr 60] [--psi 30]

elastic: CPE8 and CPE4 plates (clamped edge, gravity and a tip load; linear elastic and Mohr-Coulomb with
         unreachable cohesion) against implicit CalculiX on the same deck.
tunnel:  circular opening (benchmarks/tunnel.py deck) against Salencon's closed form.
cycle:   the same opening excavated and then reloaded to the in-situ pressure, against implicit CalculiX
         at the end of both steps (stress and displacement everywhere).
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "benchmarks"))
import relax  # noqa: E402


def plate(etype, material):
    nx, ny, Lx, Ly = 20, 4, 10.0, 2.0
    nodes, nid = {}, {}
    step = 2 if etype == "CPE8" else 1
    for i in range(step * nx + 1):
        for j in range(step * ny + 1):
            if etype == "CPE8" and i % 2 and j % 2:
                continue
            nid[i, j] = len(nid) + 1
            nodes[nid[i, j]] = (Lx * i / (step * nx), Ly * j / (step * ny))
    conn = []
    for a in range(nx):
        for b in range(ny):
            i, j = step * a, step * b
            if etype == "CPE8":
                conn.append([nid[i, j], nid[i + 2, j], nid[i + 2, j + 2], nid[i, j + 2],
                             nid[i + 1, j], nid[i + 2, j + 1], nid[i + 1, j + 2], nid[i, j + 1]])
            else:
                conn.append([nid[i, j], nid[i + 1, j], nid[i + 1, j + 1], nid[i, j + 1]])
    left = [n for (i, j), n in nid.items() if i == 0]
    tip = nid[step * nx, step * ny]
    L = ["*NODE, NSET=Nall"] + [f"{n}, {x:.12e}, {y:.12e}" for n, (x, y) in sorted(nodes.items())]
    L += [f"*ELEMENT, TYPE={etype}, ELSET=Eall"] + [f"{e + 1}, " + ", ".join(map(str, c)) for e, c in enumerate(conn)]
    L += ["*NSET, NSET=Left"] + [f"{n}," for n in left] + [f"*NSET, NSET=Tip", f"{tip},"]
    L += ["*MATERIAL, NAME=M", "*ELASTIC", "30e9, 0.25", "*DENSITY", "3000."]
    if material == "mc":
        L += ["*MOHR COULOMB", "40., 10.", "*MOHR COULOMB HARDENING", "1e12, 0."]
    L += ["*SOLID SECTION, ELSET=Eall, MATERIAL=M", "1.", "*BOUNDARY", "Left, 1, 2, 0.",
          "*STEP", "*STATIC", "1., 1.", "*DLOAD", "Eall, GRAV, 9.81, 0., -1., 0.", "*CLOAD", f"{tip}, 2, -1e6",
          f"{tip}, 1, 2e5", "*NODE PRINT, NSET=Nall", "U", "*END STEP"]
    return L, tip


def read_dat_u(path):
    """Last displacement block of a .dat file: node -> (ux, uy)."""
    out, block = {}, None
    for line in open(path):
        if "displacements" in line:
            block = {}
            out = block
            continue
        p = line.split()
        if block is not None and len(p) == 4:
            try:
                block[int(p[0])] = (float(p[1]), float(p[2]))
            except ValueError:
                block = None
    return out


def ccx(binary, workdir, deck_lines, env=None):
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "job.inp").write_text("\n".join(deck_lines) + "\n")
    e = dict(os.environ, OMP_NUM_THREADS="4", **(env or {}))
    r = subprocess.run([binary, "-i", "job"], cwd=workdir, env=e, capture_output=True, text=True, timeout=7200)
    return r.returncode


def elastic(library, binary, work):
    rows = []
    for etype in ("CPE8", "CPE4"):
        for material in ("elastic", "mc"):
            d = Path(work) / f"plate_{etype}_{material}"
            lines, tip = plate(etype, material)
            rc = ccx(binary, d, lines)
            ref = read_dat_u(d / "job.dat")
            model, summary = relax.run(d / "job.inp", library, increments=1, tol=1e-8, maxsteps=400000, log=lambda *_: None)
            u = model.u.reshape(-1, 2)
            refu = np.array([ref[n] for n in model.node_ids])
            err = np.abs(u - refu).max() / np.abs(refu).max()
            last = summary["increments"][-1]
            rows.append({"case": f"{etype}/{material}", "ccx_exit": rc, "relax_steps": last["relax_steps"],
                         "converged": last["converged"], "max_u": float(np.abs(refu).max()),
                         "rel_error": float(err), "passed": bool(rc == 0 and last["converged"] and err < 1e-5)})
    return rows


def tunnel_errors(model, psi):
    import tunnel
    A = tunnel.analytic(psi)
    pts = np.einsum("qa,eak->eqk", model.Nq, model.xy[model.conn]).reshape(-1, 2)
    s = model.stress.reshape(-1, 6)
    r = np.hypot(pts[:, 0], pts[:, 1])
    th = np.arctan2(pts[:, 1], pts[:, 0])
    c, sn = np.cos(th), np.sin(th)
    srr = c * c * s[:, 0] + sn * sn * s[:, 1] + 2 * c * sn * s[:, 3]
    stt = sn * sn * s[:, 0] + c * c * s[:, 1] - 2 * c * sn * s[:, 3]
    ar, at = A["stress"](r)
    m = r < 10.0
    peeq = model.state[:, :, 0].ravel()
    R = r[peeq > 1e-7].max() if (peeq > 1e-7).any() else tunnel.RI
    i = model.node_index[min(model.node_index, key=lambda n: np.hypot(*(np.array(model.deck.nodes[n]) - (tunnel.RI, 0))))]
    uw = model.u[2 * i]
    return {"R": float(abs(R - A["R"]) / A["R"]), "R_relax": float(R), "R_exact": float(A["R"]),
            "sr": float(np.abs(-srr[m] - ar[m]).max() / tunnel.P0), "st": float(np.abs(-stt[m] - at[m]).max() / tunnel.P0),
            "u": float(abs(uw - A["u_wall"]) / abs(A["u_wall"])), "u_relax": float(uw), "u_exact": float(A["u_wall"])}


def tunnel_case(library, work, psi, nr, increments):
    import tunnel
    d = Path(work) / f"tunnel_psi{psi}_nr{nr}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "job.inp").write_text("\n".join(tunnel.deck(psi, nr=nr)) + "\n")
    model, summary = relax.run(d / "job.inp", library, increments=increments, out=d / "relax", log=lambda *_: None)
    e = tunnel_errors(model, psi)
    e.update({"psi": psi, "nr": nr, "completed": summary["completed"], "wall_s": summary["wall_seconds"],
              "steps": sum(r["relax_steps"] for r in summary["increments"])})
    # the implicit benchmark limits (plastic radius 0.5 %, wall displacement 0.5 %, s_r 1e-2 p0, s_t 2e-2 p0)
    e["passed"] = bool(e["completed"] and e["R"] <= 2e-2 and e["u"] <= 5e-3 and e["sr"] <= 1e-2 and e["st"] <= 2e-2)
    return e


def cycle_deck(psi, nr):
    import tunnel
    L = tunnel.deck(psi, nr=nr)
    end = L.index("*END STEP")
    L = L[:end] + ["*NODE PRINT, NSET=Nall", "U", "*EL PRINT, ELSET=Eall", "S, PEEQ", "*END STEP"]
    i = L.index("*AMPLITUDE, NAME=HOLD")
    L[i:i] = ["*AMPLITUDE, NAME=RELOAD", f"0., {tunnel.PI / tunnel.P0}, 1., 1."]
    inner = [l for l in L[L.index("*DLOAD, AMPLITUDE=UNLOAD") + 1:] if l.startswith(tuple("0123456789"))]
    inner = [l for l in inner if ", P4," in l]
    L += ["*STEP, INC=1000", "*STATIC", "0.02, 1., 1e-6, 0.05", "*DLOAD, AMPLITUDE=RELOAD"] + inner
    L += ["*NODE PRINT, NSET=Nall", "U", "*EL PRINT, ELSET=Eall", "S, PEEQ", "*END STEP"]
    return L


def read_dat_blocks(path):
    """All displacement and stress blocks in order: list of (kind, time, dict)."""
    blocks, cur = [], None
    for line in open(path):
        if line.strip().startswith(("displacements", "stresses", "equivalent plastic strain")):
            kind = line.split()[0]
            cur = {}
            blocks.append((kind, float(line.split()[-1]), cur))
            continue
        p = line.split()
        if cur is None or not p:
            continue
        try:
            nums = [float(x) for x in p]
        except ValueError:
            cur = None
            continue
        if len(p) == 4 and blocks[-1][0] == "displacements":
            cur[int(nums[0])] = nums[1:3]
        elif len(p) == 8 and blocks[-1][0] == "stresses":
            cur[int(nums[0]), int(nums[1])] = nums[2:8]
        elif len(p) == 3 and blocks[-1][0] == "equivalent":
            cur[int(nums[0]), int(nums[1])] = nums[2]
    return blocks


def cycle(library, binary, work, psi, nr, increments):
    d = Path(work) / f"cycle_psi{psi}_nr{nr}"
    rc = ccx(binary, d, cycle_deck(psi, nr))
    blocks = read_dat_blocks(d / "job.dat")
    # the .dat prints every increment: keep the blocks at the end of step 1 (total time 1) and step 2 (time 2)
    def at(kind, t):
        return next(b for b in blocks if b[0] == kind and abs(b[1] - t) < 1e-9)
    disp = [at("displacements", t) for t in (1.0, 2.0)]
    stre = [at("stresses", t) for t in (1.0, 2.0)]
    out = {"ccx_exit": rc, "steps": []}
    # relax step by step, comparing after each step against the implicit result at the step end
    snapshots = []
    # backward Euler per increment: the same discrete equations as the implicit reference
    model, summary = relax.run(d / "job.inp", library, increments=increments, out=d / "relax", log=lambda *_: None,
                               snapshot=snapshots, commit=False)
    for k, (u, stress) in enumerate(snapshots):
        ref_u = np.array([disp[k][2][n] for n in model.node_ids])
        ref_s = np.array([[stre[k][2][(e, q + 1)] for q in range(model.nq)] for e in model.element_ids])
        eu = np.abs(u.reshape(-1, 2) - ref_u).max() / np.abs(ref_u).max()
        es = np.abs(stress[:, :, :4] - ref_s[:, :, :4]).max() / 10.0
        out["steps"].append({"step": k + 1, "u_rel_error": float(eu), "stress_error_over_p0": float(es),
                             "max_u": float(np.abs(ref_u).max())})
    out["completed"] = summary["completed"]
    out["passed"] = bool(rc == 0 and summary["completed"] and all(s["u_rel_error"] < 1e-2 and s["stress_error_over_p0"] < 2e-2
                                                                   for s in out["steps"]))
    return out


# ---- stage 2: the same checks through CalculiX's *STATIC,RELAXATION procedure

def relaxed(lines, ratio=None):
    extra = f", RATIO={ratio}" if ratio else ""
    return [f"*STATIC, RELAXATION{extra}" if l.strip().upper() == "*STATIC" else l for l in lines]


def ccx_elastic(relax_binary, binary, work):
    rows = []
    for etype in ("CPE8", "CPE4"):
        for material in ("elastic", "mc"):
            lines, _ = plate(etype, material)
            d0, d1 = Path(work) / f"ccx_plate_{etype}_{material}_newton", Path(work) / f"ccx_plate_{etype}_{material}_relax"
            rc0 = ccx(binary, d0, lines)
            rc1 = ccx(relax_binary, d1, relaxed(lines, 1e-9))
            a, b = read_dat_u(d0 / "job.dat"), read_dat_u(d1 / "job.dat")
            ref = np.array([a[n] for n in sorted(a)])
            got = np.array([b[n] for n in sorted(a)])
            err = float(np.abs(got - ref).max() / np.abs(ref).max())
            rows.append({"case": f"{etype}/{material}", "newton_exit": rc0, "relax_exit": rc1, "rel_error": err,
                         "passed": bool(rc0 == 0 and rc1 == 0 and err < 1e-5)})
    return rows


def ccx_tunnel(relax_binary, work, psi, nr):
    import tunnel
    d = Path(work) / f"ccx_tunnel_psi{psi}_nr{nr}"
    rc = ccx(relax_binary, d, relaxed(tunnel.deck(psi, nr=nr)))
    out = {"psi": psi, "nr": nr, "exit": rc}
    if rc == 0:
        out.update(tunnel.closed_form_errors(str(d / "job.frd"), psi))
    out["passed"] = bool(rc == 0 and out["R"] <= 2e-2 and out["u"] <= 5e-3 and out["sr"] <= 1e-2 and out["st"] <= 2e-2)
    return out


def ccx_cycle(relax_binary, binary, work, psi, nr):
    lines = cycle_deck(psi, nr)
    d0, d1 = Path(work) / f"ccx_cycle_psi{psi}_nr{nr}_newton", Path(work) / f"ccx_cycle_psi{psi}_nr{nr}_relax"
    rc0, rc1 = ccx(binary, d0, lines), ccx(relax_binary, d1, relaxed(lines))
    out = {"newton_exit": rc0, "relax_exit": rc1, "steps": []}
    if rc0 == 0 and rc1 == 0:
        A, B = read_dat_blocks(d0 / "job.dat"), read_dat_blocks(d1 / "job.dat")
        for kind in ("displacements", "stresses"):
            for k, t in enumerate((1.0, 2.0)):       # compare at the step ends (increments differ)
                a = next(blk for blk in A if blk[0] == kind and abs(blk[1] - t) < 1e-9)[2]
                b = next(blk for blk in B if blk[0] == kind and abs(blk[1] - t) < 1e-9)[2]
                keys = sorted(a)
                x = np.array([a[q] for q in keys])
                y = np.array([b[q] for q in keys])
                scale = np.abs(x).max() if kind == "displacements" else 10.0
                out["steps"].append({"kind": kind, "step": k + 1, "error": float(np.abs(x - y).max() / scale)})
    out["passed"] = bool(rc0 == 0 and rc1 == 0 and out["steps"] and
                         all(s["error"] < (1e-2 if s["kind"] == "displacements" else 2e-2) for s in out["steps"]))
    return out


if __name__ == "__main__":
    what, library, binary, work = sys.argv[1:5]
    opts = dict(zip(sys.argv[5::2], sys.argv[6::2]))
    nr, psi, inc = int(opts.get("--nr", 60)), float(opts.get("--psi", 30)), int(opts.get("--increments", 20))
    psi = int(psi) if psi == int(psi) else psi
    if what == "elastic":
        res = elastic(library, binary, work)
    elif what == "tunnel":
        res = tunnel_case(library, work, psi, nr, inc)
    elif what == "cycle":
        res = cycle(library, binary, work, psi, nr, inc)
    elif what == "ccx-elastic":          # LIBRARY is the relaxation-patched ccx here
        res = ccx_elastic(library, binary, work)
    elif what == "ccx-tunnel":
        res = ccx_tunnel(library, work, psi, nr)
    elif what == "ccx-cycle":
        res = ccx_cycle(library, binary, work, psi, nr)
    else:
        raise SystemExit(f"unknown check {what}")
    print(json.dumps(res, indent=1))
