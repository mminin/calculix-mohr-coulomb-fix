"""Issue 007: replay recorded intact-rock paths, with the release law (no cut-off).

One homogeneous C3D8 per path. Strain control isolates the return; mixed
control solves for xx/yy strain under the reference xx/yy stresses while
prescribing the other four strain components. Associated flow is a comparison
on the same strain path. Iterations are measured, never assumed to be failures.
These reduced problems do not reproduce or clear the full excavation failure.
"""
import json
import os

import numpy as np

from common import MohrCoulomb, Outcome, drive, read_dat, run_ccx, stage

DATA = os.path.join(os.path.dirname(__file__), "data", "issue007-rock-paths.json")
NODES = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
         (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def load_paths(filename=DATA):
    with open(filename) as f:
        data = json.load(f)
    if data["schema"] != 1 or not data["paths"]:
        raise ValueError("expected a nonempty version-1 path recording")
    names = set()
    for path in data["paths"]:
        name = path["name"]
        strain = np.asarray(path["strain"], dtype=float)
        times = np.asarray(path["recorded_times"], dtype=float)
        if (name in names or not name or name in (".", "..") or os.path.basename(name) != name
                or len(strain) < 2 or strain.shape != (len(strain), 6) or not np.isfinite(strain).all()
                or times.shape != (len(strain),) or not np.isfinite(times).all() or not (np.diff(times) > 0).all()):
            raise ValueError(f"invalid or duplicate recorded path: {name!r}")
        names.add(name)
    return data["material"], data["paths"]


def reference(material, path, associated=False):
    m = dict(material)
    if associated:
        m["psi"] = m["phi"]
    mat = MohrCoulomb(m["E"], m["nu"], m["phi"], m["psi"], m["c"])
    result = drive(mat, np.asarray(path["strain"]), peeq_rule="multipliers")
    if len(result) != len(path["strain"]) or any(s is None for s, _, _ in result):
        raise ValueError(f"no admissible reference return for {path['name']}")
    return np.array([s for s, _, _ in result]), np.array([p for _, p, _ in result])


def deck(material, path, stresses, mixed=False, associated=False, *, dynamic=False):
    m = dict(material)
    if associated:
        m["psi"] = m["phi"]
    lines = ["*NODE,NSET=Nall"] + [f"{i},{x},{y},{z}" for i, (x, y, z) in enumerate(NODES, 1)]
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=Eall", "1,1,2,3,4,5,6,7,8", "*MATERIAL,NAME=MC", "*ELASTIC",
              f"{m['E']},{m['nu']}", "*MOHR COULOMB", f"{m['phi']},{m['psi']}",
              "*MOHR COULOMB HARDENING", f"{m['c']},0.", "*SOLID SECTION,ELSET=Eall,MATERIAL=MC",
              "*EQUATION"]
    if dynamic:
        index = lines.index("*SOLID SECTION,ELSET=Eall,MATERIAL=MC")
        lines[index:index] = ["*DENSITY", "1."]
    # Affine displacements: nodes 2, 4 and 5 carry the three columns of grad(u).
    for dependent, terms in ((3, (2, 4)), (6, (2, 5)), (8, (4, 5)), (7, (2, 4, 5))):
        for dof in (1, 2, 3):
            lines += [str(1 + len(terms)), f"{dependent},{dof},1.," +
                      ",".join(f"{node},{dof},-1." for node in terms)]
    lines += ["*BOUNDARY", "1,1,3,0.", "2,2,3,0.", "4,3,3,0."]
    for strain, stress in zip(path["strain"], stresses):
        lines += ["*STEP,INC=100", "*DYNAMIC,DIRECT" if dynamic else "*STATIC,DIRECT", "1.,1.", "*BOUNDARY",
                  f"4,1,1,{2 * strain[3]:.12e}", f"5,1,1,{2 * strain[4]:.12e}",
                  f"5,2,2,{2 * strain[5]:.12e}", f"5,3,3,{strain[2]:.12e}"]
        if mixed:
            lines += ["*CLOAD", f"2,1,{stress[0]:.12e}", f"4,2,{stress[1]:.12e}"]
        else:
            lines += [f"2,1,1,{strain[0]:.12e}", f"4,2,2,{strain[1]:.12e}"]
        lines += ["*EL PRINT,ELSET=Eall", "S,PEEQ", "*END STEP"]
    return dynamic_ramps(lines) if dynamic else lines


def dynamic_ramps(lines):
    """Continuous step-time ramps: dynamic default loads jump at step start.

    Each prescribed displacement/force gets its own amplitude, starting at
    the preceding endpoint. This avoids an unbalanced initial acceleration
    and preserves the intended quasistatic path in the light dynamic cube.
    """
    output, amplitudes, previous = [], [], {}
    active, mode = False, None
    for line in lines:
        if line.startswith("*STEP"):
            active = True
        elif line.startswith("*END STEP"):
            active = False
        if active and line in ("*BOUNDARY", "*CLOAD"):
            mode = line
            continue
        if line.startswith("*"):
            mode = None
        if active and mode:
            fields = line.split(",")
            key = (mode, int(fields[0]), int(fields[1]))
            value = float(fields[-1])
            name = f"RAMP{len(amplitudes)//2}"
            amplitudes += [f"*AMPLITUDE,NAME={name}", f"0.,{previous.get(key, 0.):.12e},1.,{value:.12e}"]
            previous[key] = value
            output += [f"{mode},AMPLITUDE={name}", ",".join(fields[:-1]+["1."])]
        else:
            output.append(line)
    first_step = next(i for i, line in enumerate(output) if line.startswith("*STEP"))
    output[first_step:first_step] = amplitudes
    return output


def measure(root, case, tag, binary, lines, stresses, peeq, mixed=False):
    d = stage(root, case, tag, lines)
    rc = run_ccx(binary, d, timeout=60)
    dat, sta = os.path.join(d, "job.dat"), os.path.join(d, "job.sta")
    s, p = read_dat(dat) if os.path.exists(dat) else (np.zeros((0, 6)), np.zeros(0))
    iterations, steps = [], []
    if os.path.exists(sta):
        with open(sta) as f:
            for line in f:
                row = line.split()
                if len(row) == 7 and row[0].isdigit() and row[2].isdigit():
                    steps.append((int(row[0]), int(row[1])))
                    iterations.append(int(row[3]))
    valid = (rc == 0 and s.shape == stresses.shape and p.shape == peeq.shape
             and np.isfinite(s).all() and np.isfinite(p).all()
             and steps == [(i, 1) for i in range(1, len(stresses) + 1)] and min(iterations, default=0) > 0)
    if not valid:
        return np.inf, np.inf, f"exit {rc}, {len(s)}/{len(stresses)} stress records (see {d})"
    ds = np.abs(s - stresses).max() / np.abs(stresses).max()
    # In mixed control the solver accepts finite equilibrium errors, which can
    # be large relative to the first tiny plastic increment. Use the history's
    # PEEQ scale there; strain control checks relative error at every record.
    scale = max(np.abs(peeq).max(), 1e-12) if mixed else np.maximum(np.abs(peeq), 1e-12)
    dp = (np.abs(p - peeq) / scale).max()
    return ds, dp, (f"stress {ds:.2e}, PEEQ {dp:.2e}; "
                    f"Newton iterations total {sum(iterations)}, max {max(iterations)}")


def run(root, patched, stock=None):
    material, paths = load_paths()
    outcomes = []
    for path in paths:
        for mode in ("strain", "mixed", "associated"):
            associated, mixed = mode == "associated", mode != "strain"
            s, p = reference(material, path, associated)
            lines = deck(material, path, s, mixed, associated)
            case = f"{path['name']}_{mode}"
            ds, dp, detail = measure(root, case, "patched", patched, lines, s, p, mixed)
            tolerance = 5e-3 if mixed else 1e-5  # mixed control uses the solver's default equilibrium tolerances
            good = ds <= tolerance and dp <= tolerance
            outcomes.append(Outcome(f"edge/{case}", "pass" if good else "fail", detail + f" (limit {tolerance:g})"))
            if stock and mode == "strain":
                ds, dp, detail = measure(root, case, "stock", stock, lines, s, p)
                shows = np.isfinite(ds) and np.isfinite(dp) and (ds > 1e-3 or dp > 1e-2)
                outcomes.append(Outcome(f"edge/{case}", "ctrl" if shows else "noctrl", "stock: " + detail))
    return outcomes
