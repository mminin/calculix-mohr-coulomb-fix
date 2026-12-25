"""Two strain-linked CPE8 specimens expose a divergent full Newton correction.

Admissible associated and non-associated load/unload paths exist. The candidate
must complete them without changing stress/history or native convergence criteria. The
installed 0019 solver is a negative control. This is a development acceptance.
python3 benchmarks/newton_damping.py WORK patched=CANDIDATE [before=THROUGH_0019]
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

import numpy as np

from common import FAILING, Outcome, nonconvergence, run_ccx, stage
from cutoff_reference import CutoffReference
from newton_history import numeric_rows
from riks import nodal_output

RATIO = .2807956061
MATERIALS = [dict(E=1000., nu=.25, phi=67.2773, psi=15., c=1.),
             dict(E=94., nu=.25, phi=63., psi=15., c=.1)]
PRESTRESS = np.array([[-.8686, -.7062, -.6900, .0930, 0., 0.],
                     [-.0474, -.0954, -.0783, .0181, 0., 0.]])
ROOT = np.array([.00575, -.00264])
ASSOCIATED_PRESTRESS = np.array([[-.6225,-.0281,-.6300,-.1097,0.,0.],
                                [-.0272,-.0240,-.0509,.0208,0.,0.]])
ASSOCIATED_ROOT = np.array([.000770,.000546])
XY = np.array([(0,0),(1,0),(1,1),(0,1),(.5,0),(1,.5),(.5,1),(0,.5)])
MAP = np.zeros((2,6,2))
MAP[0,0,0] = MAP[0,1,1] = 1.
MAP[1,0] = [.75,.25]
MAP[1,1] = [.25,.75]
MAP[1,3] = [np.sqrt(3)/2,-np.sqrt(3)/2]


@contextmanager
def environment(enabled):
    keys = ("CCX_MC_TCUT", "CCX_MC_TCUT_RATIO", "CCX_MC_SOFT_TANGENT", "CCX_MC_LINE_SEARCH")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ["CCX_MC_TCUT_RATIO"] = str(RATIO)
        os.environ["CCX_MC_LINE_SEARCH"] = "1" if enabled else "0"
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def specification(associated):
    materials = [dict(material, psi=material["phi"]) if associated else material
                 for material in MATERIALS]
    return (materials, ASSOCIATED_PRESTRESS if associated else PRESTRESS,
            ASSOCIATED_ROOT if associated else ROOT)


def references(scale, associated=False):
    materials, _, _ = specification(associated)
    return [CutoffReference(**{key: value*scale if key in ("E", "c") else value
                              for key, value in material.items()}, ratio=RATIO)
            for material in materials]


def strain(reference, element, q, scale, associated=False):
    _, prestress, _ = specification(associated)
    value = MAP[element]@q
    value[3:] *= .5  # engineering shear map -> native tensor strain
    return np.linalg.solve(reference.material.D6(), prestress[element]*scale)+value


def coefficients(element, x, y, dof):
    return (MAP[element,0]*x+.5*MAP[element,3]*y if dof == 1 else
            .5*MAP[element,3]*x+MAP[element,1]*y)


def fixture(scale=1., associated=False):
    materials, prestress, root = specification(associated)
    reference = references(scale, associated)
    initial_force = np.einsum("eki,ek->i", MAP, prestress*scale)
    load = np.zeros(2)
    for element, ref in enumerate(reference):
        stress, _, _ = ref.update(strain(ref, element, root, scale, associated))
        load += MAP[element].T@stress
    forces = np.array([initial_force, load, initial_force])
    lines = ["*NODE,NSET=NALL"]
    for element in range(2):
        lines += [f"{8*element+i+1},{x+2*element},{y},0." for i,(x,y) in enumerate(XY)]
    for element in range(2):
        lines += [f"*ELEMENT,TYPE=CPE8,ELSET=E{element+1}",
                  str(element+1)+","+",".join(str(8*element+i) for i in range(1,9))]
    lines += ["*ELSET,ELSET=EALL", "1,2"]
    for element, m in enumerate(materials):
        lines += [f"*MATERIAL,NAME=M{element+1}", "*ELASTIC", f"{m['E']*scale},{m['nu']}",
                  "*MOHR COULOMB", f"{m['phi']},{m['psi']}", "*MOHR COULOMB HARDENING",
                  f"{m['c']*scale},0.", f"*SOLID SECTION,ELSET=E{element+1},MATERIAL=M{element+1}", "1."]
    lines += ["*BOUNDARY"]
    equations = []
    for element in range(2):
        for i,(x,y) in enumerate(XY):
            node = 8*element+i+1
            for dof in (1,2):
                if (node,dof) in ((2,1),(4,2)):
                    continue
                terms = [(node,dof,1.)]+[(n,d,-float(c)) for n,d,c in
                        zip((2,4),(1,2),coefficients(element,x,y,dof)) if c != 0.]
                if len(terms) == 1:
                    lines.append(f"{node},{dof},{dof},0.")
                else:
                    equations += [str(len(terms)), ",".join(f"{n},{d},{c:.17g}" for n,d,c in terms)]
    lines += ["*EQUATION"]+equations+["*INITIAL CONDITIONS,TYPE=STRESS"]
    lines += [f"{element+1},{point},"+",".join(f"{v*scale:.17g}" for v in stress)
              for element,stress in enumerate(prestress) for point in range(1,28)]
    for force in forces:
        lines += ["*STEP,INC=100", "*STATIC,DIRECT", "1.,1.", "*CLOAD",
                  f"2,1,{force[0]:.17g}", f"4,2,{force[1]:.17g}", "*NODE PRINT,NSET=NALL", "U",
                  "*EL PRINT,ELSET=EALL", "S,PEEQ", "*NODE FILE,NSET=NALL", "U", "*END STEP"]
    return lines, forces


def fields(directory, count):
    records = {"S": [], "P": []}
    times = {"S": [], "P": []}
    mode = None
    for line in Path(directory, "job.dat").read_text().splitlines():
        name = "S" if "stresses (elem" in line else "P" if "equivalent plastic strain" in line else None
        if name:
            mode = name
            records[name].append({})
            times[name].append(float(line.split()[-1]))
            continue
        row = line.split()
        if mode and len(row) == (8 if mode == "S" else 3) and row[0].isdigit() and row[1].isdigit():
            key = (int(row[0]), int(row[1]))
            if key in records[mode][-1]:
                raise ValueError("duplicate integration-point record")
            records[mode][-1][key] = list(map(float, row[2:]))
    expected = [(element, point) for element in (1,2) for point in range(1,28)]
    values = []
    for name in ("S", "P"):
        if times[name] != list(range(1,count+1)) or any(set(frame) != set(expected) for frame in records[name]):
            raise ValueError("incomplete material history")
        value = np.array([[frame[key] for key in expected] for frame in records[name]])
        if not np.isfinite(value).all():
            raise ValueError("nonfinite material history")
        values.append(value.reshape(count,2,27,-1))
    return values[0], values[1][:,:,:,0]


def measure(directory, scale, forces, complete, associated=False):
    materials, _, root = specification(associated)
    count = 3 if complete else 1
    rows = numeric_rows(Path(directory,"job.sta"), 7)
    if [(int(row[0]),int(row[1])) for row in rows] != [(i,1) for i in range(1,count+1)]:
        raise ValueError("incomplete accepted-state history")
    stress, peeq = fields(directory, count)
    displacement = np.stack([nodal_output(directory,node) for node in range(1,17)], axis=1)
    if displacement.shape != (count,16,3) or not np.isfinite(displacement).all():
        raise ValueError("incomplete displacement history")
    q = displacement[:,[1,3],[0,1]]
    if np.max(abs(q[0])) > 1e-10 or np.max(abs(displacement[:,:,2])) > 1e-10:
        raise ValueError("unbalanced startup or nonplanar displacement")
    for element in range(2):
        for local,(x,y) in enumerate(XY):
            for dof in (1,2):
                expected = q@coefficients(element,x,y,dof)
                if np.max(abs(displacement[:,8*element+local,dof-1]-expected)) > 1e-8:
                    raise ValueError("affine MPC displacement does not match controls")
    ds = dp = df = 0.
    reference = references(scale, associated)
    states = np.zeros((2,7))
    for frame in range(count):
        force = np.zeros(2)
        for element, ref in enumerate(reference):
            rs, states[element], _ = ref.update(strain(ref,element,q[frame],scale,associated),states[element])
            ds = max(ds,float(np.max(abs(stress[frame,element]-rs))/(scale*materials[element]["c"])))
            dp = max(dp,float(np.max(abs(peeq[frame,element]-states[element,0]))))
            force += MAP[element].T@np.mean(stress[frame,element],axis=0)
        df = max(df,float(np.max(abs(force-forces[frame]))/scale))
    if ds > 5e-6 or dp > 1e-8 or df > 5e-5 or (np.diff(peeq,axis=0) < -1e-10).any():
        raise ValueError(f"stress/c {ds:g}, PEEQ {dp:g}, force/c {df:g}")
    if complete and (max(abs(q[1]-root)) > 3e-6 or "MC residual line search" not in Path(directory,"ccx.log").read_text()):
        raise ValueError("wrong equilibrium branch or no backtracking exercised")
    return f"all 54 points in {count} accepted states; stress/c {ds:.3g}, PEEQ {dp:.3g}, force/c {df:.3g}"


def run(root, patched, stock=None, *, before=None):
    out = []
    for associated, scale in ((False,1.),(False,1e6),(True,1.)):
        lines, forces = fixture(scale, associated)
        binaries = [("patched",patched,True)]
        if scale == 1.:
            binaries += [("disabled",patched,False)]+([("before",before,True)] if before else [])
        for tag,binary,enabled in binaries:
            case = ("associated" if associated else "nonassociated")+f"_units{scale:g}"
            name = case+"/"+tag
            try:
                directory = stage(root,case,tag,lines)
                with environment(enabled):
                    rc = run_ccx(binary,directory,timeout=120)
                complete = tag == "patched"
                if complete and rc != 0:
                    raise ValueError(f"solver did not complete: exit {rc}")
                singular = rc == 255 and "matrix found to be singular" in Path(directory,"spooles.out").read_text()
                if not complete and not (nonconvergence(directory,rc) or singular):
                    raise ValueError(f"negative control did not reproduce Newton divergence: exit {rc}")
                detail = measure(directory,scale,forces,complete,associated)
                out.append(Outcome("newton_damping/"+name,"pass" if complete else "ctrl",detail+f"; see {directory}"))
            except (OSError,ValueError,AssertionError,IndexError,KeyError) as error:
                out.append(Outcome("newton_damping/"+name,"fail",str(error)))
    return out


if __name__ == "__main__":
    args = dict(arg.split("=",1) for arg in sys.argv[2:])
    results = run(sys.argv[1],args["patched"],before=args.get("before"))
    for row in results:
        print(f"{row.status:7s} {row.check} {row.detail}",flush=True)
    raise SystemExit(any(row.status in FAILING for row in results))
