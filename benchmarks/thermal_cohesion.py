"""Uniform-temperature cohesion endpoints in C3D20 and expanded CPE8 elements.

python3 benchmarks/thermal_cohesion.py WORK patched=CCX [before=PRE_0018_CCX]
Both binaries must complete; the old control exposes a falsely elastic centre
point. Check load/unload stress and accepted plastic history at all 27 points.
"""
from pathlib import Path
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage
from cutoff_reference import CutoffReference
from rankine import environment
from temperature_projection import NODES


def fixture(kind):
    if kind == "C3D20":
        nodes = (NODES + 1) / 2
        connectivity = ["1,"+",".join(map(str,range(1,16)))+",",
                        ",".join(map(str,range(16,21)))]
    elif kind == "CPE8":
        nodes = (np.array([[-1,-1,0],[1,-1,0],[1,1,0],[-1,1,0],
                           [0,-1,0],[1,0,0],[0,1,0],[-1,0,0]])+1)/2
        nodes[:,2] = 0.
        connectivity = ["1,1,2,3,4,5,6,7,8"]
    else:
        raise ValueError(kind)
    lines = ["*NODE,NSET=Nall"]+[f"{i},{x},{y},{z}" for i,(x,y,z) in enumerate(nodes,1)]
    lines += [f"*ELEMENT,TYPE={kind},ELSET=Eall",*connectivity,
              "*MATERIAL,NAME=MC","*ELASTIC","1000.,.25,0.","1000.,.25,1.",
              "*MOHR COULOMB","30.,10.,0.","30.,10.,1.",
              "*MOHR COULOMB HARDENING","1e12,0.,0.",".1,0.,1.",
              "*SOLID SECTION,ELSET=Eall,MATERIAL=MC",
              "*INITIAL CONDITIONS,TYPE=TEMPERATURE","Nall,0.",
              "*AMPLITUDE,NAME=ONE","0.,1.,1.,1."]
    reference = CutoffReference(E=1000.,nu=.25,phi=30.,psi=10.,c=.1,ratio=.2808)
    state = np.zeros(7)
    stresses, peeq = [], []
    for axial in (.0003,.0001):
        strain = np.array([axial,0.,0.,0.,0.,0.])
        stress,state,_ = reference.update(strain,state)
        stresses.append(stress);peeq.append(state[0])
        lines += ["*STEP,INC=100","*STATIC,DIRECT","1.,1.",
                  "*TEMPERATURE,AMPLITUDE=ONE","Nall,1.","*BOUNDARY"]
        for i,position in enumerate(nodes,1):
            for dof in range(3 if kind == "C3D20" else 2):
                lines.append(f"{i},{dof+1},{dof+1},{position[dof]*strain[dof]:.14e}")
        lines += ["*EL PRINT,ELSET=Eall","S,PEEQ","*END STEP"]
    return lines,np.array(stresses),np.array(peeq)


def errors(directory, expected_stress, expected_peeq):
    frames = {"S":[],"P":[]};times = {"S":[],"P":[]};mode = None
    for line in Path(directory,"job.dat").read_text().splitlines():
        name = "S" if "stresses (elem" in line else "P" if "equivalent plastic strain" in line else None
        if name:
            mode = name;frames[name].append({});times[name].append(float(line.split()[-1]));continue
        row = line.split()
        if mode and len(row) == (8 if mode == "S" else 3) and row[0].isdigit() and row[1].isdigit():
            key = (int(row[0]),int(row[1]))
            if key in frames[mode][-1]:
                raise ValueError("duplicate integration-point record")
            frames[mode][-1][key] = list(map(float,row[2:]))
    expected = {(1,i) for i in range(1,28)}
    for name in ("S","P"):
        if times[name] != [1.,2.] or any(set(f) != expected for f in frames[name]):
            raise ValueError("incomplete load/unload fields")
    stress = np.array([[f[1,i] for i in range(1,28)] for f in frames["S"]])
    peeq = np.array([[f[1,i][0] for i in range(1,28)] for f in frames["P"]])
    if not np.isfinite(stress).all() or not np.isfinite(peeq).all():
        raise ValueError("nonfinite material output")
    return float(np.max(abs(stress-expected_stress[:,None,:]))/.1),float(np.max(abs(peeq-expected_peeq[:,None])))


def run(root, patched, stock=None, *, before=None):
    outcomes = []
    for kind in ("C3D20","CPE8"):
        lines, stress, peeq = fixture(kind)
        for tag, binary in [("patched",patched)]+([("before",before)] if before else []):
            try:
                directory = stage(root,kind,tag,lines)
                with environment(.2808):
                    assert run_ccx(binary,directory,timeout=60) == 0,"solver did not complete"
                ds,dp = errors(directory,stress,peeq)
                if tag == "patched":
                    assert ds < 1e-6 and dp < 1e-9,f"stress/c {ds}, PEEQ {dp}"
                else:
                    assert ds > .1 and dp > 1e-5,"old interpolation did not expose the defect"
                outcomes.append(Outcome("thermal_cohesion/"+kind+"/"+tag,
                                        "pass" if tag == "patched" else "ctrl",
                                        f"two accepted states, all 27 points; stress/c {ds:.3g}, PEEQ {dp:.3g}; see {directory}"))
            except (OSError,ValueError,AssertionError,IndexError,KeyError) as error:
                outcomes.append(Outcome("thermal_cohesion/"+kind+"/"+tag,"fail",str(error)))
    return outcomes


if __name__ == "__main__":
    args = dict(arg.split("=",1) for arg in sys.argv[2:])
    result = run(sys.argv[1],args["patched"],before=args.get("before"))
    for row in result:
        print(f"{row.status:7s} {row.check} {row.detail}",flush=True)
    raise SystemExit(any(row.status in FAILING for row in result))
