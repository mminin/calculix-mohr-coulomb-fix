"""Follow exact zero-tangent plateaus without changing the constitutive law.

python3 benchmarks/riks_plateau.py WORK patched=CCX [before=PRE_BORDERED_CCX]
Old spring/M-C controls must stop at a singular tangent after correct accepted
states. A candidate solver must complete the prescribed arc at constant load.
This is a standalone development acceptance; installed patch 0018 is the
negative control, not a solver expected to pass these plateau cases.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage
from mc_reference import MohrCoulomb
import riks


@contextmanager
def cutoff(ratio):
    keys = ("CCX_MC_TCUT","CCX_MC_TCUT_RATIO","CCX_MC_SOFT_TANGENT")
    saved = {key:os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key,None)
        if ratio is not None:
            os.environ["CCX_MC_TCUT_RATIO"] = str(ratio)
        yield
    finally:
        for key,value in saved.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key] = value


def spring():
    return ["*NODE,NSET=NALL","1,0.,0.,0.","2,1.,0.,0.",
            "*ELEMENT,TYPE=SPRINGA,ELSET=EALL","1,1,2","*BOUNDARY", "1,1,3,0.","2,2,3,0.",
            "*SPRING,ELSET=EALL,NONLINEAR","","-100.,-.1","0.,0.","1.,.001","1.,.1",
            "*STEP,NLGEOM,INC=1000","*STATIC,RIKS",".0001,.01,1.e-9,.0001,0.",
            *riks.FIELD,"*CLOAD","2,1,1.","*NODE PRINT,NSET=NALL","U",
            "*NODE FILE,NSET=NALL","U","*END STEP"]


def material(kind, psi, rankine=False):
    if kind == "C3D8":
        lines = riks.mc_deck(psi)
        lines.remove(".3,.0035")
        i = lines.index("*STATIC,RIKS")
        lines[i+1] = ".0001,.01,1.e-9,.0001,0."
        return lines
    nodes = [(0.,0.),(1.,0.),(1.,1.),(0.,1.),(.5,0.),(1.,.5),(.5,1.),(0.,.5)]
    lines = ["*NODE,NSET=NALL"]+[f"{i},{x},{y},0." for i,(x,y) in enumerate(nodes,1)]
    lines += ["*ELEMENT,TYPE=CPE8,ELSET=EALL","1,1,2,3,4,5,6,7,8",
              "*MATERIAL,NAME=MC","*ELASTIC","1000.,.25","*MOHR COULOMB",
              f"{67.2773 if rankine else 30.},{psi}","*MOHR COULOMB HARDENING","1.,0.",
              "*SOLID SECTION,ELSET=EALL,MATERIAL=MC","1.","*BOUNDARY","NALL,2,2,0.",
              "1,1,1,0.","4,1,1,0.","8,1,1,0.","*EQUATION"]
    for node,value in ((3,1.),(6,1.),(5,.5),(7,.5)):
        lines += ["2",f"{node},1,1.,2,1,{-value}"]
    return lines+["*STEP,INC=1000","*STATIC,RIKS",".0001,.01,1.e-9,.0001,0.",
                  *riks.FIELD,"*CLOAD","2,1,1.","*NODE PRINT,NSET=NALL","U",
                  "*EL PRINT,ELSET=EALL","S,PEEQ","*NODE FILE,NSET=NALL","U","*END STEP"]


def reference(displacements, psi, rankine=False):
    material = MohrCoulomb(1000.,.25,30.,psi,1.)
    stress,peeq = [],[]
    for value in displacements:
        if rankine:
            axial = min(1200*value,.2808)
            stress.append([axial,axial/3,axial/3,0.,0.,0.])
            peeq.append(np.sqrt(2/3)*max(0.,value-.2808/1200))
        else:
            result,_,multiplier = material.update(np.r_[material.Dp[:,0]*value,np.zeros(3)])
            if result is None:
                raise ValueError("independent return has no admissible stress")
            stress.append(result)
            peeq.append(np.sqrt(2*(material.m**2+1)/3)*multiplier)
    return np.array(stress),np.array(peeq)


def fields(directory, history, points):
    records = {"S":[],"P":[]};times = {"S":[],"P":[]};mode = None
    for line in Path(directory,"job.dat").read_text().splitlines():
        name = "S" if "stresses (elem" in line else "P" if "equivalent plastic strain" in line else None
        if name:
            mode = name;records[name].append({});times[name].append(float(line.split()[-1]));continue
        row = line.split()
        if mode and len(row) == (8 if mode == "S" else 3) and row[0].isdigit() and row[1].isdigit():
            key = (int(row[0]),int(row[1]))
            if key in records[mode][-1]:
                raise ValueError("duplicate integration-point record")
            records[mode][-1][key] = list(map(float,row[2:]))
    expected = {(1,i) for i in range(1,points+1)}
    values = []
    for name in ("S","P"):
        if len(times[name]) != len(history) or not np.allclose(times[name],history[:,2],rtol=0.,atol=1e-9):
            raise ValueError("material fields do not match accepted arc states")
        if any(set(frame) != expected for frame in records[name]):
            raise ValueError("incomplete integration-point field")
        value = np.array([[frame[1,i] for i in range(1,points+1)] for frame in records[name]])
        if not np.isfinite(value).all():
            raise ValueError("nonfinite material field")
        values.append(value)
    return values[0],values[1][:,:,0]


def run(root, patched, stock=None, *, before=None):
    outcomes = []
    cases = [("spring",None,False)]+[(kind,psi,False) for kind in ("C3D8","CPE8") for psi in (10.,30.)]+[("CPE8",15.,True)]
    for kind,psi,rankine in cases:
        name = "spring" if kind == "spring" else f"{kind}_psi{int(psi)}"+("_rankine" if rankine else "")
        lines = spring() if kind == "spring" else material(kind,psi,rankine)
        # The exact M-C apex has zero stiffness. A single Rankine plane may
        # leave roundoff stiffness after MPC assembly, so it has no failure control.
        binaries = [("patched",patched)]+([("before",before)] if before and not rankine else [])
        for tag,binary in binaries:
            try:
                directory = stage(root,name,tag,lines)
                with cutoff(.2808 if rankine else None):
                    rc = run_ccx(binary,directory,timeout=120)
                history = riks.history(directory)
                if not len(history) or not np.allclose(history[:,6],history[:,2],rtol=0.,atol=1e-10):
                    raise ValueError("missing or inconsistent one-DOF arc history")
                if kind == "spring":
                    error = float(np.max(abs(history[:,3]-np.minimum(1000*history[:,6],1.))))
                    assert error < 1e-9,f"spring force error {error}"
                    detail = f"{len(history)} accepted states, spring equilibrium error {error:.3g}"
                else:
                    expected_stress,expected_peeq = reference(history[:,6],psi,rankine)
                    stress,peeq = fields(directory,history,8 if kind == "C3D8" else 27)
                    ds = float(np.max(abs(stress-expected_stress[:,None,:])))
                    dp = float(np.max(abs(peeq-expected_peeq[:,None])))
                    force_error = float(np.max(abs(history[:,3]-expected_stress[:,0])))
                    assert ds < 1e-6 and dp < 1e-8 and force_error < 1e-8,f"stress {ds}, PEEQ {dp}, force {force_error}"
                    detail = f"{len(history)} accepted states, all {stress.shape[1]} points; stress/c {ds:.3g}, PEEQ {dp:.3g}"
                if tag == "patched":
                    _,rejected = riks.complete(directory,rc,.01,monitor=2)
                    detail += f", {rejected} rejected attempts"
                    plateau = 1. if kind == "spring" else .2808 if rankine else np.sqrt(3)
                    assert abs(history[-1,3]-plateau) < 1e-8,"wrong plateau load"
                    status = "pass"
                else:
                    assert rc == 255 and history[-1,2] < .01,"old solve did not stop at its singular tangent"
                    assert "matrix found to be singular" in Path(directory,"spooles.out").read_text(),"missing singular-factor diagnostic"
                    status = "ctrl"
                outcomes.append(Outcome("riks_plateau/"+name+"/"+tag,status,detail+f"; see {directory}"))
            except (OSError,ValueError,AssertionError,IndexError,KeyError) as error:
                outcomes.append(Outcome("riks_plateau/"+name+"/"+tag,"fail",str(error)))
    return outcomes


if __name__ == "__main__":
    args = dict(arg.split("=",1) for arg in sys.argv[2:])
    outcomes = run(sys.argv[1],args["patched"],before=args.get("before"))
    for row in outcomes:
        print(f"{row.status:7s} {row.check} {row.detail}",flush=True)
    raise SystemExit(any(row.status in FAILING for row in outcomes))
