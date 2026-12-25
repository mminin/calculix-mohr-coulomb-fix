"""Optional associated Mohr-Coulomb strip-footing limit-load acceptance.

A rough rigid B=1 strip on weightless soil, phi=psi=30, c=1, E=1000, nu=.3.
Refinement retains the width/depth of the half-domain, both 5. CPE8R in CCX
and QUAD8 D_PLAN in code_aster have different integration rules. Their pressure
curves are compared at the same imposed footing displacement; arc controls
need not match. code_aster uses signed DDL_IMPO pilotage to avoid reversing
its single-DOF norm constraint. The CCX solve uses actual cylindrical Riks.

Prandtl/Reissner factors and footing conventions:
https://teaching.eng.cam.ac.uk/system/files/Paper_3D2_2016.pdf
https://docs.software.vt.edu/abaqusv2026/English/SIMACAEBMKRefMap/simabmk-c-granularlimitload.htm

python3 benchmarks/riks_footing.py WORK patched=CCX [refine=2] [aster=1]
"""
import json
import os
import subprocess
import sys

import numpy as np

from common import FAILING, Outcome, fresh, run_ccx, stage, write
from riks import accepted, history, nodal_output

PRANDTL = (3*np.exp(np.pi/np.sqrt(3))-1)*np.sqrt(3)


ASTER_COMMAND = """import json
from code_aster.Commands import *
DEBUT(CODE='OUI',ERREUR=_F(ALARME='EXCEPTION'))
mesh=LIRE_MAILLAGE(FORMAT='ASTER',UNITE=DEFI_FICHIER(ACTION='ASSOCIER',FICHIER='/work/footing.mail',ACCES='OLD'))
model=AFFE_MODELE(MAILLAGE=mesh,AFFE=_F(TOUT='OUI',PHENOMENE='MECANIQUE',MODELISATION='D_PLAN'))
mat=DEFI_MATERIAU(ELAS=_F(E=1000.,NU=.3),MOHR_COULOMB=_F(PHI=30.,ANGDIL=30.,COHESION=1.))
fmat=AFFE_MATERIAU(MAILLAGE=mesh,AFFE=_F(TOUT='OUI',MATER=mat))
fix=AFFE_CHAR_MECA(MODELE=model,DDL_IMPO=(_F(GROUP_NO='FIX_X',DX=0.),_F(GROUP_NO='BOTTOM',DY=0.)),LIAISON_UNIF=_F(GROUP_NO='FOOT',DDL='DY'))
load=AFFE_CHAR_MECA(MODELE=model,FORCE_NODALE=_F(GROUP_NO='ONE',FY=-.5))
times=DEFI_LIST_REEL(DEBUT=0.,INTERVALLE=_F(JUSQU_A=.08,NOMBRE=80))
resu=STAT_NON_LINE(MODELE=model,CHAM_MATER=fmat,EXCIT=(_F(CHARGE=fix),_F(CHARGE=load,TYPE_CHARGE='FIXE_PILO')),COMPORTEMENT=_F(RELATION='MOHR_COULOMB'),INCREMENT=_F(LIST_INST=times),PILOTAGE=_F(TYPE='DDL_IMPO',GROUP_NO='ONE',NOM_CMP='DY',COEF_MULT=-1.),NEWTON=_F(REAC_ITER=1),CONVERGENCE=_F(RESI_GLOB_RELA=1.e-7,ITER_GLOB_MAXI=50))
resu=CALC_CHAMP(reuse=resu,RESULTAT=resu,FORCE='FORC_NODA')
u=POST_RELEVE_T(ACTION=_F(INTITULE='U',GROUP_NO='ONE',RESULTAT=resu,NOM_CHAM='DEPL',NOM_CMP='DY',TOUT_ORDRE='OUI',OPERATION='EXTRACTION'))
f=POST_RELEVE_T(ACTION=_F(INTITULE='F',GROUP_NO='FOOT',RESULTAT=resu,NOM_CHAM='FORC_NODA',NOM_CMP='DY',TOUT_ORDRE='OUI',OPERATION='EXTRACTION'))
out={}
for key,table in (('U',u),('F',f)):
    data=table.EXTR_TABLE().values()
    out[key]={name:[x if isinstance(x,str) else float(x) for x in data[name]] for name in ('NOEUD','INST','DY')}
json.dump(out,open('/work/curve.json','w'))
FIN()
"""


def mesh(refine=1):
    nx=6*refine; outer=20*refine; ny=24*refine
    # Keep the strip B=1, outer width 5 and depth 5 fixed during refinement.
    edgesx=np.r_[np.linspace(0,.5,nx+1),.5+4.5*np.expm1(np.linspace(0,2,outer+1)[1:])/np.expm1(2)]
    edgesy=-5*np.expm1(np.linspace(0,3,ny+1))/np.expm1(3)
    xs=np.empty(2*len(edgesx)-1);xs[::2]=edgesx;xs[1::2]=(edgesx[1:]+edgesx[:-1])/2
    ys=np.empty(2*len(edgesy)-1);ys[::2]=edgesy;ys[1::2]=(edgesy[1:]+edgesy[:-1])/2
    xy={}; ids={}
    for j,y in enumerate(ys):
        for i,x in enumerate(xs):
            if i%2 and j%2: continue
            ids[i,j]=len(ids)+1;xy[len(ids)]=(x,y)
    elements=[]
    for j in range(0,len(ys)-1,2):
        for i in range(0,len(xs)-1,2):
            elements.append([ids[i,j],ids[i,j+2],ids[i+2,j+2],ids[i+2,j],ids[i,j+1],ids[i+1,j+2],ids[i+2,j+1],ids[i+1,j]])
    groups={
      'X0':[n for n,(x,y) in xy.items() if x==0],
      'XEND':[n for n,(x,y) in xy.items() if x==5],
      'BOTTOM':[n for n,(x,y) in xy.items() if y==-5],
      'FOOT':[n for n,(x,y) in xy.items() if y==0 and x<=.5]}
    return xy,elements,groups

def deck(refine=1):
    xy,elements,g=mesh(refine)
    lines=['*NODE,NSET=NALL']+[f'{n},{x:.15g},{y:.15g},0.' for n,(x,y) in xy.items()]
    lines+=['*ELEMENT,TYPE=CPE8R,ELSET=SOIL']+[str(i)+','+','.join(map(str,nodes)) for i,nodes in enumerate(elements,1)]
    for name,nodes in g.items():
        lines += [f'*NSET,NSET={name}']+[str(n) for n in nodes]
    lines += ['*NSET,NSET=MONITOR','1','*MATERIAL,NAME=MC','*ELASTIC','1000.,.3',
              '*MOHR COULOMB','30.,30.','*MOHR COULOMB HARDENING','1.,0.',
              '*SOLID SECTION,ELSET=SOIL,MATERIAL=MC','*BOUNDARY',
              'X0,1,1,0.','XEND,1,1,0.','BOTTOM,1,2,0.','FOOT,1,1,0.','*EQUATION']
    for node in g['FOOT'][1:]: lines += ['2',f'{node},2,1.,1,2,-1.']
    lines += ['*STEP,INC=3000','*STATIC,RIKS','.05,4.,.00000001,.05,0.',
              '*CLOAD','1,2,-.5','*NODE PRINT,NSET=MONITOR','U', '*NODE FILE,NSET=MONITOR','U','*END STEP']
    return lines


def measure(directory, rc, refine):
    H = history(directory)
    if (rc != 0 or len(H) < 40 or abs(H[-1, 2]-4.) > 1e-8
            or not np.array_equal(H[:, 1], np.arange(1, len(H)+1))
            or not (H[:, 0] == 1).all() or not (H[:, 5] == 1).all()
            or not (np.diff(H[:, 2]) > 0.).all() or not (np.diff(H[:, 7]) < 0.).all()):
        raise ValueError(f"incomplete or reversed footing path: exit {rc}, {len(H)} states")
    rows, _ = accepted(directory)
    displacement = nodal_output(directory, node=1)
    if (len(rows) != len(H) or displacement.shape != (len(H), 3)
            or not np.isfinite(displacement).all() or np.abs(displacement-H[:, 6:9]).max() > 5e-8):
        raise ValueError("missing or inconsistent accepted displacement output")
    relative = abs(H[-1, 3]/PRANDTL-1.)
    change = abs(H[-1, 3]-H[-6, 3])/H[-1, 3]
    if relative > (.10 if refine == 1 else .03) or change > .005 or -H[-1, 7] < .07:
        raise ValueError(f"limit-load mismatch or no plateau: relative error {relative:g}, plateau change {change:g}")
    return H, f"{len(H)} states; limiting pressure {H[-1, 3]:.6f}, Prandtl error {relative:.2%}, plateau change {change:.3%}"


def aster_mail(refine):
    xy, elements, groups = mesh(refine)
    groups["ONE"] = [1]
    groups["FIX_X"] = sorted(set(groups["X0"]+groups["XEND"]+groups["FOOT"]+groups["BOTTOM"]))
    lines = ["TITRE", "rough strip footing", "FINSF", "COOR_2D"]
    lines += [f"N{n} {x:.15g} {y:.15g}" for n, (x, y) in xy.items()]
    lines += ["FINSF", "QUAD8"] + [f"M{i} " + " ".join(f"N{n}" for n in nn)
                                     for i, nn in enumerate(elements, 1)] + ["FINSF"]
    for name, nodes in groups.items():
        lines += ["GROUP_NO", name] + [f"N{n}" for n in nodes] + ["FINSF"]
    return lines + ["FIN"]


def aster_curve(filename):
    with open(filename) as source:
        data = json.load(source)
    time = np.asarray(data["U"]["INST"])
    u = -np.asarray(data["U"]["DY"])
    force_time = np.asarray(data["F"]["INST"])
    force = np.asarray(data["F"]["DY"])
    force_nodes = data["F"]["NOEUD"]
    if len(force) != len(force_time) or len(force) != len(force_nodes):
        raise ValueError("incomplete independent nodal-force records")
    # Sum the internal nodal forces over the constrained half-footing and
    # divide by half-width .5. No vertical support reactions lie in this set.
    pressure = -2*np.array([force[force_time == t].sum() for t in time])
    if (len(time) != 81 or not np.isfinite(np.r_[time, u, pressure]).all()
            or not np.allclose(time, np.linspace(0., .08, 81), atol=1e-12)
            or not np.allclose(u, time, atol=1e-10)
            or len(set(data["U"]["NOEUD"])) != 1
            or len(force) != 81*len(set(force_nodes))
            or len(set(zip(force_time, force_nodes))) != len(force)
            or not set(force_time).issubset(set(time))):
        raise ValueError("incomplete, nonfinite or reversed independent reference")
    return u, pressure


def run(root, patched, stock=None, *, refine=2, aster=False):
    if refine not in (1, 2):
        raise ValueError("refine must be 1 or 2")
    d = stage(root, f"mesh{refine}", "patched", deck(refine))
    rc = run_ccx(patched, d, timeout=600)
    try:
        H, detail = measure(d, rc, refine)
    except (OSError, ValueError, IndexError) as error:
        return [Outcome("riks_footing/prandtl", "fail", f"{error}; see {d}")]
    out = [Outcome("riks_footing/prandtl", "pass", detail+f"; see {d}")]
    if aster:
        a = fresh(os.path.join(root, f"aster{refine}"))
        write(os.path.join(a, "footing.mail"), aster_mail(refine))
        write(os.path.join(a, "footing.py"), ASTER_COMMAND.splitlines())
        os.chmod(a, 0o777)
        with open(os.path.join(a, "aster.log"), "w") as log:
            result = subprocess.run(["docker", "run", "--rm", "-v", f"{os.path.abspath(a)}:/work", "-w", "/work",
                                     os.environ.get("ASTER_IMAGE", "simvia/code_aster:stable"), "bash", "-c",
                                     "source /opt/activate.sh >/dev/null 2>&1; run_aster footing.py"],
                                    stdout=log, stderr=subprocess.STDOUT)
        try:
            if result.returncode != 0:
                raise ValueError(f"independent solver exit {result.returncode}")
            u, pressure = aster_curve(os.path.join(a, "curve.json"))
            mask = u <= -H[-1, 7]
            actual = np.interp(u[mask], np.r_[0., -H[:, 7]], np.r_[0., H[:, 3]])
            error = np.abs(actual-pressure[mask]).max()/PRANDTL
            good = error <= (.05 if refine == 1 else .03)
            out.append(Outcome("riks_footing/code_aster", "pass" if good else "fail",
                               f"same mesh, max curve difference {error:.2%} of Prandtl; see {a}"))
        except (OSError, ValueError, KeyError) as error:
            out.append(Outcome("riks_footing/code_aster", "fail", f"{error}; see {a}"))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = dict(arg.split("=", 1) for arg in sys.argv[2:])
    if "patched" not in args or set(args)-{"patched", "refine", "aster"}:
        sys.exit(__doc__)
    results = run(sys.argv[1], args["patched"], refine=int(args.get("refine", 2)), aster=args.get("aster") == "1")
    for result in results:
        print(f"{result.status:7s} {result.check} {result.detail}")
    sys.exit(any(result.status in FAILING for result in results))
