"""Actual explicit eroding-contact drop and settling checks (issue 009).

python3 benchmarks/eroding_contact.py WORK patched=CCX
"""
from pathlib import Path
import shutil
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage
from element_erosion import nodal_fields, ledger


def drop(contact=True, dt=.0002, damping=.7, order=False, duration=2.):
    lines=["*NODE,NSET=NALL"]
    corners=((0,0),(1,0),(1,1),(0,1))
    for level,z in enumerate((0.,1.,1.1,1.6)):
        lines += [f"{4*level+a+1},{x},{y},{z}" for a,(x,y) in enumerate(corners)]
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=BODY"]
    for level in range(3):
        lines += [f"{level+1},"+",".join(str(4*level+a+1) for a in range(8))]
    lines += ["*ELSET,ELSET=REMOVE","2","*NSET,NSET=BASE","1,2,3,4,5,6,7,8",
              "*MATERIAL,NAME=ROCK","*ELASTIC","1000.,.25","*DENSITY","1.",
              "*MOHR COULOMB","30.,30.","*MOHR COULOMB HARDENING","100.,0.",
              "*DEPVAR","7","*SOLID SECTION,ELSET=BODY,MATERIAL=ROCK"]
    deletion=["*ELEMENT DELETION,ELSET=REMOVE,CRITERION=PEEQ",".001,1."]
    contact_card=["*ERODING CONTACT,ELSET=BODY",f"10000.,{damping},.04"] if contact else []
    lines += contact_card+deletion if order else deletion+contact_card
    lines += ["*BOUNDARY","BASE,1,3,0.","NALL,1,2,0.","*INITIAL CONDITIONS,TYPE=SOLUTION"]
    for point in range(1,9):
        lines += [f"2,{point},.002,0.,0.,0.,0.,0.","0."]
    lines += ["*AMPLITUDE,NAME=HOLD",f"0.,1.,{duration},1.","*STEP,NLGEOM,INC=20000",
              "*DYNAMIC,EXPLICIT,DIRECT,ALPHA=0",f"{dt},{duration}",
              "*DLOAD,AMPLITUDE=HOLD","BODY,GRAV,9.81,0.,0.,-1.",
              "*NODE PRINT,NSET=NALL,FREQUENCY=10","U,V",
              "*NODE FILE,FREQUENCY=10","U,V","*END STEP"]
    return lines


def cavity():
    """Plane-strain cavity extruded by .25, with a detached central fragment."""
    x=(0.,.25,.30,1.30,1.35,1.60)
    z=(0.,.5,.6,1.1,1.6)
    def node(i,j,k):
        return 12*k+6*j+i+1
    lines=["*NODE,NSET=NALL"]
    for k,zz in enumerate(z):
        for j,yy in enumerate((0.,.25)):
            lines += [f"{node(i,j,k)},{xx},{yy},{zz}" for i,xx in enumerate(x)]
    elements=[];remove=[];fragment=[]
    for k in range(4):
        for i in range(5):
            if k==3 and i in (1,2,3):
                continue
            nn=[node(i,0,k),node(i+1,0,k),node(i+1,1,k),node(i,1,k),
                node(i,0,k+1),node(i+1,0,k+1),node(i+1,1,k+1),node(i,1,k+1)]
            elements.append(nn)
            if (k==1 and i in (1,2,3)) or (k==2 and i in (1,3)):
                remove.append(len(elements))
            if k==2 and i==2:
                fragment=nn
    fixed=[node(i,j,k) for k in range(5) for j in range(2) for i in range(6)
           if k<2 or i in (0,1,4,5)]
    lines += ["*ELEMENT,TYPE=C3D8,ELSET=BODY"]
    lines += [f"{i},"+",".join(map(str,nn)) for i,nn in enumerate(elements,1)]
    lines += ["*ELSET,ELSET=REMOVE",",".join(map(str,remove)),"*NSET,NSET=BASE"]
    lines += [",".join(map(str,fixed[i:i+12])) for i in range(0,len(fixed),12)]
    lines += ["*MATERIAL,NAME=ROCK","*ELASTIC","1000.,.25","*DENSITY","1.",
              "*MOHR COULOMB","30.,10.","*MOHR COULOMB HARDENING","100.,0.",
              "*DEPVAR","7","*SOLID SECTION,ELSET=BODY,MATERIAL=ROCK",
              "*ELEMENT DELETION,ELSET=REMOVE,CRITERION=PEEQ",".001,1.",
              "*ERODING CONTACT,ELSET=BODY","2500.,.7,.04,5.",
              "*BOUNDARY","BASE,1,3,0.","NALL,2,2,0.",
              "*INITIAL CONDITIONS,TYPE=SOLUTION"]
    for element in remove:
        for point in range(1,9):
            lines += [f"{element},{point},.002,0.,0.,0.,0.,0.","0."]
    lines += ["*AMPLITUDE,NAME=HOLD","0.,1.,2.,1.","*STEP,NLGEOM,INC=20000",
              "*DYNAMIC,EXPLICIT,DIRECT,ALPHA=0",".0002,2.",
              "*DLOAD,AMPLITUDE=HOLD","BODY,GRAV,9.81,0.,0.,-1.",
              "*NODE PRINT,NSET=NALL,FREQUENCY=10","U,V",
              "*NODE FILE,FREQUENCY=10","U,V","*END STEP"]
    return lines,fragment


def run(root, patched, stock=None):
    out=[]
    def check(name, action, status="pass"):
        try:
            detail=action()
            out.append(Outcome("eroding_contact/"+name,status,detail))
        except (OSError,ValueError,AssertionError,IndexError,KeyError) as error:
            out.append(Outcome("eroding_contact/"+name,"fail",str(error)))
    def execute(name,lines):
        d=stage(root,name,"patched",lines)
        assert run_ccx(patched,d,timeout=600)==0,f"solver did not complete; see {d}"
        return d
    def measure(d,nodes,fragment,mass,deletions=1):
        time,u,v=nodal_fields(Path(d,"job.dat"),nodes)
        assert len(time)==1000 and np.allclose(time,np.arange(1,1001)*.002,atol=1e-10),"incomplete nodal history"
        r=ledger(d);s=np.array(r["S"])
        assert len(s)==10000 and np.allclose(s[:,2],np.arange(1,10001)*.0002,atol=1e-10),"incomplete accepted history"
        assert len(r["D"])==deletions and all(row[1]==1 for row in r["D"]),"incorrect deletion history"
        c=np.loadtxt(Path(d,"job.eroding-contact"),comments="#",usecols=range(1,13))
        assert c.shape==(10001+int(deletions>0),12) and np.isfinite(c).all(),"incomplete or nonfinite contact history"
        assert c[:,4].max()>0 and (c[:,6:9]>=0).all(),"no contact or negative spring/dissipation/stability value"
        assert c[:,5].max()<.003,"excessive penetration"
        assert c[:,8].min()>=.0002,"direct increment exceeds reported stability bound"
        used={};refreshed={}
        for row in c:
            if row[1]>0:
                used.setdefault(int(row[1]),row[9:12])
                if abs(row[2]-.0002*row[1])<1e-12:
                    refreshed[int(row[1])]=row[9:12]
        assert set(used)==set(range(1,10001)),"missing applied force record"
        force=np.array([used[i] for i in range(1,10001)])
        force[:,2]-=mass*9.81
        # Deletion refreshes acceleration at the accepted state. Its contact
        # and drag force replaces that increment's old force for the next
        # trapezoidal velocity update; do not integrate a removed force twice.
        previous=np.array([refreshed.get(i,used[i]) for i in range(1,10000)])
        previous[:,2]-=mass*9.81
        impulse_error=np.max(abs(np.diff(s[:,5:8],axis=0)-.0001*(force[1:]+previous)))
        assert impulse_error<1e-10,f"momentum/impulse mismatch {impulse_error}"
        fragment=np.asarray(fragment)-1
        assert np.max(abs(u[-1,fragment,2]+.1))<.006,"fragment did not rest on the floor"
        assert np.max(abs(v[-1,fragment]))<.03,"fragment has not settled"
        ratio=s[s[:,2]>1.5,8].max()/s[:,8].max()
        assert ratio<.001,f"residual kinetic energy ratio {ratio}"
        return f"10,000 states; penetration {c[:,5].max():.6g}; late/peak KE {ratio:.3g}; impulse error {impulse_error:.3g}; see {d}"
    def drop_check(order=False):
        d=execute("card_order" if order else "drop",drop(order=order))
        return measure(d,16,range(9,17),.5)
    check("drop",drop_check)
    check("card_order",lambda:drop_check(True))
    def contact_only():
        lines=drop()
        lines.remove("2,5,6,7,8,9,10,11,12")
        for card in ("*ELSET,ELSET=REMOVE","*ELEMENT DELETION,ELSET=REMOVE,CRITERION=PEEQ"):
            i=lines.index(card);del lines[i:i+2]
        i=lines.index("*INITIAL CONDITIONS,TYPE=SOLUTION")
        del lines[i:lines.index("*AMPLITUDE,NAME=HOLD")]
        d=execute("contact_only",lines)
        return measure(d,16,range(9,17),.5,0)
    check("contact_only",contact_only)
    def cavity_check():
        lines,nodes=cavity();d=execute("cavity",lines)
        return measure(d,60,nodes,.125,5)
    check("cavity",cavity_check)
    def no_contact():
        d=execute("no_contact",drop(contact=False))
        t,u,v=nodal_fields(Path(d,"job.dat"),16)
        assert len(t)==1000 and abs(t[-1]-2.)<1e-10
        error=max(abs(u[-1,8:,2]+.5*9.81*4.))
        assert error<1e-4 and max(u[-1,8:,2])<-10.,"control did not fall through the absent surface"
        return f"same eroded mesh without contact falls through floor; free-fall error {error:.3g}; see {d}"
    check("no_contact",no_contact,"ctrl")
    def restart():
        first=drop(duration=.15)
        first.insert(first.index("*NODE PRINT,NSET=NALL,FREQUENCY=10"),"*RESTART,WRITE")
        second=first[first.index("*STEP,NLGEOM,INC=20000"):]
        second=second.copy();second[second.index("0.0002,0.15")]=".0002,.25"
        second.remove("*RESTART,WRITE")
        full=execute("restart_continuous",first+second)
        write=execute("restart_write",first)
        d=stage(root,"restart_read","patched",["*RESTART,READ"]+second)
        shutil.copyfile(Path(write,"job.rout"),Path(d,"job.rin"))
        assert run_ccx(patched,d,timeout=600)==0,f"restart failed; see {d}"
        tf,uf,vf=nodal_fields(Path(full,"job.dat"),16)
        tr,ur,vr=nodal_fields(Path(d,"job.dat"),16)
        assert len(tr)==125 and abs(tr[-1]-.4)<1e-10
        assert np.array_equal(uf[-125:],ur) and np.array_equal(vf[-125:],vr),"restart U/V differs from continuous run"
        r=ledger(d);assert len(r["H"])==1 and not r["D"],"deletion history lost or repeated"
        c=np.loadtxt(Path(d,"job.eroding-contact"),comments="#",usecols=range(1,13))
        assert (c[:,3]==12).all() and c[:,4].max()>0,"restart did not reconstruct exposed contact faces"
        return "restart during impact matches uninterrupted U/V exactly; exposed faces and deletion history reconstructed"
    check("restart",restart)
    for name in ("implicit","automatic","alpha","type","duplicate","stiffness","band","damping","mass_damping","stability","capture"):
        def reject(name=name):
            lines=drop(duration=.02)
            card=lines.index("10000.,0.7,.04")
            if name=="implicit":
                lines[lines.index("*DYNAMIC,EXPLICIT,DIRECT,ALPHA=0")]="*STATIC,DIRECT"
            elif name=="automatic":
                lines[lines.index("*DYNAMIC,EXPLICIT,DIRECT,ALPHA=0")]="*DYNAMIC,EXPLICIT,ALPHA=0"
            elif name=="alpha":
                lines[lines.index("*DYNAMIC,EXPLICIT,DIRECT,ALPHA=0")]="*DYNAMIC,EXPLICIT,DIRECT"
            elif name=="type":
                lines[lines.index("*ELEMENT,TYPE=C3D8,ELSET=BODY")]="*ELEMENT,TYPE=C3D8R,ELSET=BODY"
            elif name=="duplicate":
                lines[card+1:card+1]=["*ERODING CONTACT,ELSET=BODY","10000.,.7,.04"]
            elif name=="stiffness":
                lines[card]="NaN,.7,.04"
            elif name=="band":
                lines[card]="10000.,.7,0."
            elif name=="damping":
                lines[card]="10000.,1.1,.04"
            elif name=="mass_damping":
                lines[card]="10000.,.7,.04,-1."
            elif name=="stability":
                lines=drop(duration=.2);lines[lines.index("10000.,0.7,.04")]="1.e12,.7,.04"
            else:
                i=lines.index("*AMPLITUDE,NAME=HOLD")
                lines[i:i]=["*INITIAL CONDITIONS,TYPE=VELOCITY"]+[f"{node},3,-100." for node in range(9,17)]
            d=stage(root,"reject_"+name,"patched",lines)
            assert run_ccx(patched,d,timeout=60)==201,f"invalid input did not fail; see {d}"
            log=Path(d,"ccx.log").read_text()
            assert "*ERROR" in log
            if name=="stability":
                assert "exceeds combined contact/volume" in log,"did not exercise contact stability guard"
            if name=="capture":
                assert "search capture bound" in log,"did not exercise capture guard"
            return f"invalid/unsupported input rejected; see {d}"
        check("reject_"+name,reject)
    return out


if __name__=="__main__":
    args=dict(a.split("=",1) for a in sys.argv[2:])
    results=run(sys.argv[1],args["patched"])
    for result in results:
        print(f"{result.status:7s} {result.check} {result.detail}")
    raise SystemExit(any(r.status in FAILING for r in results))
