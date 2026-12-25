"""Actual cutoff load/unload/rotation paths and plastic restart (core 0017+).

python3 benchmarks/rankine.py WORK patched=CCX [before=PRE_0017_CUTOFF_CCX]
Stress and PEEQ at every integration point are checked against all-nine-plane
returns; the optional old-law control must complete and show the apex error.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage
from cutoff_reference import CutoffReference
import edge


@contextmanager
def environment(ratio):
    keys=("CCX_MC_TCUT","CCX_MC_TCUT_RATIO","CCX_MC_SOFT_TANGENT")
    previous={key:os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key,None)
        os.environ["CCX_MC_TCUT_RATIO"]=str(ratio)
        yield
    finally:
        for key,value in previous.items():
            if value is None:
                os.environ.pop(key,None)
            else:
                os.environ[key]=value


def path(hydro=False):
    result=[]
    for value in np.r_[np.linspace(0.,.0003,21)[1:],np.linspace(.0003,0.,21)[1:]]:
        result.append(np.array([value,value if hydro else 0.,value if hydro else 0.,0.,0.,0.]))
    target=np.array([.0001,-.00005,0.,.0001,.00005,0.])
    result.extend(f*target for f in np.linspace(0.,1.,21)[1:])
    result.extend(f*target for f in np.linspace(1.,0.,11)[1:])
    return np.array(result)


def fixture(psi,factor,ratio,hydro=False):
    material=dict(E=1000.,nu=.25,phi=30.,psi=psi,c=.1)
    strains=path(hydro)
    table=None if factor is None else [(0.,.1),(.002,.1*factor)]
    reference=CutoffReference(**material,ratio=ratio,table=table)
    stress=[];peeq=[];state=np.zeros(7)
    for strain in strains:
        s,state,_=reference.update(strain,state)
        stress.append(s);peeq.append(state[0])
    lines=edge.deck(material,dict(strain=strains),stress)
    if factor is not None:
        i=lines.index("*SOLID SECTION,ELSET=Eall,MATERIAL=MC")
        lines[i:i]=[f"{.1*factor},.002"]
    return lines,np.array(stress),np.array(peeq)


def fields(directory):
    records={"S":[],"P":[]};times={"S":[],"P":[]};mode=None
    for line in Path(directory,"job.dat").read_text().splitlines():
        name="S" if "stresses (elem" in line else "P" if "equivalent plastic strain" in line else None
        if name:
            mode=name;records[name].append({});times[name].append(float(line.split()[-1]));continue
        row=line.split()
        if mode and len(row)==(8 if mode=="S" else 3) and row[0].isdigit() and row[1].isdigit():
            key=(int(row[0]),int(row[1]))
            if key in records[mode][-1]:
                raise ValueError("duplicate integration-point record")
            records[mode][-1][key]=list(map(float,row[2:]))
    expected={(1,i) for i in range(1,9)}
    if not records["S"] or len(records["S"])!=len(records["P"]):
        raise ValueError("incomplete material history")
    arrays=[]
    for name in ("S","P"):
        if any(set(frame)!=expected for frame in records[name]):
            raise ValueError("incomplete integration-point frame")
        values=np.array([[frame[(1,i)] for i in range(1,9)] for frame in records[name]])
        if not np.isfinite(values).all():
            raise ValueError("nonfinite material output")
        arrays.append(values)
    if times["S"]!=times["P"]:
        raise ValueError("stress and history output times differ")
    return np.array(times["S"]),arrays[0],arrays[1][:,:,0]


def errors(directory,stress,peeq,start=1):
    time,s,p=fields(directory)
    expected=np.arange(start,start+len(stress),dtype=float)
    if not np.array_equal(time,expected) or s.shape!=(len(stress),8,6):
        raise ValueError("incomplete load path")
    accepted=[]
    for line in Path(directory,"job.sta").read_text().splitlines():
        row=line.split()
        if len(row)==7 and row[0].isdigit() and row[2].isdigit():
            accepted.append((int(row[0]),int(row[1])))
    if accepted!=[(i,1) for i in range(start,start+len(stress))]:
        raise ValueError("incomplete accepted-state history")
    return float(np.max(abs(s-stress[:,None,:]))/.1),float(np.max(abs(p-peeq[:,None])))


def run(root,patched,stock=None,*,before=None):
    out=[]
    def check(name,action,status="pass"):
        try:
            detail=action();out.append(Outcome("rankine/"+name,status,detail))
        except (OSError,ValueError,AssertionError,IndexError,KeyError) as error:
            out.append(Outcome("rankine/"+name,"fail",str(error)))
    def execute(name,lines,ratio,binary=patched):
        d=stage(root,name,"patched",lines)
        with environment(ratio):
            assert run_ccx(binary,d,timeout=120)==0,f"solver did not complete; see {d}"
        return d
    cases=[("associated_perfect",30.,None,.2808,False),
           ("nonassociated_perfect",10.,None,.2808,False),
           ("associated_soft",30.,.3,.2808,False),
           ("nonassociated_soft",10.,.3,.2808,False),
           ("associated_hard",30.,1.5,.2808,False),
           ("nonassociated_hard",10.,1.5,.2808,False),
           ("zero_dilation_soft",0.,.3,.2808,False),
           ("apex_soft",10.,.3,2.,True)]
    for name,psi,factor,ratio,hydro in cases:
        def replay(name=name,psi=psi,factor=factor,ratio=ratio,hydro=hydro):
            lines,s,p=fixture(psi,factor,ratio,hydro)
            d=execute(name,lines,ratio);ds,dp=errors(d,s,p)
            assert ds<1e-6 and dp<1e-9,f"stress/c {ds}, PEEQ error {dp}; see {d}"
            return f"70 accepted load/unload/rotation states, all eight points; stress/c {ds:.3g}, PEEQ {dp:.3g}; see {d}"
        check(name,replay)
    def restart():
        lines,s,p=fixture(10.,.3,.2808)
        steps=[i for i,line in enumerate(lines) if line.startswith("*STEP")]
        cut=25;first=lines[:steps[cut]];second=lines[steps[cut]:]
        first.insert(len(first)-1,"*RESTART,WRITE")
        full=execute("restart_continuous",first+second,.2808)
        write=execute("restart_write",first,.2808)
        d=stage(root,"restart_read","patched",["*RESTART,READ"]+second)
        shutil.copyfile(Path(write,"job.rout"),Path(d,"job.rin"))
        with environment(.2808):
            assert run_ccx(patched,d,timeout=120)==0,f"restart failed; see {d}"
        ds,dp=errors(d,s[cut:],p[cut:],start=cut+1)
        assert ds<1e-6 and dp<1e-9
        _,sf,pf=fields(full);_,sr,pr=fields(d)
        assert np.array_equal(sf[cut:],sr) and np.array_equal(pf[cut:],pr),"restart differs from uninterrupted material history"
        return "plastic restart matches uninterrupted stress/PEEQ exactly at all eight points; independent reference also passes"
    check("restart",restart)
    if before:
        def old_apex():
            lines,s,p=fixture(10.,.3,2.,True)
            d=execute("before_apex",lines,2.,before);ds,dp=errors(d,s,p)
            assert ds>.01 and dp>1e-5,"old-law control did not demonstrate inconsistent apex history"
            return f"pre-0017 law completes but is wrong: stress/c {ds:.3g}, PEEQ {dp:.3g}; see {d}"
        check("before_apex",old_apex,"ctrl")
    return out


if __name__=="__main__":
    args=dict(arg.split("=",1) for arg in sys.argv[2:])
    result=run(sys.argv[1],args["patched"],before=args.get("before"))
    for row in result:
        print(f"{row.status:7s} {row.check} {row.detail}",flush=True)
    raise SystemExit(any(row.status in FAILING for row in result))
