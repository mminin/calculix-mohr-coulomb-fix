"""Optional cutoff-cavity acceptance on the pinned external material overlay.

python3 benchmarks/riks_cavity.py WORK patched=CCX_CUTOFF [arc=.5]
Same 64-element plane-strain cavity mesh and gravity reference in every run.
Load control must fail near the first Riks peak; continuation must finish its
requested arc or displacement stop and follow a substantial descending branch.
The symmetric-tangent control must reproduce the compact period-four cycle.
This is a mesh-specific continuation test, not a regularized collapse model.
The default arc also exercises continuation after load reversal. Use arc=.02
to inspect the descending branch while gravity stays downward. Incomplete
runs fail the same completion check.
"""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys

import numpy as np

from common import FAILING, Outcome, nonconvergence, run_ccx, stage
from erosion_cutoff import cutoff_environment
from riks import accepted, complete, history


def deck(continuation=True,arc=.5):
    h=.5
    grid={key:n for n,key in enumerate(((i,j) for j in range(17) for i in range(25)
                                        if not(i%2 and j%2)),1)}
    xy={n:(i*h/2,j*h/2) for (i,j),n in grid.items()}
    cells,roof=[],[]
    for j in range(8):
        for i in range(12):
            x,y=(i+.5)*h,(j+.5)*h
            if 1<x<5 and 1<y<3:
                continue
            corners=[(2*i,2*j),(2*i+2,2*j),(2*i+2,2*j+2),(2*i,2*j+2),
                     (2*i+1,2*j),(2*i+2,2*j+1),(2*i+1,2*j+2),(2*i,2*j+1)]
            cells.append([grid[p] for p in corners])
            if y>3:
                roof.append(len(cells))
    used=sorted({n for cell in cells for n in cell})
    renumber={n:i for i,n in enumerate(used,1)}
    monitor=renumber[grid[12,12]]
    lines=['*NODE,NSET=NALL']+[f'{renumber[n]},{xy[n][0]},{xy[n][1]},0.' for n in used]
    lines+=['*ELEMENT,TYPE=CPE8R,ELSET=EALL']+[
        str(i)+','+','.join(str(renumber[n]) for n in nodes) for i,nodes in enumerate(cells,1)]
    for name,ids in (('BASE',[renumber[n] for n in used if xy[n][1]==0]),
                     ('SIDES',[renumber[n] for n in used if xy[n][0] in (0,6)]),('MONITOR',[monitor])):
        lines += [f'*NSET,NSET={name}']+[str(n) for n in ids]
    lines+=['*ELSET,ELSET=ROOF']+[str(n) for n in roof]
    lines+=['*MATERIAL,NAME=MC','*ELASTIC','1000.,.25','*DENSITY','1.',
            '*MOHR COULOMB','30.,30.','*MOHR COULOMB HARDENING','.1,0.','.03,.002',
            '*SOLID SECTION,ELSET=EALL,MATERIAL=MC','*BOUNDARY','BASE,1,2,0.','SIDES,1,1,0.',
            '*STEP,INC=6000']
    lines+=(['*STATIC,RIKS',f'.00005,{arc},.0000005,.0005,0.,{monitor},2,-.02'] if continuation else
            ['*STATIC','.005,1.,.00000001,.005'])
    lines+=['*DLOAD','EALL,GRAV,.1,0.,-1.,0.','*NODE PRINT,NSET=MONITOR','U',
            '*EL PRINT,ELSET=ROOF','S,PEEQ','*NODE FILE,NSET=MONITOR','U','*END STEP']
    return lines,monitor


@contextmanager
def environment(symmetric=False):
    previous=os.environ.get('CCX_MC_SYMMETRIC_TANGENT')
    try:
        with cutoff_environment(True):
            os.environ['CCX_MC_SOFT_TANGENT']='1'
            if symmetric:
                os.environ['CCX_MC_SYMMETRIC_TANGENT']='1'
            else:
                os.environ.pop('CCX_MC_SYMMETRIC_TANGENT',None)
            yield
    finally:
        if previous is None:
            os.environ.pop('CCX_MC_SYMMETRIC_TANGENT',None)
        else:
            os.environ['CCX_MC_SYMMETRIC_TANGENT']=previous


def cap_statistics(directory, states):
    stresses,seen,mode={},set(),None
    frames=points=hits=0
    maximum_excess=-np.inf
    with Path(directory,'job.dat').open() as source:
        for line in source:
            if 'stresses (' in line:
                if stresses and seen != set(stresses):
                    raise ValueError('incomplete point history')
                stresses,seen,mode={},set(),'S'
                frames+=1
                continue
            if 'equivalent plastic strain (' in line:
                mode='P'
                continue
            if 'displacements (' in line:
                mode=None
            row=line.split()
            if not mode or len(row)<3 or not row[0].isdigit() or not row[1].isdigit():
                continue
            key=int(row[0]),int(row[1])
            if mode=='S' and len(row)==8:
                if key in stresses:
                    raise ValueError('duplicate stress point')
                stresses[key]=list(map(float,row[2:]))
            elif mode=='P' and len(row)==3:
                if key in seen or key not in stresses:
                    raise ValueError('invalid PEEQ point')
                seen.add(key)
                xx,yy,zz,xy,xz,yz=stresses[key]
                p=float(row[2])
                if not np.isfinite([xx,yy,zz,xy,xz,yz,p]).all():
                    raise ValueError('nonfinite material output')
                if abs(xz)>1e-9 or abs(yz)>1e-9:
                    raise ValueError('unexpected out-of-plane shear')
                principal=max(zz,.5*(xx+yy+np.hypot(xx-yy,2*xy)))
                cohesion=.1-35*min(max(p,0.),.002)
                excess=principal-.2808*cohesion
                maximum_excess=max(maximum_excess,excess)
                hits+=int(abs(excess)<1e-6)
                points+=1
    if frames!=states or points!=states*24*8 or seen!=set(stresses):
        raise ValueError('missing roof material output')
    if maximum_excess>2e-7 or hits<8:
        raise ValueError('Rankine cap violated or inactive')
    return dict(capped_point_states=hits,maximum_strength_excess=maximum_excess,point_states=points)


def period_four(directory):
    groups={}
    for line in Path(directory,'job.cvg').read_text().splitlines():
        row=line.split()
        if len(row)>=9 and all(value.isdigit() for value in row[:4]):
            groups.setdefault(tuple(map(int,row[:3])),[]).append(list(map(float,row[5:7])))
    def difference(a,b):
        return np.max(abs(a-b)/np.maximum(np.maximum(abs(a),abs(b)),1e-12))
    for rows in groups.values():
        if len(rows)<12:
            continue
        values=np.array(rows[-12:])
        if np.isfinite(values).all() and difference(values[:-4],values[4:])<.01 and difference(values[:-2],values[2:])>.05:
            return True
    return False


def run(root,patched,stock=None,*,arc=.5):
    outcomes=[]
    paths={}
    for name,continuation,symmetric in (('riks',True,False),('load',False,False),('symmetric',True,True)):
        lines,monitor=deck(continuation,arc)
        directory=stage(root,name,'patched',lines)
        with environment(symmetric):
            rc=run_ccx(patched,directory,timeout=240)
        paths[name]=(directory,rc)
    peak=None
    directory,rc=paths['riks']
    try:
        H=history(directory)
        reached_arc=len(H)>0 and abs(H[-1,2]-arc)<1e-10
        H,rejected=complete(directory,rc,arc,monitor=monitor,monitor_spans_arc=False,
                            displacement_stop=None if reached_arc else (2,-.02))
        k=int(H[:,3].argmax())
        assert k>2 and len(H)-k>10 and (H[k:,4]<0).any(), 'no resolved post-peak branch'
        assert H[k:,3].min()<H[k,3]-.05, 'insufficient load drop'
        assert H[k,7]<0., 'roof did not move downward before the peak'
        if arc<=.02:
            assert (H[:,3]>0.).all(), 'qualifying interval left downward gravity'
        material=cap_statistics(directory,len(H))
        peak=float(H[k,3])
        detail=f'{len(H)} accepted states; peak {peak:.9g}, minimum factor {H[:,3].min():.9g}; {rejected} rejected attempts; active Rankine cap'
        np.savetxt(Path(directory,'curve.csv'),H,delimiter=',',header='step,increment,arc,lambda,stiffness,node,ux,uy,uz')
        Path(directory,'acceptance.json').write_text(json.dumps(dict(states=len(H),peak=peak,rejected=rejected,requested_arc=arc,**material),indent=2)+'\n')
        good=True
    except (AssertionError,OSError,ValueError,KeyError,IndexError) as error:
        good,detail=False,str(error) or 'continuation acceptance failed'
    outcomes.append(Outcome('riks_cavity/continued','pass' if good else 'fail',f'{detail}; see {directory}'))
    directory,rc=paths['load']
    try:
        rows,_=accepted(directory)
        last=float(rows[-1][5])
        assert nonconvergence(directory,rc) and peak is not None and abs(last-peak)<=.005
        detail=f'load control fails at {last:.9g}, within one .005 increment of Riks peak'
        good=True
    except (AssertionError,OSError,ValueError,IndexError) as error:
        good,detail=False,str(error) or 'load-control comparison failed'
    outcomes.append(Outcome('riks_cavity/load_limit','ctrl' if good else 'noctrl',f'{detail}; see {directory}'))
    directory,rc=paths['symmetric']
    try:
        H=history(directory)
        assert nonconvergence(directory,rc) and 0<len(H) and H[-1,2]<arc and period_four(directory)
        assert 'no return found' not in Path(directory,'ccx.log').read_text()
        good,detail=True,f'same binary forced symmetric: {len(H)} states, then period-four residual/correction pattern; local returns succeed'
    except (AssertionError,OSError,ValueError,IndexError) as error:
        good,detail=False,str(error) or 'symmetric tangent control failed'
    outcomes.append(Outcome('riks_cavity/symmetric_tangent','ctrl' if good else 'noctrl',f'{detail}; see {directory}'))
    return outcomes


if __name__=='__main__':
    if len(sys.argv)<3:
        sys.exit(__doc__)
    args=dict(value.split('=',1) for value in sys.argv[2:])
    if 'patched' not in args or set(args)-{'patched','arc'}:
        sys.exit(__doc__)
    arc=float(args.get('arc','.5'))
    if not np.isfinite(arc) or arc<.00005:
        sys.exit('arc must be finite and at least .00005')
    results=run(sys.argv[1],args['patched'],arc=arc)
    for result in results:
        print(f'{result.status:7s} {result.check} {result.detail}',flush=True)
    sys.exit(any(result.status in FAILING for result in results))
