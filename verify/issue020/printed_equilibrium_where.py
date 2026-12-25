# 2026-12-22: locate the largest unbalanced forces of printed case-A states (release .963 and 1.0) as tractions. Run from the repo root.
import sys, json, numpy as np
sys.path.insert(0,'verify'); sys.path.insert(0,'verify/issue020')
import importlib.util
from newton_direction import FrozenOperator
from frozen_loads import gravity_forces
cap='_work/issue020/lc-capture-00/snapshots/s2-i34-a1-n3'
op=FrozenOperator(cap, None); s,m=op.snapshot,op.snapshot.meta
co=s.read('co',(m['nk'],3)); dofs=s.read('nactdof',(m['nk'],m['mt']),s.integer)
eqxy=np.zeros((op.n,3))
for node,axis in zip(*np.where(dofs[:,1:3]>0)): eqxy[dofs[node,axis+1]-1]=[co[node,0],co[node,1],axis+1]
# reuse the checker's external force by importing it as a module with argv set
sys.argv=['x',cap,'_work/hyp020/caseA-late/job.inp','_work/hyp020/caseA-late/job.dat','/dev/null']
src=open('verify/issue020/check_printed_equilibrium.py').read().split("rep = dict(")[0]
g={'__file__':'verify/issue020/check_printed_equilibrium.py'}; exec(src,g)
external=g['external']
index={int(e)+1:j for j,e in enumerate(op.elements)}
want={1.962656,2.0}; got={}
cur=None
for line in open('_work/hyp020/caseA-late/job.dat'):
    if line.strip().startswith('stresses'):
        t=float(line.split()[-1]); cur=np.full((len(op.elements),27,6),np.nan) if round(t,6) in want else None
        if cur is not None: got[round(t,6)]=cur
        continue
    if cur is not None:
        p=line.split()
        if len(p)==8 and p[0].isdigit(): cur[index[int(p[0])],int(p[1])-1]=[float(x) for x in p[2:]]
        elif p and not p[0].isdigit(): cur=None
# element size near each equation: sqrt of element area of elements touching the dof
area=op.volume.sum(1); size=np.full(op.n,np.inf)
for e in range(len(op.elements)):
    for q in op.eq[e][op.eq[e]>=0]: size[q]=min(size[q],np.sqrt(area[e]))
for t,S in sorted(got.items()):
    r=external(t-1)-op.force(S); traction=abs(r)/size   # N per m of edge ~ Pa x 1 m thickness
    order=np.argsort(-traction)[:5]
    print(f'release {t-1:.4f}: max |r| {abs(r).max():.3e} N; worst as traction (|r|/element size): ')
    for q in order: print(f'   x {eqxy[q,0]:9.1f} y {eqxy[q,1]:9.1f} dir {int(eqxy[q,2])}  |r| {abs(r[q]):.3e} N  size {size[q]:6.2f} m  -> {traction[q]/1e3:9.1f} kPa  ({traction[q]/1.833498e6*100:.2f} % of c)')
    print(f'   DOFs above 1 % of c: {int(np.sum(traction>0.01*1.833498e6))}, above 0.1 %: {int(np.sum(traction>0.001*1.833498e6))} of {op.n}')
