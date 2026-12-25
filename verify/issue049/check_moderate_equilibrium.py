"""Independently integrate printed stresses of the committed moderate case-A crop.

Run from the repository root:
  python3 verify/issue049/check_moderate_equilibrium.py RUN_DIR OUT.json

Scope: issue049-w4000-d3000.inp.gz, unchanged case-A loads and material.
Requires the saved original full-mesh snapshot and source deck at the paths
below. Reuses Q8 geometry only: the crop's printed stresses are integrated on
retained elements, with zero contribution from removed elements. Its residual
is checked only on retained free equations; clamped cut-node reactions are
excluded. The full native snapshot is a positive control for independent loads.
This measures force imbalance; it does not assert nonlinear path equivalence.
The element-edge/cohesion scaling is a diagnostic, not a new acceptance rule.
"""
from pathlib import Path
import gzip,hashlib,json,sys
import numpy as np
sys.path.insert(0,'verify');sys.path.insert(0,'verify/issue049')
from newton_direction import FrozenOperator
from check_root import deck_loads
from crop_sensitivity import mesh,region
if len(sys.argv) != 3:
 raise SystemExit('usage: check_moderate_equilibrium.py RUN_DIR OUT.json')
run=Path(sys.argv[1]); out=Path(sys.argv[2])
source=Path('_work/issue049/capA15/job.inp')
if hashlib.sha256(source.read_bytes()).hexdigest()!='2be4bf3c1ceb2e8207c0664d4cc963baf2dacf356dad0f3c9db199a62d48b5cc':
 raise ValueError('requires the original unchanged case-A deck')
if (run/'job.inp').read_bytes()!=gzip.decompress(Path('tests/data/issue049-w4000-d3000.inp.gz').read_bytes()):
 raise ValueError('requires the committed moderate crop unchanged')
op=FrozenOperator('_work/issue049/capA15/snapshots/s2-i15-a1-n1',None)
nodes,elems=mesh(source); kept,inside,cut=region(nodes,elems,[-4000,4000,-3000,1])
smallnodes,smallelems=mesh(run/'job.inp')
if smallelems!={k:elems[k] for k in kept} or smallnodes!={k:nodes[k] for k in inside}:
 raise ValueError('crop does not match source region')
m=op.snapshot.meta;s=op.snapshot
co=s.read('co',(m['nk'],3));dofs=s.read('nactdof',(m['nk'],m['mt']),s.integer)
roots={(*co[n,:2],a):int(dofs[n,a+1]-1) for n,a in zip(*np.where(dofs[:,1:3]>0))}
retain=np.array(sorted({a for n in inside-cut for axis in range(2) if (a:=roots.get((*nodes[n],axis),-1))>=0}),dtype=int)
positions={int(e)+1:i for i,e in enumerate(op.elements)}
keptrows=np.array([positions[e] for e in sorted(kept)]); local={e:i for i,e in enumerate(sorted(kept))}
g,c=deck_loads(op,source)
load=op.snapshot.read('load_fraction')[-1]
control=float(np.max(abs(load*g+(1-load)*c-(op.force(op.native_stress)+op.rhs))))
if not np.isfinite(control) or control>=.001:
 raise ValueError('independent external loads do not match the full native snapshot')
xy=np.array([[nodes[n] for n in elems[e][:4]] for e in kept]);h=float(np.linalg.norm(xy-np.roll(xy,1,axis=1),axis=-1).min())
rows=[];cur=None;t=None;active=False;seen=set()

def flush():
 if cur is None:return
 if not np.isfinite(cur).all():
  rows.append(dict(total_time=t,incomplete=True,missing_values=int(np.isnan(cur).sum())));return
 full=np.zeros_like(op.native_stress);full[keptrows]=cur
 r=(t-1)*g+(2-t)*c-op.force(full)
 rows.append(dict(total_time=t,release=t-1,points=len(kept)*27,residual_inf_N=float(np.max(abs(r[retain]))),residual_l2_N=float(np.linalg.norm(r[retain])),residual_scaled_by_smallest_edge_and_cohesion=float(np.max(abs(r[retain]))/(h*1833498))))

for line in open(run/'job.dat'):
 f=line.split()
 if line.strip().startswith('stresses'):
  flush();t=float(f[-1]);cur=np.full((len(kept),27,6),np.nan);active=True;seen=set()
 elif active and f and f[0].isdigit() and len(f)==8:
  el,gp=int(f[0]),int(f[1])
  if el not in local or not 1<=gp<=27 or (el,gp) in seen:
   raise ValueError('unknown or duplicate integration point')
  seen.add((el,gp))
  cur[local[el],gp-1]=list(map(float,f[2:]))
 elif f and (not f[0].isdigit() or len(f)!=8):active=False
flush()
rep=dict(scope='Independent Q8 force integration of the moderate crop printed stresses. Full original geometry is reused only on retained elements; all removed elements contribute zero stress. Residual is measured only on retained free equations excluding clamped cut nodes. Gravity/CLOAD loads on these interior equations are unchanged by cropping. This is an equilibrium audit, not crop/full-model path equivalence.',run=str(run),free_equations=len(retain),cut_nodes=len(cut),native_full_external_load_control_error_N=control,smallest_corner_edge_m=h,states=rows)
out.write_text(json.dumps(rep,indent=1)+'\n');print(json.dumps(rep,indent=1))
