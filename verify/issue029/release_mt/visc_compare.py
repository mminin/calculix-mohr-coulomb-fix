"""Compare the final printed state of the serial and MT w500_d100 + hold runs (CCX_MC_VISCOSITY=1e-4). usage: visc_compare.py VISC_DIR"""
import json,sys,re
from pathlib import Path
import numpy as np
C=1.833498e6
def last_blocks(path):
    out={};rows=None
    for line in open(path):
        h=line.split()
        if not h: continue
        if h[0] in ('stresses','equivalent','displacements'): rows=[];out[h[0]]=(float(h[-1]),rows)
        elif rows is not None and h[0].isdigit(): rows.append([float(x) for x in h])
    return {k:(t,np.array(r)) for k,(t,r) in out.items()}
def sta(path):
    rows=[l.split() for l in open(path) if re.match(r'\s+\d+\s+\d+\s+\d+\s+\d+\s',l)]
    return dict(increments=len(rows),iterations=sum(int(r[3]) for r in rows),total_time=float(rows[-1][4]))
def over(path):
    v=[float(m) for m in re.findall(r'viscous overstress = (\S+) of the cohesion',open(path).read())]
    return dict(final=v[-1],peak=max(v),count=len(v))
d=Path(sys.argv[1]);r={}
b={c:last_blocks(d/c/'job.dat') for c in ('serial','mt')}
for c in ('serial','mt'):
    r[c]=dict(sta(d/c/'job.sta'),overstress_over_c=over(d/c/'run.log'),seconds=float(re.search(r'seconds=(\S+)',(d/c/'phases.txt').read_text()).group(1)),
              exit=int(re.search(r'rc=(\d+)',(d/c/'phases.txt').read_text()).group(1)),spooles=sorted(set(re.findall(r'Using .*cpu.* for spooles',(d/c/'run.log').read_text()))))
u0,u1=b['serial']['displacements'][1],b['mt']['displacements'][1];s0,s1=b['serial']['stresses'][1],b['mt']['stresses'][1]
p0,p1=b['serial']['equivalent'][1],b['mt']['equivalent'][1]
assert (u0[:,0]==u1[:,0]).all() and (s0[:,:2]==s1[:,:2]).all()
du=np.linalg.norm(u1[:,1:]-u0[:,1:],axis=1);um=np.linalg.norm(u0[:,1:],axis=1)
r['final_time']=dict(serial=b['serial']['displacements'][0],mt=b['mt']['displacements'][0])
r['displacement_max_mm']=float(um.max()*1e3);r['displacement_difference_max_mm']=float(du.max()*1e3)
r['displacement_difference_median_mm']=float(np.median(du)*1e3)
r['stress_difference_max_over_c']=float(abs(s1[:,2:]-s0[:,2:]).max()/C)
r['peeq_max']=float(p0[:,2:].max());r['peeq_difference_max']=float(abs(p1[:,2:]-p0[:,2:]).max())
print(json.dumps(r,indent=1))
