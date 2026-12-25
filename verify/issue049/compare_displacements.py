import sys,numpy as np
"""Issue 049: where the three full case A end states (tau 1e-5, 1e-4, 1e-3) differ in displacement. Run from the repo root."""
sys.path.insert(0,'verify/issue049')
from check_hold_state import last_blocks
xy={}
for l in open('_work/issue049/visc-fullA/job.inp'):
    if l.startswith('*ELEMENT'): break
    if l[0]!='*': p=l.split(','); xy[int(p[0])]=(float(p[1]),float(p[2]))
U={}
for lab,d in [('1e-5','visc-fullA-1e-5'),('1e-4','visc-fullA'),('1e-3','visc-fullA-1e-3')]:
    u=last_blocks(f'_work/issue049/{d}/job.dat')['displacements'][1]; u=u[np.argsort(u[:,0])]; U[lab]=u
ids=U['1e-5'][:,0].astype(int); P=np.array([xy[i] for i in ids])
m0=np.linalg.norm(U['1e-5'][:,1:3],axis=1)*1e3
print('peak |u| 1e-5: %.0f mm at x=%.0f y=%.0f'%(m0.max(),*P[m0.argmax()]))
for lab in ['1e-4','1e-3']:
    m=np.linalg.norm(U[lab][:,1:3],axis=1)*1e3
    d=np.linalg.norm(U[lab][:,1:3]-U['1e-5'][:,1:3],axis=1)*1e3
    i=d.argmax()
    print(f'{lab}: max diff {d[i]:.0f} mm at x={P[i,0]:.0f} y={P[i,1]:.0f}; |u| there {m0[i]:.0f} vs {m[i]:.0f} mm')
    for t in [5,20,50]: 
        s=d>t; print(f'   nodes diff>{t}mm: {s.sum()}', 'x %.0f..%.0f y %.0f..%.0f'%(P[s,0].min(),P[s,0].max(),P[s,1].min(),P[s,1].max()) if s.any() else '')
    big=m0>50; print('   nodes with |u|>50mm:',big.sum(),' median rel diff there %.0f%%'%(100*np.median(d[big]/m0[big])))
    # roof centre
    j=np.argmin(np.hypot(P[:,0],P[:,1]+50)); 
for lab in ['1e-4','1e-3']:
    d=np.linalg.norm(U[lab][:,1:3]-U['1e-5'][:,1:3],axis=1); i=d.argmax()
    print(lab,'u(1e-5)=',np.round(U['1e-5'][i,1:3]*1e3),'u(%s)='%lab,np.round(U[lab][i,1:3]*1e3))
    dy=np.abs(U[lab][:,2]-U['1e-5'][:,2])*1e3; dx=np.abs(U[lab][:,1]-U['1e-5'][:,1])*1e3
    print('   max vertical diff %.0f mm, max horizontal diff %.0f mm'%(dy.max(),dx.max()))
