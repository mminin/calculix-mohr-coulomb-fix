"""Independent all-nine-plane Mohr-Coulomb/Rankine point reference.

Enumerates all active sets instead of the Fortran law's ordered-sector list.
Within each linear cohesion segment, the plastic-increment norm gives a scalar
quadratic, solved directly rather than the Fortran law's outer cohesion search.
This is a project-written reference, not an independent external solver.
"""
import itertools
import math

import numpy as np

from mc_reference import MohrCoulomb, to_tensor, to_vec


class CutoffReference:
    def __init__(self, E, nu, phi, psi, c, ratio=.2808, absolute=None, table=None):
        self.material=MohrCoulomb(E,nu,phi,psi,c)
        self.E=E
        self.table=np.array(table if table is not None else [(0.,c)],dtype=float)
        if (self.table.ndim!=2 or self.table.shape[1]!=2 or not np.isfinite(self.table).all()
                or (self.table[:,1]<=0.).any() or (np.diff(self.table[:,0])<=0.).any()):
            raise ValueError("invalid cohesion table")
        # The model's absolute input denotes the zero-history cap; when
        # cohesion evolves, that cap follows c(p)/c(0), as in the Fortran law.
        if absolute is not None and (np.diff(self.table[:,1])!=0.).any():
            ratio=absolute/self.cohesion(0.)
            absolute=None
        self.a=np.array([a for a,b in self.material.planes]+list(np.eye(3)))
        self.b=np.array([b for a,b in self.material.planes]+list(np.eye(3)))
        self.r=np.r_[np.full(6,2*np.sqrt(self.material.k)),np.full(3,ratio if absolute is None else 0.)]
        self.fixed=np.r_[np.zeros(6),np.full(3,0. if absolute is None else absolute)]
        self.active=[]
        for n in (1,2,3):
            for indices in itertools.combinations(range(9),n):
                indices=list(indices);a=self.a[indices];b=self.b[indices].T
                matrix=a@self.material.Dp@b
                if abs(np.linalg.det(matrix))<=1e-12*np.max(abs(matrix))**n:
                    continue
                self.active.append((indices,a,b,np.linalg.inv(matrix)))

    def cohesion(self,p):
        return float(np.interp(p,self.table[:,0],self.table[:,1]))

    def segments(self):
        yield -math.inf,self.table[0,0],self.table[0,1],0.
        for (p,c),(p1,c1) in zip(self.table[:-1],self.table[1:]):
            h=(c1-c)/(p1-p)
            yield p,p1,c-h*p,h
        yield self.table[-1,0],math.inf,self.table[-1,1],0.

    def principal(self,trial,p):
        cohesion=self.cohesion(p)
        scale=max(np.max(abs(trial)),np.max(abs(self.r*cohesion+self.fixed)),1e-15)
        tol=1e-9*scale
        if np.max(self.a@trial-self.r*cohesion-self.fixed)<=tol:
            return trial.copy(),0.,()
        candidates=[]
        for indices,a,b,inverse in self.active:
            rhs=self.fixed[indices];r=self.r[indices]
            for lo,hi,intercept,slope in self.segments():
                at_p=intercept+slope*p
                lam0=inverse@(a@trial-r*at_p-rhs)
                gamma=inverse@r*slope
                plastic0=b@lam0;plastic1=b@gamma
                aa=1.-2/3*(plastic1@plastic1)
                bb=4/3*(plastic0@plastic1)
                cc=-2/3*(plastic0@plastic0)
                if abs(aa)<1e-13:
                    roots=[] if abs(bb)<1e-30 else [-cc/bb]
                else:
                    disc=bb*bb-4*aa*cc
                    if disc<0.:
                        continue
                    # Stable quadratic roots, including a zero double root.
                    q=-.5*(bb+math.copysign(math.sqrt(disc),bb))
                    roots=[q/aa,cc/q] if q!=0. else [0.]
                for dp in roots:
                    if dp<0. or not lo-1e-12<=p+dp<=hi+1e-12:
                        continue
                    lam=lam0-gamma*dp
                    if np.min(lam)<-1e-10*max(np.max(abs(lam)),1e-15):
                        continue
                    returned=trial-self.material.Dp@b@lam
                    c=self.cohesion(p+dp)
                    if np.max(self.a@returned-self.r*c-self.fixed)>10*tol:
                        continue
                    if (np.diff(returned)<-10*tol).any():
                        continue  # ascending principal order from eigh
                    actual_dp=math.sqrt(2/3*np.sum((b@lam)**2))
                    if abs(dp-actual_dp)>1e-10*max(1.,dp):
                        continue
                    candidates.append((dp,returned,tuple(indices)))
        if not candidates:
            raise ValueError("no admissible all-nine-plane return")
        dp,stress,indices=min(candidates,key=lambda row:row[0])
        return stress,dp,indices

    def update(self,strain,initial=None):
        initial=np.zeros(7) if initial is None else np.asarray(initial)
        trial=self.material.D6()@(np.asarray(strain)-initial[1:])
        eigenvalues,rotation=np.linalg.eigh(to_tensor(trial))
        returned,dp,indices=self.principal(eigenvalues,initial[0])
        stress=to_vec(rotation@np.diag(returned)@rotation.T)
        plastic=np.linalg.solve(self.material.D6(),trial-stress)
        return stress,np.r_[initial[0]+dp,initial[1:]+plastic],indices
