#!/usr/bin/env python3
"""Generate admissible returns using 80-digit potential derivatives.

Requires mpmath==1.3.0 only for fixture generation. Native verification reads the
committed fixture and needs no additional precision library. Principal stresses
are tension positive and descending; pair names identify the nearly equal pair.
"""
import argparse
import json
from pathlib import Path
import math
import numpy as np


def generate(caps_only=False):
    import mpmath as mp
    mp.mp.dps=80
    E,nu,phi_degrees,psi_degrees,cohesion,ratio=30e9,.25,68.7171,15.,1.833498e6,.2840254
    phi=mp.radians(mp.mpf(str(phi_degrees)));psi=mp.radians(mp.mpf(str(psi_degrees)))
    eccentricity=(3-mp.sin(phi))/(3+mp.sin(phi));rc=(3-mp.sin(phi))/(6*mp.cos(phi))
    smoothing=mp.mpf('.1')*mp.mpf(str(cohesion))*mp.tan(psi)
    def potential(s,cap=False):
        mean=sum(s)/3;dev=[x-mean for x in s];q=mp.sqrt(mp.mpf('1.5')*sum(x*x for x in dev))
        c3=mp.mpf('4.5')*sum(x**3 for x in dev)/q**3
        theta=mp.acos(max(-mp.mpf(1),min(mp.mpf(1),c3)))/3;ct=mp.cos(theta)
        ecc=mp.mpf('.6') if cap else eccentricity
        ell=(4*(1-ecc**2)*ct**2+(2*ecc-1)**2)/(2*(1-ecc**2)*ct+(2*ecc-1)*mp.sqrt(4*(1-ecc**2)*ct**2+5*ecc**2-4*ecc))
        smooth=mp.mpf('.1')*mp.mpf(str(cohesion))*mp.mpf(str(ratio)) if cap else smoothing
        radial=mp.mpf(1)/3 if cap else rc
        return mp.sqrt(smooth*smooth+(radial*ell*q)**2)+mean*(1 if cap else mp.tan(psi))
    def gradient(stress,cap=False):
        return [float(mp.diff(lambda x:potential([x if j==i else mp.mpf(str(stress[j])) for j in range(3)],cap),mp.mpf(str(stress[i])))) for i in range(3)]
    D=E*nu/((1+nu)*(1-2*nu))*np.ones((3,3))+E/(1+nu)*np.eye(3)
    sine=math.sin(math.radians(phi_degrees));k=(1+sine)/(1-sine);term=2*cohesion*math.sqrt(k)
    cases=[]
    for pair in (() if caps_only else ('s2_s3','s1_s2')):
        high=.4e6;low=k*high-term
        for gap in (1e4,100.,1.,.01,.0001):
            returned=[high,low+gap if pair=='s2_s3' else high-gap,low]
            g=gradient(returned)
            for multiplier in (1e-4,.01,.1,1.):
                trial=np.array(returned)+D@(multiplier*np.array(g))
                cases.append(dict(pair=pair,gap=gap,multiplier=multiplier,stress=returned,gradient=g,trial=trial.tolist()))
    if caps_only:
        cap=mp.mpf(str(cohesion))*mp.mpf(str(ratio));km=(1+mp.sin(phi))/(1-mp.sin(phi))
        for active in ('cap','both'):
            low=mp.mpf('-1000000') if active=='cap' else km*cap-2*mp.mpf(str(cohesion))*mp.sqrt(km)
            for gap in (1e4,100.,1.,.01,.0001):
                returned=[cap,cap-mp.mpf(str(gap)),low];g,gt=gradient(returned),gradient(returned,True)
                multipliers=[(0.,1e-4),(0.,.01),(0.,.1),(0.,1.)] if active=='cap' else [(1e-4,1e-4),(.01,.001),(.001,.01),(.1,.1),(1.,1.)]
                stress=np.array([float(v) for v in returned])
                for lm,lt in multipliers:
                    trial=stress+D@(lm*np.array(g)+lt*np.array(gt))
                    cases.append(dict(active=active,pair='s1_s2',gap=gap,multiplier=lm,cap_multiplier=lt,stress=stress.tolist(),gradient=g,cap_gradient=gt,trial=trial.tolist()))
    return dict(scope=__doc__,precision_digits=80,potential='Abaqus invariant Menetrey-Willam form; independently differentiated, no native calls.',material=dict(E=E,nu=nu,phi=phi_degrees,psi=psi_degrees,c=cohesion,ratio=ratio,eps=.1),cases=cases)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('output',type=Path);parser.add_argument('--caps-only',action='store_true');args=parser.parse_args()
    with args.output.open('x') as f:json.dump(generate(args.caps_only),f,indent=2);f.write('\n')
