#!/usr/bin/env python3
"""Verify native returns of independently constructed admissible trial stresses.

For each fixture, sigma_trial = sigma_return + D * sum(lambda * grad(G)) has a
known admissible solution with MC, cap or both surfaces active. Check complete
stress/plastic state and optionally rotations and consistent tangents. A cutback
is a failure except in explicit old-code negative-control mode. These are local
material tests; they do not establish a remedy for the global excavation stall.
"""
import argparse
import ctypes as ct
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from abaqus_mc_point import NativeAbaqusMC
ROOT=Path(__file__).resolve().parents[2]


def packed(tensor):
    return np.array([tensor[0,0],tensor[1,1],tensor[2,2],tensor[0,1],tensor[0,2],tensor[1,2]])


def load_fixture(path):
    fixture=json.loads(path.read_text());m=fixture['material'];E,nu=m['E'],m['nu']
    if not fixture['cases'] or not np.isfinite(list(m.values())).all() or E<=0 or not -1<nu<.5 or min(m['c'],m['ratio'],m['eps'])<=0 or not 0<m['phi']<90:raise ValueError('invalid fixture material or empty cases')
    D=E*nu/((1+nu)*(1-2*nu))*np.ones((3,3))+E/(1+nu)*np.eye(3)
    sine=math.sin(math.radians(m['phi']));cosine=math.cos(math.radians(m['phi']))
    for case in fixture['cases']:
        stress,trial,g=(np.array(case[k]) for k in ('stress','trial','gradient'));lam=case['multiplier'];lt=case.get('cap_multiplier',0.);gt=np.array(case.get('cap_gradient',[0.,0.,0.]))
        if not np.isfinite(np.r_[stress,trial,g,gt,lam,lt]).all() or min(lam,lt)<0 or lam+lt<=0 or not np.all(np.diff(stress)<0):raise ValueError('invalid constructed case')
        force=((1+sine)*stress[0]+(sine-1)*stress[2])/(2*cosine)-m['c']
        cap=stress[0]-m['ratio']*m['c'];residual=stress+D@(lam*g+lt*gt)-trial;tol=1e-7*m['c']
        if (abs(force)>tol if lam>0 else force>tol) or (abs(cap)>tol if lt>0 else cap>tol) or max(abs(residual))>1e-13*max(m['c'],max(abs(trial))):raise ValueError('fixture does not satisfy constructed return equations')
        if abs(sum(g)-math.tan(math.radians(m['psi'])))>1e-12:raise ValueError('fixture flow trace is inconsistent')
        if lt>0 and abs(sum(gt)-1)>1e-12:raise ValueError('fixture cap-flow trace is inconsistent')
    return fixture,D


def rotations(enabled):
    result=[('identity',np.eye(3))]
    if enabled:
        c,s=math.cos(.7),math.sin(.7);axis=np.array([1.,2.,3.]);axis/=np.linalg.norm(axis);x,y,z=axis;cross=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
        result += [('xy45',np.array([[2**-.5,-2**-.5,0],[2**-.5,2**-.5,0],[0,0,1]])),('axis123',c*np.eye(3)+(1-c)*np.outer(axis,axis)+s*cross)]
    return result



def admissibility_controls(native,material,fixture):
    """Active surfaces require equality, as well as inactive inequalities."""
    m=material;sine=math.sin(math.radians(m['phi']));cosine=math.cos(math.radians(m['phi']))
    af=np.array([[(1+sine)/(2*cosine),0.,(sine-1)/(2*cosine)],[1.,0.,0.]])
    cap=m['ratio']*m['c'];k=(1+sine)/(1-sine)
    high=.4e6;mc=np.array([high,high-1e4,k*high-2*m['c']*math.sqrt(k)]);tension=np.array([cap,0.,-1e6]);low=k*cap-2*m['c']*math.sqrt(k);corner=np.array([cap,(cap+low)/2,low])
    choices=[('MC active equality',1,mc,True),('cap active equality',2,tension,True),
             ('two active equalities',3,corner,True),
             ('MC active residual',1,mc+np.array([1.,0.,0.]),False),
             ('cap active residual',2,tension-np.array([1.,0.,0.]),False),
             ('two-active MC residual',3,corner+np.array([0.,0.,1.]),False)]
    function=native.lib.llt_mwadm_;arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');integer=ct.POINTER(ct.c_int);real=ct.POINTER(ct.c_double)
    function.argtypes=[arr,integer,integer,integer,arr,real,real,real,real,integer]
    results=[]
    for label,active,stress,expected in choices:
        x=np.r_[stress,.01,.003];n=ct.c_int(2 if active==3 else 1);which=ct.c_int(active);enabled=ct.c_int(1);coh=ct.c_double(m['c']);st=ct.c_double(cap);tol=ct.c_double(1e-9*m['c']);minimum=ct.c_double(-1e-16);accepted=ct.c_int()
        function(x,ct.byref(n),ct.byref(which),ct.byref(enabled),af,ct.byref(coh),ct.byref(st),ct.byref(tol),ct.byref(minimum),ct.byref(accepted))
        if expected and accepted.value!=1:raise ValueError('known admissible active set was rejected')
        results.append(dict(control=label,expected_acceptance=expected,native_acceptance=bool(accepted.value),passed=bool(accepted.value)==expected))
    return results


def check(library,output,rotate=False,tangents=False,negative=False,fixture_path=None):
    fixture_path=fixture_path or ROOT/'tests/data/issue024-constructed-returns.json';fixture,D=load_fixture(fixture_path);m=fixture['material'];inverse=np.linalg.inv(D)
    for name in ('CCX_MC_TCUT','CCX_MC_TCUT_RATIO','CCX_MC_SOFT_TANGENT'):os.environ.pop(name,None)
    os.environ['CCX_MC_TCUT_RATIO']=str(m['ratio'])
    native=NativeAbaqusMC(library,m['psi']);report=dict(scope=__doc__,library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),fixture_sha256=hashlib.sha256(fixture_path.read_bytes()).hexdigest(),negative_control=negative,runs=[],passed=False)
    try:
        for index,case in enumerate(fixture['cases']):
            for label,Q in rotations(rotate):
                strain=packed(Q@np.diag(inverse@case['trial'])@Q.T);expected_stress=packed(Q@np.diag(case['stress'])@Q.T);plastic=case['multiplier']*np.array(case['gradient'])+case.get('cap_multiplier',0.)*np.array(case.get('cap_gradient',[0.,0.,0.]));expected_epl=packed(Q@np.diag(plastic)@Q.T);expected_state=np.r_[math.sqrt(2/3*float(plastic@plastic)),expected_epl]
                stress,state,tangent,cut=native.update(strain,np.zeros(7));row=dict(case=index,pair=case['pair'],gap=case['gap'],multiplier=case['multiplier'],rotation=label,native_cut=cut);report['runs'].append(row)
                if not np.isfinite(cut) or cut<=0:raise ValueError('invalid native cutback flag')
                if cut<1:
                    row['classification']='cutback';continue
                if not all(np.isfinite(a).all() for a in (stress,state,tangent)):raise ValueError('nonfinite native return')
                stress_error=float(max(abs(stress-expected_stress))/max(m['c'],max(abs(expected_stress))));state_error=float(max(abs(state-expected_state))/max(1e-12,max(abs(expected_state))))
                row.update(stress_relative_error=stress_error,plastic_state_relative_error=state_error)
                if stress_error>1e-7 or state_error>1e-7:raise ValueError('native return differs from known stress/plastic state')
                if tangents and case['pair']=='s1_s2' and case['gap'] in (1e4,100.,1.) and (case['multiplier']==.01 or case['multiplier']==0 and case.get('cap_multiplier')==.01) and label=='identity':
                    columns=[];h=1e-9
                    for direction in np.eye(6)*h:
                        plus=native.update(strain+direction,np.zeros(7));minus=native.update(strain-direction,np.zeros(7))
                        if min(plus[-1],minus[-1])<1:raise ValueError('tangent perturbation requested a cutback')
                        columns.append((plus[0]-minus[0])/(2*h))
                    finite=np.array(columns).T;finite[:,3:]/=2;error=float(abs(finite-tangent).max()/m['E']);row['tangent_error_over_E']=error
                    if error>2e-6:raise ValueError('native tangent fails finite differences')
                row['classification']='known_return_matches'
        checks=admissibility_controls(native,m,fixture);report['active_surface_controls']=checks
        count=sum(x['classification']=='cutback' for x in report['runs']);report.update(cutbacks=count,passed=(count>0 if negative else count==0 and all(x['passed'] for x in checks)),classification='old_cutback_observed' if negative and count else 'admissible_return_rejected' if count else 'all_constructed_returns_accurate')
        if not report['passed']:raise ValueError('old failure not observed' if negative else 'native cutback for an admissible return')
    finally:
        with output.open('x') as f:f.write(json.dumps(report,indent=2)+'\n')
    print(f'{len(report["runs"])} controls; {count} cutbacks; '+report['classification'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('library',type=Path);parser.add_argument('output',type=Path);parser.add_argument('--rotations',action='store_true');parser.add_argument('--tangents',action='store_true');parser.add_argument('--expect-cutbacks',action='store_true');parser.add_argument('--fixture',type=Path);args=parser.parse_args();check(args.library.resolve(),args.output.resolve(),args.rotations,args.tangents,args.expect_cutbacks,args.fixture)
