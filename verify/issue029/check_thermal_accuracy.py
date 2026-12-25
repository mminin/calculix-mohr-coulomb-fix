#!/usr/bin/env python3
"""Assess upstream beamt6 against independent stress-free thermal expansion.

Initially T=1000. Cooling to T=0 and reheating with a ramp gives uniform T,
u=alpha*(T-1000)*(x-(1,0,0)), and zero stress. All prescribed mechanical
constraints admit this affine motion. Compare with model-defined thermal scales
at 1e-8, including the zero-stress fields; retain strict serial-comparison flags
separately. This restricted analytic control does not qualify the full MT suite.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np
from compare_fields import read_fields

INPUT_SHA='09f9b25fbee918813d85a93105eabe57d2a730fc214005057a71ac6e26436846'
ALPHA,TINITIAL,E,NU=12e-6,1000.,210000.,.3


def model(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=INPUT_SHA:
        raise ValueError('unsupported input; expected the pinned upstream beamt6 deck')
    coordinates={};active=False
    for line in path.read_text().splitlines():
        if line.startswith('*'):
            active=line.strip().upper()=='*NODE'
        elif active and line.strip():
            row=line.split(',');coordinates[int(row[0])]=np.array(list(map(float,row[1:4])))
    if sorted(coordinates)!=list(range(1,262)):raise ValueError('unexpected thermal-control nodes')
    return coordinates,[(element,ip) for element in range(1,33) for ip in range(1,9)]


def assess(blocks,coordinates,stress_ids):
    ids=sorted(coordinates);positions=np.array([coordinates[i] for i in ids])-np.array([1.,0.,0.])
    scales=dict(displacements=ALPHA*TINITIAL*float(abs(positions).max()),
                temperatures=TINITIAL,stresses=E*ALPHA*TINITIAL/(1-2*NU))
    if min(scales.values())<=0:raise ValueError('invalid physical thermal scales')
    expected={(kind,time) for kind in scales for time in (1.,1.5,2.)};seen=set();result=[]
    for title,identifiers,values in blocks:
        kind=next((k for k in scales if title.startswith(k)),None)
        match=re.search(r' and time (\S+)$',title)
        if kind is None or match is None:raise ValueError('unsupported thermal-control field')
        time=float(match[1]);key=(kind,time)
        if key not in expected or key in seen:raise ValueError('unexpected or duplicate thermal field/time')
        seen.add(key);temperature=0. if time==1. else TINITIAL*(time-1.)
        if kind=='stresses':
            expected_ids=stress_ids;target=np.zeros((len(stress_ids),6))
        else:
            expected_ids=[(i,) for i in ids]
            target=np.full((len(ids),1),temperature) if kind=='temperatures' else ALPHA*(temperature-TINITIAL)*positions
        if identifiers!=expected_ids or values.shape!=target.shape or not np.isfinite(values).all():
            raise ValueError('thermal-control identifiers, shape or finite values differ')
        error=float(abs(values-target).max());scaled=error/scales[kind]
        result.append(dict(quantity=kind,time=time,rows=len(identifiers),maximum_absolute_error=error,
                           physical_scale=scales[kind],normalized_error=scaled,passed=scaled<=1e-8))
    if seen!=expected:raise ValueError('missing analytic thermal-control fields')
    return result


def check(inp,dat):
    coords,stress_ids=model(inp);blocks,unassessed=read_fields(dat)
    if unassessed:raise ValueError('unassessed thermal-control quantity')
    return assess(blocks,coords,stress_ids)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input',type=Path);parser.add_argument('dat',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();fields=check(args.input,args.dat)
    report=dict(scope=__doc__,input_sha256=hashlib.sha256(args.input.read_bytes()).hexdigest(),
                dat_sha256=hashlib.sha256(args.dat.read_bytes()).hexdigest(),fields=fields,
                passed=all(x['passed'] for x in fields),qualification='Analytic beamt6 control only; complete MT qualification remains open.')
    with args.output.open('x') as f:f.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print('PASS' if report['passed'] else 'FAIL', 'analytic thermal expansion')
    raise SystemExit(0 if report['passed'] else 1)
