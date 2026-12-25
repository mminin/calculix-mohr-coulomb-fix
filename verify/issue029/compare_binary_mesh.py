#!/usr/bin/env python3
"""Assess generated little-endian, dense-node, mesh-only binary refinement FRD.

Native frd.c/readfrd.c use int32 IDs, float32/64 coordinate triples and int32
element headers/connectivity. Preserve all identities and topology. Compare
coordinates as a physical length field, excluding IDs. Result datasets and
other encodings require separate assessment; this never qualifies the full MT
suite or fields evaluated on a changed mesh.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import numpy as np

WIDTHS={1:8,2:6,3:4,4:20,5:15,6:10,7:3,8:6,9:4,10:8,11:2,12:3}


def exact(stream,count):
    data=stream.read(count)
    if len(data)!=count:raise ValueError('truncated binary mesh')
    return data


def read_mesh(path):
    with path.open('rb') as stream:
        while True:
            line=stream.readline()
            if not line:raise ValueError('missing binary node header')
            if line.startswith(b'    2C'):break
            if not line.startswith((b'    1U',b'    1C')):
                raise ValueError('unexpected binary mesh prefix')
        fields=line.split()
        if len(fields)!=3 or fields[2] not in (b'2',b'3'):
            raise ValueError('expected binary float32/64 node block')
        count=int(fields[1]);scalar='<f4' if fields[2]==b'2' else '<f8'
        dtype=np.dtype([('id','<i4'),('xyz',scalar,(3,))])
        if count<=0 or count*dtype.itemsize>path.stat().st_size:
            raise ValueError('invalid binary node count')
        nodes=np.frombuffer(exact(stream,count*dtype.itemsize),dtype=dtype)
        # Generated refinement meshes use dense ascending IDs. This also rejects
        # the wrong byte order, which could otherwise turn doubles into tiny values.
        if not np.array_equal(nodes['id'],np.arange(1,count+1)) or not np.isfinite(nodes['xyz']).all():
            raise ValueError('invalid dense node IDs, byte order or coordinates')
        line=stream.readline();fields=line.split()
        if len(fields)!=3 or fields[0]!=b'3C' or fields[2]!=b'2':
            raise ValueError('missing binary int32 element block')
        number=int(fields[1]);elements=[];ids=set()
        if number<=0 or number*24>path.stat().st_size:raise ValueError('invalid binary element count')
        for _ in range(number):
            identity,kind,group,material=struct.unpack('<4i',exact(stream,16))
            if identity<=0 or identity in ids or kind not in WIDTHS:
                raise ValueError('invalid element identity or type')
            ids.add(identity);width=WIDTHS[kind];connectivity=struct.unpack(f'<{width}i',exact(stream,4*width))
            if any(n<=0 or n>count for n in connectivity):raise ValueError('element references an invalid node')
            elements.append((identity,kind,group,material,*connectivity))
        if stream.read().strip()!=b'9999':
            raise ValueError('expected mesh-only EOF; datasets/trailing data require separate assessment')
    return nodes['xyz'].astype(float),tuple(elements)


def compare(actual,reference):
    x,mesh=read_mesh(actual);y,refmesh=read_mesh(reference)
    if x.shape!=y.shape or mesh!=refmesh:
        raise ValueError('binary mesh node count or element identities/topology differ')
    error=float(abs(x-y).max());scale=float(abs(y).max())
    axes=[dict(component=c, error=float(abs(x[:,i]-y[:,i]).max()),
               scale=float(abs(y[:,i]).max())) for i,c in enumerate('XYZ')]
    for axis in axes:axis['passed']=axis['error']<=1e-12+1e-6*axis['scale']
    return dict(nodes=len(x),elements=len(mesh),maximum_coordinate_error=error,
                reference_coordinate_scale=scale,coordinate_checks=axes,
                passed=all(axis['passed'] for axis in axes))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actual',type=Path);parser.add_argument('reference',type=Path);parser.add_argument('output',type=Path)
    args=parser.parse_args();report=dict(scope=__doc__,byte_order='little',files=[],
        coordinate_tolerance='1e-12 absolute + 1e-6 of reference coordinate maximum; all identities/topology exact',
        qualification='OPEN: generated mesh-only binary refinement assessment, not full MT qualification.')
    references=sorted(args.reference.glob('*.rfn.frd'))
    report['extra_actual_files']=sorted({f.name for f in args.actual.glob('*.rfn.frd')}-{f.name for f in references})
    for ref in references:
        actual=args.actual/ref.name;entry=dict(file=ref.name);report['files'].append(entry)
        try:
            entry.update(actual_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest())
            entry.update(compare(actual,ref))
        except (OSError,ValueError,struct.error) as error:entry.update(passed=False,error=str(error))
    report['supported_meshes_match']=bool(references) and not report['extra_actual_files'] and all(e['passed'] for e in report['files'])
    with args.output.open('x') as f:f.write(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(json.dumps({k:report[k] for k in ('supported_meshes_match','extra_actual_files')},indent=2))
    raise SystemExit(0 if report['supported_meshes_match'] else 1)


if __name__=='__main__':main()
