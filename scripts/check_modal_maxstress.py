"""Compare cyclic modal MAXS invariants, whose selected phase is arbitrary.

CalculiX arpackcs.c samples 360 phases and saves the tensor at the largest
absolute principal stress as MSTRESS, with that magnitude in MAG. The tensor
at the maximizing phase is not unique. Compare MAG at every node and mode,
check its consistency with the saved tensor, and retain geometry/eigenvalue/
mode/normalization checks. This is restricted to segmenttemp.frd by the caller.
"""
from pathlib import Path
import re

import numpy as np


def read(path):
    lines = Path(path).read_text().splitlines()
    starts = [i for i,line in enumerate(lines) if line.lstrip().startswith("1PSTEP")]
    if not starts:
        raise ValueError("missing modal frames")
    prefix = [line for line in lines[:starts[0]] if not re.match(r"^ *1U",line)]
    result = []
    for first,last in zip(starts,starts[1:]+[len(lines)]):
        block = lines[first:last]
        metadata = {}
        for key in ("1PMODE","1PHID","1PGM","1PGK","100CL"):
            values = [line.split()[1:] for line in block if line.lstrip().startswith(key)]
            if len(values) != 1:
                raise ValueError("incomplete modal metadata")
            metadata[key] = values[0]
        count = int(metadata["100CL"][2])
        labels = [line.split()[1] for line in block if line.startswith(" -5")]
        if labels != ["SXX","SYY","SZZ","SXY","SYZ","SZX","MAG"]:
            raise ValueError("unexpected MAXS component labels")
        header = [line.split()[1:] for line in block if line.startswith(" -4")]
        if header != [["MSTRESS","7","1"]]:
            raise ValueError("expected one seven-component MSTRESS field")
        active = False;ended = False;records = []
        for line in block:
            if line.startswith(" -4"):
                active = True
            elif active and line.startswith(" -1"):
                records.append([int(line[3:13]),*[float(line[i:i+12]) for i in range(13,len(line),12) if line[i:i+12].strip()]])
            elif active and line.startswith(" -2"):
                if not records:
                    raise ValueError("orphan continuation record")
                records[-1].extend(float(line[i:i+12]) for i in range(13,len(line),12) if line[i:i+12].strip())
            elif active and line.startswith(" -3"):
                active = False;ended = True
        if active or not ended or len(records) != count or any(len(row) != 8 for row in records):
            raise ValueError("incomplete MAXS field")
        field = np.array(records,dtype=float)
        if not np.isfinite(field).all() or len(set(field[:,0])) != count:
            raise ValueError("nonfinite or duplicate MAXS node")
        if np.any(field[:,0] < 1) or np.any(field[:,0] != field[:,0].astype(int)):
            raise ValueError("invalid MAXS node")
        tensors = np.zeros((count,3,3))
        for k,(i,j) in enumerate(((0,0),(1,1),(2,2),(0,1),(1,2),(0,2))):
            tensors[:,i,j] = tensors[:,j,i] = field[:,k+1]
        magnitude = np.max(abs(np.linalg.eigvalsh(tensors)),axis=1)
        if np.any(field[:,7] < 0) or not np.allclose(magnitude,field[:,7],rtol=5e-5,atol=0.):
            raise ValueError("MAG is inconsistent with the saved tensor")
        result.append((metadata,field))
    return prefix,result


def check(output, reference):
    geometry,actual = read(output)
    expected_geometry,expected = read(reference)
    if geometry != expected_geometry or len(actual) != len(expected):
        raise ValueError("modal geometry or frame count changed")
    maximum = 0.
    for (meta,field),(refmeta,reffield) in zip(actual,expected):
        for key in ("1PMODE","1PHID"):
            if meta[key] != refmeta[key]:
                raise ValueError("modal identity changed")
        for key in ("1PGM","1PGK"):
            a,b = float(meta[key][0]),float(refmeta[key][0])
            if not np.isfinite([a,b]).all() or min(a,b) <= 0 or abs(a-b) > 1e-6*abs(b):
                raise ValueError("modal eigenvalue or normalization changed")
        a,b = meta["100CL"],refmeta["100CL"]
        if a[:1]+a[2:] != b[:1]+b[2:] or not np.isfinite([float(a[1]),float(b[1])]).all() or abs(float(a[1])-float(b[1])) > 1e-6*abs(float(b[1])):
            raise ValueError("modal frequency or frame header changed")
        if not np.array_equal(field[:,0],reffield[:,0]):
            raise ValueError("modal node identities changed")
        if not np.allclose(field[:,7],reffield[:,7],rtol=1e-4,atol=0.):
            raise ValueError("modal maximum principal stress changed")
        nonzero = reffield[:,7] > 0
        maximum = max(maximum,float(np.max(abs(field[nonzero,7]-reffield[nonzero,7])/reffield[nonzero,7],initial=0.)))
    return f"{len(actual)} MAXS frames; every nodal MAG matches reference within {maximum:.3g} relative"
