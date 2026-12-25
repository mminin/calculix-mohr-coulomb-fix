#!/usr/bin/env python3
"""Audit the native average-force scale of a small-strain CPE8 Newton capture.

Reintegrates captured stresses using CalculiX's plane-strain brick shape routine;
this is a native force-decomposition audit, not independent element verification.
The region is selected by expanded-element centroid (xmin xmax ymin ymax).
No solver run, input, material state, convergence rule or installed binary changes.
"""
import argparse
import ctypes as ct
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from newton_stall import Snapshot


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def audit(snapshot, source, output, region, native_average, history_average):
    if not (np.isfinite([*region, native_average, history_average]).all()
            and native_average > 0 and history_average > 0
            and region[0] < region[1] and region[2] < region[3]):
        raise ValueError('finite ordered region and positive force scales required')
    output.mkdir(parents=True, exist_ok=False)
    s = Snapshot(snapshot)
    m = s.meta
    if m['mt'] != 4 or m['mint'] != 27:
        raise ValueError('only fully integrated small-strain CPE8 captures supported')
    co = s.read('co', (m['nk'], 3))
    offsets = s.read('ipkon', dtype=s.integer)
    active = np.flatnonzero(offsets >= 0)
    labels = s.read('lakon', dtype='S8')
    if not len(active) or not all(labels[e].startswith(b'C3D20') and labels[e][6:7] == b'E'
                                  for e in active):
        raise ValueError('expected only active expanded plane-strain CPE8 elements')
    connectivity = s.read('kon', dtype=s.integer)
    kon = np.ascontiguousarray([connectivity[offsets[e]:offsets[e]+20] for e in active], dtype=np.int32)
    if kon.min() < 1 or kon.max() > m['nk']:
        raise ValueError('invalid captured connectivity')
    stress = np.ascontiguousarray(s.read('sti', (m['ne'], m['mint'], 6))[active])
    force = np.zeros((len(active), 20, 3))
    helper = Path(__file__).with_name('element_forces.f90')
    shape = source/'shape20h_pl.f'
    lib = output/'element-forces.so'
    command = ['gfortran', '-shared', '-fPIC', '-O2', str(helper), str(shape), '-o', str(lib)]
    subprocess.run(command, check=True)
    function = ct.CDLL(str(lib)).captured_forces_
    arr = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
    ints = np.ctypeslib.ndpointer(dtype=np.int32, flags='C_CONTIGUOUS')
    function.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_int), ints, arr, arr, arr,
                        ct.POINTER(ct.c_int)]
    # A constant-stress brick must balance translation and reproduce the
    # exact affine virtual work, independently of the captured run.
    corners = np.array([[-1,-1,-1],[1,-1,-1],[1,1,-1],[-1,1,-1],
                        [-1,-1,1],[1,-1,1],[1,1,1],[-1,1,1]], dtype=float)
    edges = [(0,1),(1,2),(2,3),(3,0),(4,5),(5,6),(6,7),(7,4),
             (0,4),(1,5),(2,6),(3,7)]
    control_co = np.ascontiguousarray(np.vstack([corners, [(corners[i]+corners[j])/2
                                                        for i,j in edges]])*[1,1.5,.1])
    control_kon = np.arange(1,21,dtype=np.int32).reshape(1,20)
    control_stress = np.tile([2.,3.,5.,.7,0.,0.], (1,27,1))
    control_force = np.zeros((1,20,3))
    info = ct.c_int()
    function(ct.byref(ct.c_int(1)), ct.byref(ct.c_int(20)), control_kon,
             control_co, control_stress, control_force, ct.byref(info))
    exact_work = 1.2*np.array([[2.,.7,0.],[.7,3.,0.],[0.,0.,5.]])
    balance_error = float(np.max(abs(control_force.sum(axis=1))))
    work_error = float(np.max(abs(control_co.T@control_force[0]-exact_work)))
    if info.value or max(balance_error,work_error)>1e-12:
        raise ValueError('constant-stress balance/affine virtual-work control failed')
    function(ct.byref(ct.c_int(len(active))), ct.byref(ct.c_int(m['nk'])),
             kon, co, stress, force, ct.byref(info))
    if info.value or not np.isfinite(force).all():
        raise ValueError('invalid quadrature geometry or nonfinite element forces')
    xy = co[kon-1, :2].mean(axis=1)
    selected = ((xy[:, 0] >= region[0]) & (xy[:, 0] <= region[1]) &
                (xy[:, 1] >= region[2]) & (xy[:, 1] <= region[3]))
    if not selected.any() or selected.all():
        raise ValueError('region must select a nonempty proper subset')
    absolute = abs(force)
    reconstructed = float(absolute.mean())
    error = abs(reconstructed/native_average-1)
    if error > 1e-6:
        raise ValueError(f'capture does not reproduce recorded native average: {error:g}')
    regions = {}
    for label, mask in [('all', np.ones(len(active), dtype=bool)), ('region', selected), ('outside', ~selected)]:
        f = absolute[mask]
        regions[label] = dict(elements=int(mask.sum()), mean_absolute_component=float(f.mean()),
                             mean_absolute_xy_component=float(f[:, :, :2].mean()),
                             sum_absolute_components=float(f.sum()),
                             component_absolute_sums=f.sum(axis=(0, 1)).tolist(),
                             maximum_absolute_component=float(f.max()))
    result = dict(scope=__doc__, capture_metadata=m, region_bounds=region,
                  analytical_control=dict(volume=1.2,net_force_error=balance_error,
                                          affine_virtual_work_error=work_error),
                  native_average=native_average, history_average=history_average,
                  reconstructed_average=reconstructed, reproduction_relative_error=error,
                  history_over_current=history_average/native_average,
                  out_of_plane_fraction=float(absolute[:, :, 2].sum()/absolute.sum()),
                  global_over_region_xy_average=reconstructed/regions['region']['mean_absolute_xy_component'],
                  regions=regions, compile_command=command,
                  shape_source_sha256=sha(shape), helper_sha256=sha(helper),
                  capture_sha256={p.name: sha(p) for p in s.path.iterdir()
                                  if p.name in ('meta.json', 'co.bin', 'kon.bin', 'ipkon.bin', 'lakon.bin', 'sti.bin')},
                  interpretation='Decomposition only. These are unassembled element-force magnitudes, not applied loads or accepted equilibrium. Does not establish a replacement tolerance or prove continuation/capacity.')
    (output/'results.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--region', type=float, nargs=4, required=True)
    parser.add_argument('--native-average', type=float, required=True,
                        help='recorded instantaneous average at exactly the captured stress state')
    parser.add_argument('--history-average', type=float, required=True)
    args = parser.parse_args()
    result = audit(args.snapshot.resolve(), args.source.resolve(), args.output.resolve(),
                   args.region, args.native_average, args.history_average)
    print(json.dumps({k: result[k] for k in ('reproduction_relative_error', 'out_of_plane_fraction',
                                            'history_over_current', 'global_over_region_xy_average')}, indent=2))
