"""DaDeppo clamped-hinged arch against the official Abaqus published curve.

Optional, about one minute per solver. Uses 240 C3D8I cells (120 along the
arc, two through its thickness), with the published section and material.
The reference is digitized from Figure 7; its finite graphical precision
sets the curve tolerance. This continuum discretization differs from B31H.

python3 benchmarks/riks_arch.py WORK patched=CCX [before=PATCH_0009_CCX]
"""
import json
import os
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage
from riks import accepted, history, nodal_output
from tunnel import frd_blocks

REFERENCE = os.path.join(os.path.dirname(__file__), "data", "riks-arch-published.json")


def deck(n=120, arc=20., total=10000.):
    thickness=2.289428295
    def node(i,j,k): return (3*i+j)*2+k+1
    lines=['*NODE,NSET=NALL']
    for i,theta in enumerate(np.linspace(np.deg2rad(-17.5),np.deg2rad(197.5),n+1)):
        for j in range(3):
            radius=100.+(j-1)*thickness/2
            for k in range(2):
                lines += [f'{node(i,j,k)},{radius*np.cos(theta):.15g},{radius*np.sin(theta):.15g},{k}']
    lines += ['*ELEMENT,TYPE=C3D8I,ELSET=EALL']
    e=0
    for i in range(n):
        for j in range(2):
            e+=1
            nodes=[node(i,j,0),node(i,j+1,0),node(i+1,j+1,0),node(i+1,j,0),node(i,j,1),node(i,j+1,1),node(i+1,j+1,1),node(i+1,j,1)]
            lines += [str(e)+','+','.join(map(str,nodes))]
    monitor=node(n//2,1,0)
    lines += ['*NSET,NSET=APEX',str(monitor), '*MATERIAL,NAME=ELASTIC','*ELASTIC','1.e6,0.',
              '*SOLID SECTION,ELSET=EALL,MATERIAL=ELASTIC','*BOUNDARY','NALL,3,3,0.']
    for j in range(3):
        for k in range(2): lines += [f'{node(0,j,k)},1,2,0.']
    for k in range(2): lines += [f'{node(n,1,k)},1,2,0.']
    lines += ['*STEP,NLGEOM,INC=2000','*STATIC,RIKS',f'{arc},{total},.00001,{arc},9.5',
              '*CONTROLS,PARAMETERS=FIELD','1.e-7,1.e-5,,,1.e-8,1.e-10,1.e-5,1.e-7',
              '*CLOAD',f'{monitor},2,-50.',f'{monitor+1},2,-50.',
              '*NODE PRINT,NSET=APEX','U','*NODE FILE','U','*END STEP']
    return lines


def curve_error(H):
    """Distance of digitized points to the computed load/displacement polyline."""
    with open(REFERENCE) as source:
        data = json.load(source)
    reference = (np.asarray(data["pixels"])-data["zero_pixel"])*data["units_per_pixel"]
    scale = np.array([200., 1000.])
    path = np.column_stack((-H[:, 7], 100*H[:, 3]))/scale
    path = np.vstack((np.zeros(2), path))
    start, direction = path[:-1], np.diff(path, axis=0)
    length2 = np.einsum("ij,ij->i", direction, direction)
    distance = []
    for point in reference/scale:
        t = np.einsum("ij,ij->i", point-start, direction)/np.maximum(length2, 1e-300)
        closest = start+np.clip(t, 0., 1.)[:, None]*direction
        distance.append(np.linalg.norm(closest-point, axis=1).min())
    return max(distance)


def measure(directory, rc):
    H = history(directory)
    if rc != 0 or len(H) < 50 or H[-1, 3] < 9.5 or -H[-1, 7] < 200.:
        raise ValueError(f"incomplete collapse path: exit {rc}, {len(H)} states")
    rows, failed = accepted(directory)
    output = nodal_output(directory, node=int(H[0, 5]))
    if (len(rows) != len(H) or output.shape != (len(H), 3)
            or not np.array_equal(H[:, 1], np.arange(1, len(H)+1))
            or not (H[:, 0] == 1).all() or not (H[:, 5] == 363).all()
            or not np.isfinite(output).all() or np.abs(output-H[:, 6:9]).max() > 5e-5):
        raise ValueError("missing or inconsistent increment output")
    coordinates, blocks = frd_blocks(os.path.join(directory, "job.frd"))
    nodes = sorted(coordinates)
    previous = np.zeros((len(nodes), 3))
    previous_arc = 0.
    for i, row in enumerate(H):
        field = blocks["DISP", i]
        displacement = np.array([field[node] for node in nodes])
        arc = row[2]-previous_arc
        if (not np.isfinite(displacement).all() or arc <= 0.
                or abs(np.linalg.norm(displacement-previous)-arc) > .005+2e-4*arc):
            raise ValueError("nonfinite displacement or inconsistent full-mesh arc")
        previous, previous_arc = displacement, row[2]
    if ("DISP", len(H)) in blocks:
        raise ValueError("extra displacement frame")
    low = H[:, 3].argmin()
    if low == 0:
        raise ValueError("missing descending branch")
    peak = 100*H[:low, 3].max()
    minimum = 100*H[low, 3]
    error = curve_error(H)
    if abs(peak/900.-1.) > .02 or abs(minimum+70.) > 20. or error > .025:
        raise ValueError(f"published curve mismatch: peak {peak:g}, minimum {minimum:g}, distance {error:g}")
    return f"{len(H)} states, peak {peak:.3f}, minimum {minimum:.3f}, curve distance {error:.4f}, {failed} rejected attempts"


def run(root, patched, stock=None, *, before=None):
    d = stage(root, "dadeppo", "patched", deck())
    rc = run_ccx(patched, d, timeout=240)
    try:
        detail, status = measure(d, rc), "pass"
    except (OSError, ValueError, KeyError, IndexError) as error:
        detail, status = str(error), "fail"
    outcomes = [Outcome("riks_arch/published", status, detail+f"; see {d}")]
    if before:
        d = stage(root, "dadeppo", "before", deck())
        rc = run_ccx(before, d, timeout=240)
        try:
            H = history(d)
            reversed_path = (rc == 0 and len(H) > 50 and H[-1, 3] < 0. and H[-1, 7] > 0.
                             and np.abs(H[-1, 2]-10000.) < 1e-6 and H[:, 3].max() > 8.)
        except (OSError, ValueError, IndexError):
            reversed_path = False
        outcomes.append(Outcome("riks_arch/orientation", "ctrl" if reversed_path else "noctrl",
                                f"pre-fix path reverses instead of completing collapse; see {d}"))
    return outcomes


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = dict(arg.split("=", 1) for arg in sys.argv[2:])
    if "patched" not in args or set(args)-{"patched", "before"}:
        sys.exit(__doc__)
    results = run(sys.argv[1], args["patched"], before=args.get("before"))
    for result in results:
        print(f"{result.status:7s} {result.check} {result.detail}")
    sys.exit(any(result.status in FAILING for result in results))

