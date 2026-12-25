"""All integration points and seven initial-state variables, including yz strain.

2.21's original continuation reader skips its first two fields and returns
before storing variable seven or reading subsequent integration points.
Master already reads this input correctly. No erosion keyword is used here.

python3 benchmarks/initial_state.py WORK patched=CCX [before=PRE_FIX_221_CCX]
"""
import os
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage
from edge import NODES


def expected():
    state=np.zeros((8,7))
    for ip in range(1,9):state[ip-1]=[.001+ip*1e-5]+[ip*x*1e-7 for x in (1,-.4,-.6,2,-3,4)]
    return state

def deck():
    lines=['*NODE,NSET=NALL']+[f'{i},{x},{y},{z}' for i,(x,y,z) in enumerate(NODES,1)]
    lines+=['*ELEMENT,TYPE=C3D8,ELSET=EALL','1,1,2,3,4,5,6,7,8','*MATERIAL,NAME=MC',
            '*ELASTIC','1000.,.25','*MOHR COULOMB','30.,30.','*MOHR COULOMB HARDENING','100.,0.',
            '*DEPVAR','7','*SOLID SECTION,ELSET=EALL,MATERIAL=MC','*INITIAL CONDITIONS,TYPE=SOLUTION']
    for ip,state in enumerate(expected(),1):
        lines+=[f'1,{ip},'+','.join(f'{x:.15g}' for x in state[:6]),f'{state[6]:.15g}']
    lines+=['*BOUNDARY','NALL,1,3,0.','*STEP','*STATIC,DIRECT','1.,1.',
            '*EL PRINT,ELSET=EALL','S,PEEQ,SDV','*END STEP']
    return lines


def read(directory):
    fields, name = {}, None
    with open(os.path.join(directory, "job.dat")) as source:
        for line in source:
            if "stresses (" in line:
                name = "S"
            elif "equivalent plastic strain (" in line:
                name = "P"
            elif "internal state variables" in line:
                name = "SDV"
            else:
                row = line.split()
                if name and len(row) >= 3 and row[0] == "1" and row[1].isdigit():
                    point = int(row[1])
                    if point in fields[name]:
                        raise ValueError("duplicate integration-point record")
                    fields[name][point] = list(map(float, row[2:]))
                continue
            if name in fields:
                raise ValueError("unexpected additional output frame")
            fields[name] = {}
    result = {}
    for name, width in (("S", 6), ("P", 1), ("SDV", 7)):
        if name not in fields or set(fields[name]) != set(range(1, 9)):
            raise ValueError("missing integration-point output")
        values = np.array([fields[name][point] for point in range(1, 9)])
        if values.shape != (8, width) or not np.isfinite(values).all():
            raise ValueError("invalid integration-point output")
        result[name] = values
    return result


def errors(fields):
    state = expected()
    # Zero total strain, isotropic elasticity: sigma = -C:epsilon_plastic.
    stress = -800*state[:, 1:]
    stress[:, :3] -= 400*state[:, 1:4].sum(axis=1)[:, None]
    return (np.abs(fields["SDV"]-state).max(),
            np.abs(fields["S"]-stress).max()/np.abs(stress).max(),
            np.abs(fields["P"][:, 0]-state[:, 0]).max())


def run(root, patched, stock=None, *, before=None):
    d = stage(root, "all_points", "patched", deck())
    rc = run_ccx(patched, d, timeout=30)
    try:
        ds, stress, dp = errors(read(d))
        good = rc == 0 and ds <= 1e-9 and stress <= 1e-6 and dp <= 1e-9
        with open(os.path.join(d, "ccx.log")) as source:
            good &= "cannot be interpreted" not in source.read()
        detail = f"56 state values; max state error {ds:.2e}, relative stress {stress:.2e}, PEEQ {dp:.2e}"
    except (OSError, ValueError, KeyError) as error:
        good, detail = False, str(error)
    out = [Outcome("initial_state/all_points", "pass" if good else "fail", detail+f"; see {d}")]
    if before:
        d = stage(root, "all_points", "before", deck())
        rc = run_ccx(before, d, timeout=30)
        try:
            ds, stress, dp = errors(read(d))
            demonstrated = rc == 0 and ds >= 5e-4 and stress >= .5 and dp >= 5e-4
        except (OSError, ValueError, KeyError):
            demonstrated = False
        out.append(Outcome("initial_state/all_points", "ctrl" if demonstrated else "noctrl",
                           f"pre-fix 2.21 exits successfully with unset initial states; see {d}"))
    return out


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

