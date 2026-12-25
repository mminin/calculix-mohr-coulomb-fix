"""Rankine-cutoff erosion acceptance on core 0017+ or the pinned older overlay.

Use a core 0017+ binary, or build the older optional variant with
verify/build_cutoff_overlay.py, then:
python3 benchmarks/erosion_cutoff.py WORK patched=/absolute/path/to/ccx-cutoff
The core benchmark remains element_erosion.py. This check requires an actual
active tension cap; a core-only binary cannot pass it by ignoring the settings.
"""
from contextlib import contextmanager
import os
from pathlib import Path
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage
from element_erosion import activity, balance, bridge, complete, freefall_error, ledger


@contextmanager
def cutoff_environment(enabled):
    keys = ("CCX_MC_TCUT", "CCX_MC_TCUT_RATIO", "CCX_MC_SOFT_TANGENT")
    previous = {key:os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        if enabled:
            os.environ["CCX_MC_TCUT_RATIO"] = ".2808"
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def weak_principal_stresses(directory, deletion_increment):
    frames, current, reading = {}, None, False
    for line in Path(directory, "job.dat").read_text().splitlines():
        if "stresses (" in line:
            time = float(line.split()[-1])
            if time in frames:
                raise ValueError("duplicate stress frame")
            current = {}
            frames[time] = current
            reading = True
            continue
        if any(name in line for name in ("equivalent plastic strain (", "displacements (", "velocities (")):
            reading = False
        row = line.split()
        if reading and len(row) == 8 and row[0] == "2" and row[1].isdigit():
            point = int(row[1])
            if point in current:
                raise ValueError("duplicate weak-element stress point")
            current[point] = list(map(float,row[2:]))
    before = [frames[t] for t in sorted(frames) if t < deletion_increment*.001-1e-10]
    if len(before) != deletion_increment-1 or any(set(frame) != set(range(1,9)) for frame in before):
        raise ValueError("incomplete weak-element stress history")
    values = []
    for frame in before:
        for point in range(1,9):
            xx,yy,zz,xy,xz,yz = frame[point]
            matrix = np.array([[xx,xy,xz],[xy,yy,yz],[xz,yz,zz]])
            if not np.isfinite(matrix).all():
                raise ValueError("nonfinite weak-element stress")
            values.append(np.linalg.eigvalsh(matrix)[-1])
    return np.array(values)


def run(root, patched, stock=None):
    outcomes, reference = [], None
    lines = bridge(seeded=False)
    index = lines.index("*NODE PRINT,NSET=NALL")
    lines[index:index] = ["*EL PRINT,ELSET=EALL", "S,PEEQ"]
    for enabled, name in ((True,"beam"),(False,"off_control")):
        directory = stage(root,name,"patched",lines)
        try:
            with cutoff_environment(enabled):
                rc = run_ccx(patched,directory,timeout=60)
            assert rc == 0, "solver did not complete"
            records = ledger(directory)
            complete(records)
            assert len(records["D"]) == 1 and records["D"][0][3] == 2
            increment = int(records["D"][0][1])
            assert 1 < increment < 90, "no substantial post-failure free-flight interval"
            balance(directory,records)
            activity(directory,records)
            du,dv = freefall_error(directory,records)
            assert du < 1e-7 and dv < 2e-7, "detached block does not follow free fall"
            principal = weak_principal_stresses(directory,increment)
            cap = .1*.2808
            if enabled:
                assert "LLT M-C tension cut-off: sigma_t/c" in Path(directory,"ccx.log").read_text(), "cutoff extension absent"
                assert principal.max() <= cap+2e-7, "Rankine strength exceeded"
                hits = int(np.count_nonzero(abs(principal-cap) < 1e-6))
                assert hits >= 8, "tension cap was not exercised"
                reference = increment
                detail = (f"active Rankine cap {cap}; {hits} capped point-states; deletion increment {increment}; "
                          f"free-fall U/V errors {du:.2e}/{dv:.2e}; independent mass/P/KE balance")
                status = "pass"
            else:
                assert reference is not None and increment > reference+5, "cutoff did not alter failure"
                assert principal.max() > 1.2*cap, "cutoff-off control never exceeds tensile strength"
                detail = f"same binary, cutoff disabled: strength exceeded, deletion delayed to increment {increment}; full interval completes"
                status = "ctrl"
        except (AssertionError,OSError,ValueError,KeyError,IndexError) as error:
            status,detail = ("fail" if enabled else "noctrl"),str(error) or "acceptance assertion failed"
        outcomes.append(Outcome("erosion_cutoff/"+name,status,f"{detail}; see {directory}"))
    return outcomes


if __name__ == "__main__":
    if len(sys.argv) != 3 or not sys.argv[2].startswith("patched="):
        sys.exit(__doc__)
    results = run(sys.argv[1],sys.argv[2].split("=",1)[1])
    for result in results:
        print(f"{result.status:7s} {result.check} {result.detail}")
    sys.exit(any(result.status in FAILING for result in results))
