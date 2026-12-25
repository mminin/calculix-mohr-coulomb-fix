"""Audit a completed Riks segment and map its factor to original release loads.

python3 verify/riks_history.py RUN --arc-goal 1 --offset .94 --scale .06
Reads status.json (explicit exit/timeout), job.riks and accepted job.sta states.
A completed arc segment below full release is reported separately from reaching
the mapped target. Load reversals are observations, not collapse classifications.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from newton_history import numeric_rows


def summarize(directory, arc_goal, *, max_factor=None, offset=0., scale=1., target=1.):
    directory = Path(directory)
    controls = [arc_goal,offset,scale,target]+([] if max_factor is None else [max_factor])
    if not all(math.isfinite(v) for v in controls) or arc_goal <= 0 or scale <= 0 or (max_factor is not None and max_factor <= 0):
        raise ValueError("invalid segment controls or factor mapping")
    status = json.loads((directory/"status.json").read_text())
    if type(status.get("timeout")) is not bool or type(status.get("interrupted",False)) is not bool:
        raise ValueError("explicit boolean timeout/interruption status required")
    if type(status.get("exit")) is not int and not (status.get("exit") is None and (status["timeout"] or status.get("interrupted",False))):
        raise ValueError("explicit exit status required")
    rows = []
    for line in (directory/"job.riks").read_text().splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        row = [float(x.replace("D","E")) for x in line.split()]
        if len(row) != 9 or not all(math.isfinite(x) for x in row):
            raise ValueError("incomplete or nonfinite Riks record")
        if any(row[i] != int(row[i]) or row[i] < 1 for i in (0,1,5)) or row[2] <= 0:
            raise ValueError("invalid Riks state identifiers or arc")
        rows.append(row)
    if not rows:
        raise ValueError("no accepted Riks states")
    history = np.array(rows)
    if history[0,1] != 1 or len(set(history[:,0])) != 1 or np.any(np.diff(history[:,1]) != 1) or np.any(np.diff(history[:,2]) <= 0):
        raise ValueError("expected one ordered Riks segment")
    accepted = numeric_rows(directory/"job.sta",7)
    matches = {(int(r[0]),int(r[1])): r for r in accepted}
    for row in history:
        record = matches.get((int(row[0]),int(row[1])))
        if record is None or abs(record[5]-row[2]) > 5e-6*max(1.,abs(row[2])):
            raise ValueError("Riks state does not match an accepted STA state")
    success = status["exit"] == 0 and not status["timeout"] and not status.get("interrupted",False)
    arc_reached = abs(history[-1,2]-arc_goal) <= 1e-8*max(1.,arc_goal)
    bound_reached = max_factor is not None and history[-1,3] >= max_factor
    if max_factor is not None and np.any(history[:-1,3] >= max_factor):
        raise ValueError("history continued beyond the supplied first-crossing factor stop")
    mapped = offset+scale*history[:,3]
    if not np.isfinite(mapped).all():
        raise ValueError("nonfinite mapped factor")
    reversals = np.flatnonzero(np.diff(mapped) < -1e-12*max(1.,float(np.max(abs(mapped)))))+1
    return dict(segment_complete=bool(success and (arc_reached or bound_reached)),
                successful_exit=success,arc_goal=arc_goal,last_arc=float(history[-1,2]),
                arc_goal_reached=bool(arc_reached),factor_bound=max_factor,
                factor_bound_reached=bool(bound_reached),accepted_states=len(history),
                offset=offset,scale=scale,mapped_target=target,
                mapped_target_reached=bool(success and max(mapped) >= target),
                mapped_peak_factor=float(max(mapped)),mapped_last_factor=float(mapped[-1]),
                load_decrease_increments=[int(history[i,1]) for i in reversals],
                negative_stiffness_states=int(sum(history[:,4] < 0)),
                observation="An arc segment or local load reversal alone does not establish physical collapse.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--arc-goal",type=float,required=True)
    parser.add_argument("--max-factor",type=float)
    parser.add_argument("--offset",type=float,default=0.)
    parser.add_argument("--scale",type=float,default=1.)
    parser.add_argument("--target",type=float,default=1.)
    parser.add_argument("--require-target",action="store_true",help="also require reaching the mapped target for exit zero")
    parser.add_argument("--output",type=Path)
    args = parser.parse_args()
    report = summarize(args.directory,args.arc_goal,max_factor=args.max_factor,
                       offset=args.offset,scale=args.scale,target=args.target)
    data = json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(data)
    else:
        print(data,end="")
    raise SystemExit(0 if report["segment_complete"] and (not args.require_target or report["mapped_target_reached"]) else 1)
