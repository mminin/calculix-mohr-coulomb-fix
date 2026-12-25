"""Summarize actual CalculiX convergence histories without treating a prefix as success.

python3 verify/newton_history.py RUN_DIRECTORY --expected-time 2 --exit-code 201
Report periods and residual growth as observations, not physical classifications.
"""
import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path


def numeric_rows(path, minimum):
    result=[]
    for line in path.read_text().splitlines():
        fields=line.split()
        if not fields or not fields[0].isdigit():
            continue
        if len(fields)<minimum:
            raise ValueError(f"incomplete numeric record in {path}")
        if path.suffix==".sta" and fields[2].endswith("U"):
            continue  # rejected attempt, not an accepted equilibrium state
        row=[float(x.replace("D","E")) for x in fields]
        if not all(math.isfinite(x) for x in row):
            raise ValueError(f"nonfinite record in {path}")
        result.append(row)
    return result


def relative_repeat(values, period):
    if len(values)<2*period:
        return None
    tail=values[-min(len(values)//period,3)*period:]
    return max(abs(tail[i]-tail[i-period])/max(abs(tail[i]),abs(tail[i-period]),1e-30)
               for i in range(period,len(tail)))


def summarize(directory, exit_code, expected_time, interrupted=False):
    directory=Path(directory)
    accepted=numeric_rows(directory/"job.sta",7)
    iterations=numeric_rows(directory/"job.cvg",7)
    if not accepted or not iterations:
        raise ValueError("missing accepted states or Newton iterations")
    last=tuple(int(x) for x in iterations[-1][:2])
    attempts=defaultdict(list)
    for row in iterations:
        if tuple(int(x) for x in row[:2])==last:
            attempts[int(row[2])].append(row)
    observations=[]
    for attempt,rows in sorted(attempts.items()):
        residual=[row[5] for row in rows]
        correction=[row[6] for row in rows]
        periods={str(p):dict(residual_error=relative_repeat(residual,p),
                             correction_error=relative_repeat(correction,p)) for p in (2,3,4,5,6)}
        observed=[int(p) for p,v in periods.items()
                  if v["residual_error"] is not None and v["residual_error"]<.01
                  and v["correction_error"]<.01
                  and (max(residual[-2*int(p):])-min(residual[-2*int(p):])>
                       .05*max(abs(x) for x in residual[-2*int(p):]) or
                       max(correction[-2*int(p):])-min(correction[-2*int(p):])>
                       .05*max(abs(x) for x in correction[-2*int(p):]))]
        observations.append(dict(attempt=attempt,iterations=len(rows),
                                 maximum_residual_percent=max(residual),
                                 last_residual_percent=residual[-1],
                                 last_correction_percent=correction[-1],
                                 periods=periods,smallest_observed_period=min(observed) if observed else None))
    errors=[line.strip() for line in (directory/"ccx.log").read_text(errors="replace").splitlines()
            if line.lstrip().startswith("*ERROR")]
    complete=not interrupted and exit_code==0 and abs(accepted[-1][4]-expected_time)<=1e-8*max(1.,abs(expected_time))
    report=dict(completed=complete,exit_code=exit_code,interrupted=interrupted,expected_time=expected_time,
                last_accepted_step=int(accepted[-1][0]),last_accepted_increment=int(accepted[-1][1]),
                last_accepted_total_time=accepted[-1][4],last_accepted_step_time=accepted[-1][5],
                accepted_states=len(accepted),last_iterated_step=last[0],last_iterated_increment=last[1],
                errors=errors,last_increment_attempts=observations)
    deck=directory/"job.inp"
    if deck.exists():
        report["input_sha256"]=hashlib.sha256(deck.read_bytes()).hexdigest()
    diagnostic=directory/"spooles.out"
    if diagnostic.exists():
        report["linear_solver_diagnostics"]=diagnostic.read_text(errors="replace").strip()
    return report


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--expected-time",type=float,required=True)
    status=parser.add_mutually_exclusive_group(required=True)
    status.add_argument("--exit-code",type=int)
    status.add_argument("--interrupted",action="store_true")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    report=summarize(args.directory,args.exit_code,args.expected_time,args.interrupted)
    data=json.dumps(report,indent=2,allow_nan=False)+"\n"
    if args.output:
        args.output.write_text(data)
    else:
        print(data,end="")
