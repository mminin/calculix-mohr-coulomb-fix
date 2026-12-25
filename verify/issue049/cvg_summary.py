"""Summarise a CalculiX run's Newton work from its .sta and .cvg files (#49).

Counts failed attempts (U), the iterations they used, the smallest increment tried, and exact residual cycles
(the same force-residual/correction pair repeating with a fixed period inside one attempt).
usage: cvg_summary.py JOBDIR [STEP]
"""
from collections import defaultdict
import json
from pathlib import Path
import sys

job = Path(sys.argv[1]); step = int(sys.argv[2]) if len(sys.argv) > 2 else 2
sta = [l.split() for l in (job/'job.sta').read_text().splitlines()[2:] if l.split() and l.split()[0].isdigit()]
sta = [r for r in sta if int(r[0]) == step]
failed = [r for r in sta if r[2].endswith('U')]
attempts = defaultdict(list)
for l in (job/'job.cvg').read_text().splitlines()[4:]:
    f = l.split()
    if len(f) >= 7 and f[0].isdigit() and int(f[0]) == step:
        attempts[(int(f[1]), int(f[2]))].append((f[5], f[6]))


def period(rows, tail=15):
    for p in range(1, 11):
        if len(rows) >= tail+p and all(rows[-k] == rows[-k-p] for k in range(1, tail+1)):
            return p
    return None


cycles = {f'{i}/{a}': period(r) for (i, a), r in attempts.items() if period(r)}
rep = dict(step=step, attempts=len(sta), failed_attempts=len(failed),
           iterations_total=sum(int(r[3]) for r in sta), iterations_in_failed_attempts=sum(int(r[3]) for r in failed),
           smallest_increment=min(float(r[6]) for r in sta), last_release=float(sta[-1][5]) if sta else None,
           failed=[dict(increment=int(r[1]), attempt=r[2], iterations=int(r[3]), release=float(r[5]), increment_size=float(r[6]))
                   for r in failed],
           exact_cycles_increment_attempt_period=cycles)
print(json.dumps(rep, indent=1))
