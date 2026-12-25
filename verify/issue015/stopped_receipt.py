"""Receipt for an issue-015 run stopped by hand before its 2700 s limit (no exit.txt, no audit).

Records the run metadata, why it was stopped, and its converged increments with the printed overstress.
usage: stopped_receipt.py RUN_DIR OUT.json REASON
"""
import json
from pathlib import Path
import sys

run, out, reason = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
meta = dict(l.partition(' ')[::2] for l in (run/'meta.txt').read_text().splitlines())
vals = [float(l.split('=')[1].split()[0]) for l in open(run/'log.txt') if 'viscous overstress' in l]
sta = [l.split() for l in open(run/'job.sta')]
sta = [(int(f[0]), int(f[1]), int(f[3]), float(f[5])) for f in sta if len(f) == 7 and f[0].isdigit() and f[2].isdigit()]
n = min(len(vals), len(sta))
inc = [dict(step=s, inc=i, iterations=it, step_time=t, overstress_over_c=v) for (s, i, it, t), v in zip(sta[:n], vals[:n])]
cvg = sum(1 for l in open(run/'job.cvg') if l.split() and l.split()[0] == '2')
rel = [h for h in inc if h['step'] == 2]
rec = dict(issue=15, patch='0033', classification='c', reason=reason, exit=None, meta=meta,
           stopped=(run/'stopped.txt').read_text().strip(), release_reached=rel[-1]['step_time'] if rel else 0.,
           release_newton_iterations=cvg, increments=inc)
out.write_text(json.dumps(rec, indent=1)+'\n')
print(rec['release_reached'], cvg)
