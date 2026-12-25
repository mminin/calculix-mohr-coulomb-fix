#!/usr/bin/env python3
"""Points switching state between successive material sweeps (Newton iterations).
A sweep restarts when the first logged (element, point) reappears.
usage: diag_switch.py stabdiag.txt [MAXSWEEPS]
prints per sweep: elastic / plastic counts and points that changed elastic<->plastic
and that changed return region."""
import sys
sweeps, cur, first = [], {}, None
for line in open(sys.argv[1]):
    a, b, st = line.split()
    k = (int(a), int(b))
    if k == first:
        sweeps.append(cur)
        cur = {}
    if first is None:
        first = k
    cur[k] = int(st)
sweeps.append(cur)
limit = int(sys.argv[2]) if len(sys.argv) > 2 else None
prev = None
tot_flip = 0
for n, sw in enumerate(sweeps[:limit]):
    el = sum(1 for v in sw.values() if v == 0)
    flip = region = 0
    if prev is not None:
        for k, v in sw.items():
            if k in prev:
                if (v == 0) != (prev[k] == 0):
                    flip += 1
                elif v != prev[k]:
                    region += 1
    tot_flip += flip
    print(f"sweep {n + 1:4d} points {len(sw):6d} elastic {el:6d} plastic {len(sw) - el:6d} "
          f"elastic<->plastic {flip:6d} region-change {region:6d}")
    prev = sw
print(f"sweeps {len(sweeps)} total elastic<->plastic switches {tot_flip}")
