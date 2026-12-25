#!/usr/bin/env python3
"""Copy a deck, adding parameters to every *STATIC line of the selected steps.
usage: variant.py IN.inp OUT.inp "PARAMS" [STEP]   (PARAMS e.g. "STABILIZE" or
"STABILIZE=1e-5" or "STABILIZE, FACTOR=3.2"; STEP: only that step number, default all)"""
import sys
src, out, params = sys.argv[1], sys.argv[2], sys.argv[3]
only = int(sys.argv[4]) if len(sys.argv) > 4 else None
step, n = 0, 0
with open(src) as f, open(out, "w") as o:
    for line in f:
        u = line.upper().replace(" ", "")
        if u.startswith("*STEP"):
            step += 1
        if u.startswith("*STATIC") and (only is None or only == step):
            line = line.rstrip("\n") + (", " + params if params else "") + "\n"
            n += 1
        o.write(line)
if n == 0:
    raise SystemExit("no *STATIC line changed")
print(f"{out}: {n} *STATIC line(s) with '{params}'")
