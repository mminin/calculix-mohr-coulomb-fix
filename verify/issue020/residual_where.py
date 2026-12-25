#!/usr/bin/env python3
"""Where are the largest residual forces in the 'best solution' frd? usage: residual_where.py JOB.inp JOB.frd [N]"""
import sys, math
inp, frd = sys.argv[1], sys.argv[2]; N = int(sys.argv[3]) if len(sys.argv) > 3 else 12
nodes, mode, cut = {}, None, set()
lines = open(inp).read().split("\n")
for i, l in enumerate(lines):
    if l.startswith("*"):
        u = l.upper()
        mode = "N" if (u.startswith("*NODE,") or u.strip() == "*NODE") else ("C" if u.startswith("*NSET, NSET=NCUT") else None)
        if u.startswith("*MATERIAL"): mode = None
        continue
    if not l.strip(): continue
    if mode == "N":
        a = l.split(","); nodes[int(a[0])] = (float(a[1]), float(a[2]))
    elif mode == "C":
        cut |= {int(x) for x in l.split(",") if x.strip()}
blocks, cur = {}, None
for l in open(frd):
    if l.startswith(" -4"):
        cur = l.split()[1]; blocks[cur] = {}; continue
    if cur and l.startswith(" -1"):
        n = int(l[3:13]); v = [float(l[13 + 12 * k:25 + 12 * k]) for k in range(3)]
        blocks[cur][n] = v
    elif cur and l.startswith(" -3"): cur = None
f = blocks["FORC"]; d = blocks.get("DISP", {})
mag = sorted(((math.hypot(v[0], v[1]), n) for n, v in f.items()), reverse=True)
print(f"{len(f)} nodes with FORC; max |F| {mag[0][0]:.4g} N; cut nodes in file: {len(cut & set(f))}")
for m, n in mag[:N]:
    x, y = nodes.get(n, (float('nan'),) * 2)
    print(f"node {n:6d} ({x:8.1f},{y:7.1f}) |F| {m:10.4g}  cut={n in cut}  |u| {math.hypot(*d.get(n,[0,0,0])[:2]):.3g}")
free = [(m, n) for m, n in mag if n not in cut]
print("largest at a free (non-cut) node:", f"{free[0][0]:.4g} N at node {free[0][1]} {nodes[free[0][1]]}" if free else "none")
