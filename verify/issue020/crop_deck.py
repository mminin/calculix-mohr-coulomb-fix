#!/usr/bin/env python3
"""Crop the issue-020 restart reproducer to a rectangular region and clamp the cut edge.

usage: crop_deck.py IN.inp OUT.inp XMIN XMAX YMIN YMAX [--free-x|--free-y]

Keeps elements whose 4-corner centroid lies inside [XMIN,XMAX]x[YMIN,YMAX], their nodes,
their initial-stress lines and nodal loads on kept nodes. Nodes shared by kept and removed
elements ("cut nodes") are clamped in both DOFs (default). Interior nodes keep their exact
loads, so the initial state stays in equilibrium there. Sets lose removed members; empty
sets and the lines that use them are dropped. Prints element/node/cut-node counts.
"""
import sys
inp, out = sys.argv[1], sys.argv[2]
x0, x1, y0, y1 = map(float, sys.argv[3:7])
lines = open(inp).read().split("\n")
up = [l.upper() for l in lines]
# pass 1: mesh
nodes, elems, mode = {}, {}, None
for l, u in zip(lines, up):
    if l.startswith("*"):
        mode = "N" if u.startswith("*NODE,") or u.strip() == "*NODE" else ("E" if u.startswith("*ELEMENT") else None)
        if u.startswith("*MATERIAL"): break
        continue
    if not l.strip() or l.startswith("**"): continue
    a = [x.strip() for x in l.split(",") if x.strip()]
    if mode == "N": nodes[int(a[0])] = (float(a[1]), float(a[2]))
    elif mode == "E": elems[int(a[0])] = [int(x) for x in a[1:]]
keep = set()
for e, c in elems.items():
    cx = sum(nodes[n][0] for n in c[:4]) / 4; cy = sum(nodes[n][1] for n in c[:4]) / 4
    if x0 <= cx <= x1 and y0 <= cy <= y1: keep.add(e)
kn = {n for e in keep for n in elems[e]}
rn = {n for e in elems if e not in keep for n in elems[e]}
cut = sorted(kn & rn)
# pass 2: sets
sets, cur = {}, None
for l, u in zip(lines, up):
    if u.startswith("*NSET"):
        cur = [p.split("=")[1].strip() for p in l.split(",") if "NSET=" in p.upper()][0]; sets[cur] = []; continue
    if l.startswith("*"): cur = None; continue
    if cur and l.strip():
        sets[cur] += [int(x) for x in l.split(",") if x.strip()]
alive = {s: [n for n in v if n in kn] for s, v in sets.items()}
dead = {s.upper() for s, v in alive.items() if not v}
o = []
mode = None; skipset = False
for l, u in zip(lines, up):
    if l.startswith("*") and not l.startswith("**"):
        skipset = False
        if u.startswith("*NODE,") or u.strip() == "*NODE": mode = "N"
        elif u.startswith("*ELEMENT"): mode = "E"
        elif u.startswith("*NSET"):
            name = [p.split("=")[1].strip() for p in l.split(",") if "NSET=" in p.upper()][0]
            mode = "S"
            if name.upper() in dead: skipset = True; continue
            o.append(l); o += [f"{n}," for n in alive[name]]; continue
        elif u.startswith("*INITIAL CONDITIONS, TYPE=STRESS"): mode = "IS"
        elif u.startswith("*CLOAD"): mode = "CL"
        elif u.startswith("*BOUNDARY"): mode = "B"
        elif u.startswith("*NODE PRINT"):
            if "NCROWN" in dead: mode = "SKIP"; continue
            mode = None
        else: mode = None
        if u.startswith("*BOUNDARY"):
            o.append(l)
            if cut:
                o.append("Ncut, 1, 2, 0.")
            continue
        if u.startswith("*AMPLITUDE") and "NSET=NCUT" not in "".join(o[-200:]).upper() and cut and "*NSET, NSET=Ncut" not in o:
            pass
        o.append(l); continue
    if mode == "SKIP": continue
    if mode == "S": continue
    if not l.strip() or l.startswith("**"): o.append(l); continue
    a = l.split(",")
    if mode == "N" and int(a[0]) not in kn: continue
    if mode == "E" and int(a[0]) not in keep: continue
    if mode == "IS" and int(a[0]) not in keep: continue
    if mode == "CL" and int(a[0]) not in kn: continue
    if mode == "B" and a[0].strip().upper() in dead: continue
    o.append(l)
# insert Ncut set before *BOUNDARY
if cut:
    i = next(i for i, l in enumerate(o) if l.upper().startswith("*BOUNDARY"))
    o[i:i] = ["*NSET, NSET=Ncut"] + [f"{n}," for n in cut]
o[0] = o[0] + f"\n** cropped to x[{x0},{x1}] y[{y0},{y1}], cut edge clamped: {len(keep)} elements, {len(kn)} nodes, {len(cut)} cut nodes"
open(out, "w").write("\n".join(o))
print(f"{len(keep)} elements, {len(kn)} nodes, {len(cut)} cut nodes; dropped sets: {sorted(dead)}")
