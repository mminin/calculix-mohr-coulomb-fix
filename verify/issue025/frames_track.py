#!/usr/bin/env python3
"""frames_track.py RUN_DIR: per frd frame (time, crown uy, PE>1e-3 count, max PE); crown = node nearest (0,-40.13)."""
import sys, numpy as np
d = sys.argv[1]
coords, frames, blk, cur, t = {}, [], None, None, None
for line in open(d + "/job.frd"):
    if line.startswith("    2C"): blk = "nodes"; continue
    if line.startswith("  100CL"): t = float(line[12:24]); continue
    if line.startswith(" -4  DISP"): blk = "disp"; cur = {}; continue
    if line.startswith(" -4  PE"): blk = "pe"; cur = {}; continue
    if line.startswith(" -3"):
        if blk == "disp": frames.append([t, cur, None])
        if blk == "pe" and frames and frames[-1][0] == t: frames[-1][2] = cur
        blk = None; continue
    if line.startswith(" -1") and blk:
        n = int(line[3:13])
        if blk == "nodes": coords[n] = (float(line[13:25]), float(line[25:37]))
        elif blk == "disp": cur[n] = float(line[25:37])
        elif blk == "pe": cur[n] = float(line[13:25])
ids = np.array(sorted(coords)); xy = np.array([coords[i] for i in ids])
crown = ids[np.argmin(np.hypot(xy[:, 0], xy[:, 1] + 40.13))]
for t, u, pe in frames:
    p = np.array(list(pe.values())) if pe else np.zeros(1)
    print(f"{t:.4f} {u[crown]:.5f} {(p > 1e-3).sum()} {p.max():.5f}")
