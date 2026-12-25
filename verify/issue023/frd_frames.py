#!/usr/bin/env python3
"""frd_frames.py JOB.frd OUT.npz: node coords and every output frame (time, DISP xy, PE) of a 2-D (CPE8) run."""
import sys, numpy as np
coords, frames, blk, cur, t = {}, [], None, None, None
for line in open(sys.argv[1]):
    if line.startswith("    2C"):
        blk = "nodes"; continue
    if line.startswith("  100CL"):
        t = float(line.split()[2]); continue
    if line.startswith(" -4  DISP"):
        blk = "disp"; cur = {}; continue
    if line.startswith(" -4  PE"):
        blk = "pe"; cur = {}; continue
    if line.startswith(" -3"):
        if blk == "disp": frames.append(dict(t=t, u=cur))
        if blk == "pe":
            if frames and frames[-1]["t"] == t: frames[-1]["pe"] = cur
        blk = None; continue
    if line.startswith(" -1") and blk:
        n = int(line[3:13])
        if blk == "nodes": coords[n] = (float(line[13:25]), float(line[25:37]))
        elif blk == "disp": cur[n] = (float(line[13:25]), float(line[25:37]))
        elif blk == "pe": cur[n] = float(line[13:25])
frames = [f for f in frames if "pe" in f]
ids = np.array(sorted(frames[-1]["u"]))
np.savez_compressed(sys.argv[2], ids=ids, xy=np.array([coords[i] for i in ids]), t=np.array([f["t"] for f in frames]),
                    u=np.array([[f["u"].get(i, (0, 0)) for i in ids] for f in frames]),
                    pe=np.array([[f["pe"].get(i, 0.0) for i in ids] for f in frames]))
print(sys.argv[2], len(ids), "nodes, frames at", [f["t"] for f in frames])
