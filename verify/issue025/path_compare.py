#!/usr/bin/env python3
"""Compare displacement frames of an unstabilized run with a stabilized run of the
same deck, interpolating the stabilized frames linearly in total time.
usage: path_compare.py REF.frd STAB.frd"""
import sys
import numpy as np


def frames(path):
    out, cur, t = [], None, None
    for line in open(path):
        if line.startswith("  100CL"):
            t = float(line[12:24])
            cur = None
        elif line.startswith(" -4  DISP"):
            cur = {}
            out.append((t, cur))
        elif cur is not None and line.startswith(" -1"):
            cur[int(line[3:13])] = (float(line[13:25]), float(line[25:37]))
        elif cur is not None and line.startswith(" -3"):
            cur = None
    return out


ref, stab = frames(sys.argv[1]), frames(sys.argv[2])
nodes = sorted(ref[0][1])
st = np.array([t for t, _ in stab])
su = [np.array([f[n] for n in nodes]) for _, f in stab]
for t, f in ref:
    if t <= 1.0 or t < st[0] or t > st[-1]:
        continue
    j = np.searchsorted(st, t)
    j = min(max(j, 1), len(st) - 1)
    w = (t - st[j - 1]) / (st[j] - st[j - 1])
    us = (1 - w) * su[j - 1] + w * su[j]
    ur = np.array([f[n] for n in nodes])
    print(f"release {t - 1:.6f}  max|u| {np.abs(ur).max():.4e}  max|du| {np.abs(us - ur).max():.4e}"
          f"  relative {np.abs(us - ur).max() / np.abs(ur).max():.3e}  (bracket {st[j-1]-1:.4f}..{st[j]-1:.4f})")
