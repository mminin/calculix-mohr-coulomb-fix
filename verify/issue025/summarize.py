#!/usr/bin/env python3
"""Summarize stabilized acceptance runs and compare final displacement fields.
usage: summarize.py RUNDIR... [--compare REF OTHER...]"""
import os, subprocess, sys
import numpy as np


def frd_last_disp(path, step_time=None):
    """Last DISP block of an frd file -> {node: (ux, uy, uz)} and its time."""
    last, cur, t = None, None, None
    for line in open(path):
        if line.startswith("    1PSTEP"):
            pass
        if line.startswith("  100CL"):
            t = float(line[12:24])
            cur = None
        elif line.startswith(" -4  DISP"):
            cur = {}
            last = (t, cur)
        elif cur is not None and line.startswith(" -1"):
            n = int(line[3:13])
            cur[n] = (float(line[13:25]), float(line[25:37]), float(line[37:49]))
        elif cur is not None and line.startswith(" -3"):
            cur = None
    return last


def stab_rows(path):
    rows = [l.split() for l in open(path) if l.strip() and not l.startswith("#")]
    return rows


def summary(d):
    out = {"run": os.path.basename(d.rstrip("/"))}
    rc = open(os.path.join(d, "rc.txt")).read().split()
    out["rc"], out["wall_s"] = rc[1], rc[3]
    sta = [l.split() for l in open(os.path.join(d, "job.sta")) if l.split()[:1] and l.split()[0].isdigit()]
    acc = [r for r in sta if r[2].isdigit()]
    out["last_step_time"] = acc[-1][5] if acc else "-"
    r = subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "accepted_corrections.py"),
                        os.path.join(d, "job.cvg"), os.path.join(d, "job.sta"), "2"],
                       capture_output=True, text=True)
    out["accepted"] = r.stdout.strip()
    rows = stab_rows(os.path.join(d, "job.stab"))
    if rows:
        out["ALLSD"], out["ALLIE"], out["ratio_end"] = rows[-1][7], rows[-1][8], rows[-1][9]
        out["max_ratio_after_10_incs"] = max(float(x[9]) for x in rows[10:]) if len(rows) > 10 else None
        out["max_viscous_over_external"] = max(float(x[10]) for x in rows)
        out["final_viscous_over_external"] = rows[-1][10]
        out["factor_first_last"] = (rows[0][4], rows[-1][4])
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--compare" in args:
        i = args.index("--compare")
        ref, others = args[i + 1], args[i + 2:]
        t0, a = frd_last_disp(os.path.join(ref, "job.frd"))
        ua = np.array([a[n] for n in sorted(a)])
        print(f"reference {ref} at t {t0}: max |u| {np.abs(ua).max():.6e}")
        for o in others:
            t1, b = frd_last_disp(os.path.join(o, "job.frd"))
            ub = np.array([b[n] for n in sorted(a)])
            print(f"{o} at t {t1}: max |du| {np.abs(ub - ua).max():.6e} "
                  f"({np.abs(ub - ua).max() / np.abs(ua).max():.3e} of max |u|)")
        args = args[:i]
    for d in args:
        for k, v in summary(d).items():
            print(f"  {k}: {v}")
        print()
