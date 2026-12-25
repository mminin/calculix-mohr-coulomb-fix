#!/usr/bin/env python3
"""Append a *stabilized* hold step to a two-step gravity-release deck: loads stay at
their end-of-release values and the damping stays on (CONTINUE=YES keeps the release
step's factor), so a lagging stabilized state can finish moving under the same damping.
usage: stabilized_hold.py IN.inp OUT.inp PERIOD STABILIZE_PARAMS
e.g.   stabilized_hold.py job.inp hold.inp 5 "STABILIZE=1e-3, CONTINUE=YES" """
import sys
src, out, period, params = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
lines = open(src).read().rstrip("\n").split("\n")
up = [l.upper().replace(" ", "") for l in lines]
steps = [i for i, l in enumerate(up) if l.startswith("*STEP")]
assert len(steps) == 2, "expects the two-step release deck"


def block(key):
    for i in range(steps[1], len(lines)):
        if up[i].startswith(key):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("*"):
                j += 1
            return [l for l in lines[i + 1:j] if l.strip()]
    raise SystemExit(f"{key} not found in step 2")


grav = block("*DLOAD")
zero = [",".join(l.split(",")[:2]) + ", 0." for l in block("*CLOAD")]
hold = ([f"*STEP, INC=1000", f"*STATIC, {params}", f"0.05, {period}, 1.e-6, 0.25",
         "*TEMPERATURE", "Nall, 1.", "*DLOAD"] + grav + ["*CLOAD"] + zero +
        ["*NODE FILE", "U", "*EL FILE", "PEEQ", "*END STEP"])
open(out, "w").write("\n".join(lines + hold) + "\n")
print(f"{out}: stabilized hold ({params}, period {period}) appended")
