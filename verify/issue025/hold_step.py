#!/usr/bin/env python3
"""Append an unstabilized hold step to a two-step gravity-release deck: the loads
stay at their end-of-release values (full gravity, zero balancing nodal forces),
so a converged hold proves a static equilibrium without viscous forces.
usage: hold_step.py IN.inp OUT.inp [CN]   (CN: displacement-correction criterion,
default CalculiX's 0.01; e.g. 0.001 for a strict hold via *CONTROLS, PARAMETERS=FIELD)"""
import sys
src, out = sys.argv[1], sys.argv[2]
cn = sys.argv[3] if len(sys.argv) > 3 else None
lines = open(src).read().rstrip("\n").split("\n")
up = [l.upper().replace(" ", "") for l in lines]
steps = [i for i, l in enumerate(up) if l.startswith("*STEP")]
assert len(steps) >= 2


def block(key):
    for i in range(steps[1], len(lines)):
        if up[i].startswith(key):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("*"):
                j += 1
            return [l for l in lines[i + 1:j] if l.strip()]
    raise SystemExit(f"{key} not found in step 2")


grav = block("*DLOAD")
cload = block("*CLOAD")
zero = [",".join(l.split(",")[:2]) + ", 0." for l in cload]
controls = ["*CONTROLS, PARAMETERS=FIELD", f"0.005, {cn}"] if cn else []
hold = (["*STEP, INC=1000", "*STATIC", "0.25, 1., 1.e-6, 1."] + controls +
        ["*TEMPERATURE", "Nall, 1.", "*DLOAD"] + grav + ["*CLOAD"] + zero +
        ["*NODE FILE", "U", "*EL FILE", "PEEQ", "*END STEP"])
open(out, "w").write("\n".join(lines + hold) + "\n")
print(f"{out}: hold step appended ({len(grav)} gravity, {len(cload)} nodal loads set to 0)")
