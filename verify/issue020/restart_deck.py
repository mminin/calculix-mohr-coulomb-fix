#!/usr/bin/env python3
"""Build a deck that starts from a printed converged state of a gravity-release run.

usage: restart_deck.py ORIGINAL.inp RUN.dat TIME OUT.inp [CROWN_NODE]

The original deck: step 1 holds the in-situ stress with nodal forces F (cohesion 1e12 at
temperature 0, i.e. elastic); step 2 sets temperature 1 and ramps gravity in (UP) and F out
(DOWN). Release fraction lam = step-2 time. With no plastic-strain hardening, the material
state at a converged increment is its stress field, printed in RUN.dat at total time TIME.

The new deck starts at temperature 1 with that stress as initial stress and in equilibrium
with lam0*gravity + (1-lam0)*F, then ramps to lam = 1 in one step whose time is lam - lam0.
"""
import sys
inp, dat, ttot, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
crown = sys.argv[5] if len(sys.argv) > 5 else None
lam0 = ttot - 1.0
span = 1.0 - lam0
lines = open(inp).read().split("\n")
up = [l.upper() for l in lines]
i_ict = next(i for i, l in enumerate(up) if l.startswith("*INITIAL CONDITIONS, TYPE=TEMPERATURE"))
i_amp = next(i for i, l in enumerate(up) if l.startswith("*AMPLITUDE"))
steps = [i for i, l in enumerate(up) if l.startswith("*STEP")]
assert len(steps) == 2


def block(start, key):
    for i in range(start, len(lines)):
        if up[i].startswith(key):
            j = i + 1
            while j < len(lines) and not lines[j].startswith("*"):
                j += 1
            return [l for l in lines[i + 1:j] if l.strip()]
    raise SystemExit(f"{key} not found")


grav = block(steps[1], "*DLOAD")
cload = block(steps[1], "*CLOAD")
# model definition without the original amplitudes and initial conditions
model = [l for l in lines[:i_ict] if not (i_amp <= lines.index(l) < i_ict)] if False else \
        lines[:i_amp] + lines[i_amp:i_ict][0:0]
bnd = block(0, "*BOUNDARY")
# stress frame
key = f"stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time  {ttot:.7E}"
stress, on = [], False
with open(dat) as f:
    for l in f:
        if l.startswith(" stresses") and "time" in l:
            on = abs(float(l.split()[-1]) - ttot) < 5e-7
            continue
        if on:
            a = l.split()
            if len(a) == 8:
                stress.append(a)
            elif a:
                on = False
assert stress, "stress frame not found"
with open(out, "w") as o:
    w = lambda s: o.write(s + "\n")
    w(f"** restart of {inp} from printed state at release {lam0:.7f}; ramps release {lam0:.7f} -> 1")
    for l in lines[:i_amp]:
        if l.upper().startswith("*BOUNDARY"):
            break
        w(l)
    w("*BOUNDARY"); [w(l) for l in bnd]
    w(f"*AMPLITUDE, NAME=UPR\n0., {lam0:.7f}, {span:.7f}, 1.")
    w(f"*AMPLITUDE, NAME=DOWNR\n0., {1 - lam0:.7f}, {span:.7f}, 0.")
    w("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNall, 1.")
    w("*INITIAL CONDITIONS, TYPE=STRESS")
    for a in stress:
        w(", ".join(a))
    if crown:
        w(f"*NSET, NSET=Ncrown\n{crown},")
    w("*STEP, INC=2000\n*STATIC")
    w(f"0.002, {span:.7f}, 1e-6, 0.05")
    w("*TEMPERATURE\nNall, 1.")
    w("*DLOAD, AMPLITUDE=UPR"); [w(l) for l in grav]
    w("*CLOAD, AMPLITUDE=DOWNR"); [w(l) for l in cload]
    if crown:
        w("*NODE PRINT, NSET=Ncrown\nU")
    w("*END STEP")
print(f"lam0 {lam0:.7f}, {len(stress)} integration-point stresses, {len(cload)} nodal loads -> {out}")
