#!/usr/bin/env python3
"""Self-contained restart deck from a full-precision accepted-state capture.

usage: capture_deck.py ORIGINAL.inp SNAPDIR OUT.inp [CROWN_NODE] [--round7]

SNAPDIR is a newton_snapshot capture (iteration 1 of an increment) that also saved
stiini.bin (accepted stress at the start of the increment), with load_fraction.bin =
[lam0, dlam, lam0+dlam]. mohrcoulomb.f uses sigma = sigma0 + D(eps - eps_p) with no
plastic-strain hardening here, so the accepted state is fully described by stiini:
the new deck uses it as initial stress with zero displacement and zero plastic strain.
Loads start at lam0*gravity + (1-lam0)*F and ramp to lam = 1; the first increment is dlam.
--round7 rounds the initial stress to 7 significant digits (as printed in .dat).
"""
import json, sys
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith("--")]
round7 = "--round7" in sys.argv
inp, snap, out = args[:3]
crown = args[3] if len(args) > 3 else None
meta = json.load(open(f"{snap}/meta.json"))
assert meta["itg_bytes"] == 4
ne, mint = meta["ne"], meta["mint"]
lam0, dlam, _ = np.fromfile(f"{snap}/load_fraction.bin")
sti = np.fromfile(f"{snap}/stiini.bin").reshape(ne, mint, 6)
ipkon = np.fromfile(f"{snap}/ipkon.bin", dtype=np.int32)
lines = open(inp).read().split("\n")
up = [l.upper() for l in lines]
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


grav, cload, bnd = block(steps[1], "*DLOAD"), block(steps[1], "*CLOAD"), block(0, "*BOUNDARY")
# element ids present in the deck
elems, mode = [], None
for l in lines[:i_amp]:
    if l.startswith("*"):
        mode = "E" if l.upper().startswith("*ELEMENT") else None; continue
    if mode == "E" and l.strip():
        elems.append(int(l.split(",")[0]))
assert all(ipkon[e - 1] >= 0 for e in elems), "deck element missing from capture"


def f20(v):
    """Most significant digits that fit CalculiX's 20-character numeric fields."""
    for d in range(17, 5, -1):
        t = f"{float(v):.{d}g}"
        if len(t) <= 20:
            return t
    raise ValueError(v)


fmt = (lambda v: f"{v:.6e}") if round7 else f20
span = 1.0 - lam0
with open(out, "w") as o:
    w = lambda s: o.write(s + "\n")
    w(f"** restart of {inp} from capture {snap}: accepted release lam0={lam0!r}, first increment {dlam!r}"
      + (", stresses rounded to 7 digits" if round7 else ", full-precision stresses"))
    for l in lines[:i_amp]:
        if l.upper().startswith("*BOUNDARY"):
            break
        w(l)
    # node sets defined between the amplitudes and the first step (e.g. crop_deck.py's Ncut)
    k = i_amp
    while k < steps[0]:
        if up[k].startswith("*NSET"):
            w(lines[k]); k += 1
            while k < steps[0] and not lines[k].startswith("*"):
                if lines[k].strip(): w(lines[k])
                k += 1
        else:
            k += 1
    w("*BOUNDARY"); [w(l) for l in bnd]
    w(f"*AMPLITUDE, NAME=UPR\n0., {f20(lam0)}, {f20(span)}, 1.")
    w(f"*AMPLITUDE, NAME=DOWNR\n0., {f20(1 - lam0)}, {f20(span)}, 0.")
    w("*INITIAL CONDITIONS, TYPE=TEMPERATURE\nNall, 1.")
    w("*INITIAL CONDITIONS, TYPE=STRESS")
    for e in elems:
        for ip in range(mint):
            w(f"{e}, {ip + 1}, " + ", ".join(fmt(v) for v in sti[e - 1, ip]))
    if crown:
        w(f"*NSET, NSET=Ncrown\n{crown},")
    w("*STEP, INC=2000\n*STATIC")
    w(f"{f20(dlam)}, {f20(span)}, 1e-6, 0.05")
    w("*TEMPERATURE\nNall, 1.")
    w("*DLOAD, AMPLITUDE=UPR"); [w(l) for l in grav]
    w("*CLOAD, AMPLITUDE=DOWNR"); [w(l) for l in cload]
    if crown:
        w("*NODE PRINT, NSET=Ncrown\nU")
    w("*END STEP")
print(f"lam0 {lam0!r} dlam {dlam!r}: {len(elems)} elements x {mint} points, {len(cload)} nodal loads -> {out}")
