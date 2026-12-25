#!/usr/bin/env python3
"""Turn a reproducer deck into an equilibrium check: loads held at lam0 (no increment).
usage: hold_deck.py IN.inp OUT.inp"""
import sys, re
s = open(sys.argv[1]).read().split("\n")
for i, l in enumerate(s):
    if l.upper().startswith("*AMPLITUDE, NAME=UPR"):
        a = s[i + 1].split(","); s[i + 1] = f"0., {a[1].strip()}, {a[2].strip()}, {a[1].strip()}"
    if l.upper().startswith("*AMPLITUDE, NAME=DOWNR"):
        a = s[i + 1].split(","); s[i + 1] = f"0., {a[1].strip()}, {a[2].strip()}, {a[1].strip()}"
    if l.upper().startswith("*STATIC"):
        a = s[i + 1].split(","); s[i + 1] = f"{a[0].strip()}, {a[0].strip()}, 1e-6, {a[0].strip()}"
open(sys.argv[2], "w").write("\n".join(s))
