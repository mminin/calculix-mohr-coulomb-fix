#!/usr/bin/env python3
"""Issue 028: split a deck's release step into N shorter steps that write restart files.

usage: split_release.py IN.inp OUT.inp N

The release step is the last *STEP of the deck (a *STATIC step). It becomes N steps of 1/N of its period each,
identical otherwise, with *RESTART, WRITE, FREQUENCY=1 so that CalculiX writes jobname.rout at the end of every
step. Amplitudes the release step uses are step-time amplitudes; they are rewritten as TOTAL TIME amplitudes
(new names <NAME>_TT, abscissae shifted by the total time at which the release step starts), so the loads follow
exactly the same path across the step boundaries. The initial and maximum increments are capped at the new
period. Everything else is copied unchanged. Resume a stopped run with resume.sh.
"""
import re
import sys

src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
assert n >= 1
lines = open(src).read().rstrip("\n").split("\n")
up = [l.upper().replace(" ", "") for l in lines]
starts = [i for i, l in enumerate(up) if l.startswith("*STEP")]
ends = [i for i, l in enumerate(up) if l.startswith("*ENDSTEP")]
assert starts and len(starts) == len(ends), "unbalanced *STEP/*END STEP"
s0, s1 = starts[-1], ends[-1]


def static_card(a, b):
    for i in range(a, b):
        if up[i].startswith("*STATIC"):
            j = i + 1
            while lines[j].startswith("**"):
                j += 1
            return i, j
    raise SystemExit(f"step at line {a + 1} is not a *STATIC step")


def period(a, b):
    i, j = static_card(a, b)
    f = [x.strip() for x in lines[j].split(",")]
    return float(f[1]) if len(f) > 1 and f[1] else 1.0


offset = sum(period(a, b) for a, b in zip(starts[:-1], ends[:-1]))   # total time at the release step's start
si, sj = static_card(s0, s1)
f = [x.strip() for x in lines[sj].split(",")]
dt0 = float(f[0]) if f and f[0] else None
per = float(f[1]) if len(f) > 1 and f[1] else 1.0
rest = f[2:]
p = per / n

# amplitudes used in the release step -> TOTAL TIME versions
used = sorted(set(m.upper() for i in range(s0, s1) for m in re.findall(r"AMPLITUDE\s*=\s*([^,\s]+)", lines[i], re.I)))
newamp, rename = {}, {}
for name in used:
    k = next((i for i, l in enumerate(up) if l.startswith("*AMPLITUDE") and f"NAME={name}" in l.split(",")), None)
    if k is None:
        raise SystemExit(f"amplitude {name} not defined")
    if "TIME=TOTALTIME" in up[k]:
        continue
    j = k + 1
    vals = []
    while j < len(lines) and not lines[j].startswith("*"):
        vals += [float(x) for x in lines[j].replace(",", " ").split()]
        j += 1
    pts = [(vals[2 * q] + offset, vals[2 * q + 1]) for q in range(len(vals) // 2)]
    rename[name] = name + "_TT"
    newamp[k] = [f"*AMPLITUDE, NAME={name}_TT, TIME=TOTAL TIME"] + [f"{t!r}, {v!r}" for t, v in pts]


def ren(l):
    return re.sub(r"(AMPLITUDE\s*=\s*)([^,\s]+)", lambda m: m.group(1) + rename.get(m.group(2).upper(), m.group(2)),
                  l, flags=re.I)


# insert the new amplitude definitions right after each original block
head2, i = [], 0
while i < s0:
    head2.append(lines[i])
    if i in newamp:
        j = i + 1
        while j < s0 and not lines[j].startswith("*"):
            head2.append(lines[j]); j += 1
        head2 += newamp[i]
        i = j
        continue
    i += 1
block = [ren(l) for l in lines[s0:s1 + 1]]
k_static = si - s0
steps = []
for q in range(n):
    b = list(block)
    d0 = p if dt0 is None else min(dt0, p)
    data = [repr(d0), repr(p)] + rest
    if len(data) >= 4 and data[3]:
        data[3] = repr(min(float(data[3]), p))
    b[sj - s0] = ", ".join(data)
    b.insert(sj - s0 + 1, "*RESTART, WRITE, FREQUENCY=1")
    steps += [f"** release part {q + 1} of {n} (issue 028 split), period {p!r}"] + b
open(out, "w").write("\n".join(head2 + steps + lines[s1 + 1:]) + "\n")
print(f"{out}: release step split into {n} steps of {p!r}; total time offset {offset!r}; "
      f"amplitudes {', '.join(f'{a}->{b}' for a, b in rename.items()) or 'none'}")
