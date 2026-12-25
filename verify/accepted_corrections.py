#!/usr/bin/env python3
"""Issue 021: how loosely were increments accepted?

usage: accepted_corrections.py JOB.cvg JOB.sta [STEP]

An attempt is accepted when the .sta file lists it without the 'U' (unconverged) mark.
For each accepted attempt, the last .cvg iteration gives the residual and the actual
displacement correction (in percent) at acceptance. Prints the number of accepted
increments, how many had an actual correction above 1 % (the default criterion), and the
largest one.
"""
import sys


def main(cvg, sta, step=None):
    last = {}
    for line in open(cvg):
        a = line.split()
        if len(a) == 9 and all(x.lstrip("-").isdigit() for x in a[:5]):
            key = (int(a[0]), int(a[1]), int(a[2]))
            last[key] = (float(a[5]), float(a[6]))
    accepted = []
    for line in open(sta):
        a = line.split()
        if len(a) >= 6 and a[0].isdigit() and a[1].isdigit() and a[2].isdigit():
            key = (int(a[0]), int(a[1]), int(a[2]))
            if step is not None and key[0] != step:
                continue
            if key in last:
                accepted.append((key, *last[key]))
    loose = [x for x in accepted if x[2] > 1.0]
    worst = max(accepted, key=lambda x: x[2]) if accepted else None
    print(f"accepted {len(accepted)}  correction > 1 %: {len(loose)}  "
          f"largest {worst[2]:.3g} % at step/inc/att {worst[0]}" if worst else "no accepted increments")
    return accepted, loose


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
