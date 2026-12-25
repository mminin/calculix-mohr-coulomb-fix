"""Issue 010: actual mixed-control Newton solves must use the full tangent.

Three recorded material paths, in static and implicit dynamic steps, with stress and PEEQ checked at every
increment. The corrected tangent needs at most six iterations per increment;
the 0001-0005 binary needs 7/9/10. Stock has other constitutive bugs, so it
cannot isolate this change and is ignored here.

Isolated control:
python3 benchmarks/nonassociated.py WORK patched=FIXED before=BINARY_0001_0005
python3 benchmarks/nonassociated.py WORK patched=FIXED before=BINARY_0001_0006 mode=dynamic
"""
import os
import sys

from common import FAILING, Outcome
import edge

LIMIT = 6


def attempt(root, tag, binary, material, path, dynamic=False):
    stress, peeq = edge.reference(material, path)
    case = path["name"] + ("_dynamic" if dynamic else "")
    ds, dp, detail = edge.measure(root, case, tag, binary,
                                  edge.deck(material, path, stress, mixed=True, dynamic=dynamic), stress, peeq, mixed=True)
    filename = os.path.join(root, case, tag, "job.sta")
    iterations = []
    if os.path.exists(filename):
        with open(filename) as source:
            for line in source:
                row = line.split()
                if len(row) == 7 and row[0].isdigit() and row[2].isdigit():
                    iterations.append(int(row[3]))
    valid = ds <= 5e-3 and dp <= 5e-3
    return valid, max(iterations, default=0), detail


def run(root, patched, stock=None, *, before=None, mode="all"):
    if mode not in ("static", "dynamic", "all"):
        raise ValueError("mode must be static, dynamic or all")
    modes = (False, True) if mode == "all" else (mode == "dynamic",)
    material, paths = edge.load_paths()
    out = []
    for path in paths:
        for dynamic in modes:
            case = path["name"] + ("_dynamic" if dynamic else "")
            valid, count, detail = attempt(root, "patched", patched, material, path, dynamic)
            out.append(Outcome(f"nonassociated/{case}",
                               "pass" if valid and 0 < count <= LIMIT else "fail",
                               detail + f"; maximum allowed iterations {LIMIT}"))
            if before:
                valid, count, detail = attempt(root, "before", before, material, path, dynamic)
                out.append(Outcome(f"nonassociated/{case}",
                                   "ctrl" if valid and count > LIMIT else "noctrl", "comparison: " + detail))
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    args = dict(arg.split("=", 1) for arg in sys.argv[2:])
    if "patched" not in args or set(args)-{"patched", "before", "mode"}:
        sys.exit(__doc__)
    outcomes = run(sys.argv[1], args["patched"], before=args.get("before"), mode=args.get("mode", "all"))
    for outcome in outcomes:
        print(f"{outcome.status:7s} {outcome.check} {outcome.detail}")
    sys.exit(1 if any(outcome.status in FAILING for outcome in outcomes) else 0)
