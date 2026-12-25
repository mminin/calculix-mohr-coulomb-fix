#!/usr/bin/env python3
"""Issue 029: numeric comparison of the full suite's patched (-mt) outputs against stock.

usage: numdiff.py TARGET_WORK_DIR   (e.g. _work/2.21; reads test-full-patched/ and test-full-stock/)
For every .dat/.frd that differs byte-wise: same token structure (all non-numbers equal, same count of numbers)?
Then the largest |a - b| over the file, divided by the largest |b| of that file (scale-free round-off measure).
.frd user header lines (1U...: dates, compile time) are skipped. Prints one line per file, sorted by that measure, then a summary."""
import os
import re
import sys

NUM = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+)(?:[EeDd][-+]?\d+)?|[-+]?\d+(?:[Ee][-+]?\d+)?")


def toks(p):
    nums, rest = [], []
    for line in open(p, errors="replace"):
        if line.lstrip().startswith("1U"):                          # .frd user header: dates, compile time
            continue
        nums += [float(x.replace("D", "E").replace("d", "e")) for x in NUM.findall(line)]
        rest.append("".join(NUM.sub("#", line).split()))   # spacing varies with the sign
    return nums, rest


w = sys.argv[1]
pa, st = f"{w}/test-full-patched", f"{w}/test-full-stock"
rows = []
for f in sorted(os.listdir(pa)):
    if not f.endswith((".dat", ".frd")) or not os.path.exists(f"{st}/{f}"):
        continue
    a, b = open(f"{pa}/{f}", "rb").read(), open(f"{st}/{f}", "rb").read()
    if a == b:
        continue
    (na, ra), (nb, rb) = toks(f"{pa}/{f}"), toks(f"{st}/{f}")
    if ra != rb or len(na) != len(nb):
        rows.append((float("inf"), f, f"structure differs ({len(na)} vs {len(nb)} numbers)"))
        continue
    if not nb:
        rows.append((0.0, f, "only date/time differ")); continue
    scale = max(abs(x) for x in nb) or 1.0
    d = max(abs(x - y) for x, y in zip(na, nb)) / scale
    rows.append((d, f, ""))
rows.sort()
for d, f, note in rows:
    print(f"{d:10.3e}  {f}  {note}")
import math
fin = [d for d, _, _ in rows if math.isfinite(d)]
print(f"\n{len(rows)} differing files; structure differs: {len(rows) - len(fin)}; max relative diff "
      f"<1e-10: {sum(d < 1e-10 for d in fin)}, <1e-6: {sum(d < 1e-6 for d in fin)}, <1e-3: {sum(d < 1e-3 for d in fin)}, larger: {sum(d >= 1e-3 for d in fin)}")
