#!/usr/bin/env python3
"""Issue 027: native check of *STATIC,RELAXATION attempt control on the r160 reproducer.

Runs tests/data/issue020-r160.inp with its release step as *STATIC,RELAXATION and small STEPS budgets, so that
attempts run out of pseudo-steps before equilibrium, and checks from job.log and job.sta:
  1. accepted only at equilibrium: every increment in the .sta (a converged increment) has, as its last
     relaxation line, one that reached equilibrium;
  2. a failed attempt is cut back: within one increment attempt there is at most one 'NO EQUILIBRIUM' line, and
     it is the attempt's last relaxation line (no further iteration runs another full relaxation).
usage: check_attempts.py BINARY OUTDIR [STEPS ...]   (default STEPS 200 2000; exit 0 if all checks pass)
"""
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
binary, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
budgets = [int(s) for s in sys.argv[3:]] or [200, 2000]
deck = (ROOT / "tests/data/issue020-r160.inp").read_text()
assert deck.count("*STATIC\n") == 1, "r160: expected one *STATIC card"
INC = re.compile(r"^ increment (\d+) attempt (\d+)")
REL = re.compile(r"relaxation: step (\d+) increment (\d+) (\d+) pseudo-steps, unbalanced ratio (\S+) \((.*?)[;)]")
ok = True
for steps in budgets:
    d = out / f"steps{steps}"
    d.mkdir(parents=True, exist_ok=False)
    (d / "job.inp").write_text(deck.replace("*STATIC\n", f"*STATIC,RELAXATION,STEPS={steps}\n"))
    env = {k: v for k, v in os.environ.items() if not k.startswith("CCX_")}
    env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", CCX_MC_TCUT_RATIO="0.2840254")
    with open(d / "job.log", "w") as log:
        try:
            rc = subprocess.run([str(binary), "-i", "job"], cwd=d, env=env, stdout=log, stderr=subprocess.STDOUT,
                                timeout=1800).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    cur, last, fails, after_failure = None, {}, {}, []
    for line in open(d / "job.log", errors="replace"):
        m = INC.match(line)
        if m:
            cur = (int(m.group(1)), int(m.group(2)))
            continue
        m = REL.search(line)
        if m and cur:
            if fails.get(cur, 0):
                after_failure.append(f"increment {cur[0]} attempt {cur[1]}: relaxation after a failed one")
            eq = m.group(5) == "equilibrium"
            if not eq and m.group(5).startswith("NO EQUILIBRIUM"):
                fails[cur] = fails.get(cur, 0) + 1
            last[cur] = (eq, m.group(5))
    accepted = []
    if (d / "job.sta").exists():
        for line in open(d / "job.sta"):
            p = line.split()
            if len(p) == 7 and p[0].isdigit() and p[2].isdigit():
                accepted.append((int(p[1]), int(p[2])))
    bad1 = [f"increment {i} attempt {a}: {last.get((i, a), (False, 'no relaxation line'))[1]}"
            for i, a in accepted if not last.get((i, a), (False,))[0]]
    bad2 = [f"increment {i} attempt {a}: {n} failed relaxations" for (i, a), n in fails.items() if n > 1]
    bad2 += after_failure
    text = (d / "job.log").read_text(errors="replace")
    native_stop = (rc == 0 and bool(accepted) or
                   rc == 201 and bool(fails) and "*ERROR: too many cutbacks" in text)
    if fails and not (d / "job.relax").is_file():
        native_stop = False
    if not native_stop or not last:
        print("  FAIL missing native equilibrium/budget-cutback evidence or abnormal solver exit")
    print(f"STEPS={steps}: exit {rc}, {len(accepted)} increments accepted, {sum(fails.values())} failed attempts, "
          f".relax {'written' if (d / 'job.relax').exists() else 'absent'}")
    for b in bad1:
        print("  FAIL accepted without equilibrium:", b)
    for b in bad2:
        print("  FAIL no cutback after a failed attempt:", b)
    ok &= not bad1 and not bad2 and native_stop and bool(last)
print("PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
