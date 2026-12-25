"""Shared helpers for the benchmarks: running ccx in fresh directories, reading results, outcomes.

Every check reports Outcome records. status is one of
  pass   the patched binary meets the criterion
  fail   it does not
  xfail  a known limitation (KNOWN_ISSUES.md) behaves as documented
  xpass  a known limitation no longer shows: the documentation is out of date, which also fails the run
  ctrl   a negative control: the stock binary is wrong where the bug says it must be
  noctrl a negative control that did not show the bug, so the check cannot tell the binaries apart: fails
"""
import os
import shutil
import subprocess
import sys
from dataclasses import dataclass

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
# Keep benchmark modules ahead of verification helpers with the same name.
sys.path.append(os.path.join(HERE, "..", "verify"))
from element import T, read_dat  # noqa: E402,F401
from mc_reference import MohrCoulomb, drive, to_tensor, to_vec  # noqa: E402,F401

FAILING = ("fail", "xpass", "noctrl")


@dataclass
class Outcome:
    check: str
    status: str
    detail: str


def fresh(d):
    """A generated run directory: never reuse a previous job's outputs."""
    if os.path.exists(d):
        shutil.rmtree(d)
    os.makedirs(d)
    return d


def write(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def run_ccx(binary, d, job="job", threads=1, timeout=None):
    """Run ccx on d/job.inp; return the exit code, or None if it ran out of time."""
    with open(os.path.join(d, "ccx.log"), "w") as log:
        try:
            return subprocess.run([binary, job], cwd=d, stdout=log, stderr=subprocess.STDOUT, timeout=timeout,
                                  env=dict(os.environ, OMP_NUM_THREADS=str(threads))).returncode
        except subprocess.TimeoutExpired:
            return None


def nonconvergence(d, rc):
    """Recognize CalculiX's convergence stop, excluding crashes and timeouts.

    The pinned Linux builds exit 201 through FORTRAN(stop). Require the final
    *ERROR diagnostic as well: input errors use the same exit code.
    """
    if rc != 201:
        return False
    log = os.path.join(d, "ccx.log")
    if not os.path.exists(log):
        return False
    with open(log) as f:
        errors = [line.strip().lower() for line in f if line.lstrip().lower().startswith("*error")]
    return bool(errors) and errors[-1].startswith((
        "*error: too many cutbacks",
        "*error: increment size smaller than minimum",
        "*error: too many iterations needed",
        "*error: solution seems to diverge;",
    ))


def stage(root, case, tag, lines):
    """Write the deck of one case for one binary into a fresh directory and return it."""
    d = fresh(os.path.join(root, case, tag))
    write(os.path.join(d, "job.inp"), lines)
    return d


def read_dat_elements(fn):
    """{element: (stresses, PEEQ)} of integration point 1, one row per printed increment."""
    S, P, mode = {}, {}, None
    with open(fn) as f:
        for line in f:
            if "stresses (elem" in line:
                mode = "S"; continue
            if "equivalent plastic strain" in line:
                mode = "P"; continue
            q = line.split()
            if not q:
                continue
            if mode and len(q) >= 3 and q[1] == "1" and q[0].isdigit():
                e = int(q[0])
                if mode == "S":
                    S.setdefault(e, []).append([float(x) for x in q[2:8]])
                else:
                    P.setdefault(e, []).append(float(q[2]))
            elif mode and not q[0].isdigit():
                mode = None
    return {e: (np.array(S.get(e, [])), np.array(P.get(e, []))) for e in set(S) | set(P)}


def last_time(sta):
    """Total time reached according to the .sta file (0 if none). Columns: step, increment, attempt,
    iterations, total time, step time, increment time."""
    t = 0.0
    if os.path.exists(sta):
        with open(sta) as f:
            for line in f:
                q = line.split()
                if len(q) >= 7 and q[0].isdigit():
                    t = float(q[4])
    return t


def rel(a, b, floor=1e-300):
    return abs(a - b) / max(abs(b), floor)
