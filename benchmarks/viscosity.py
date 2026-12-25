"""Optional viscous regularization (patch 0033, CCX_MC_VISCOSITY) on the 180-element case-A crop.

The crop (tests/data/issue020-r160.inp, psi 15 deg) releases the cavity from .573 to full release,
then a constant-load hold of 1e6 relaxation times follows. Plain Newton (option unset) gives the
reference end state. With the option on, the end state must
  - carry no viscous overstress (below 1e-9 of the cohesion at the last converged increment),
  - match the plain Newton end state within 1 % of the largest displacement, and
  - move closer to it as the relaxation time falls (tau 1e-5, then 1e-6).
Unset, the binary prints no overstress at all. The stock binary cannot run this crop to full
release, so there is no negative control.
python3 benchmarks/viscosity.py WORK patched=BINARY
"""
from contextlib import contextmanager
import os
import re
import sys

import numpy as np

from common import FAILING, Outcome, run_ccx, stage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "verify", "issue049"))
from check_hold_state import last_blocks  # noqa: E402

DECK = os.path.join(HERE, "..", "tests", "data", "issue020-r160.inp")
RATIO, COHESION = .2840254, 1.833498e6
HOLD = ["*STEP, INC=2000", "*STATIC", "1e-4, 10., 1e-9, 10.", "*TEMPERATURE", "Nall, 1.",
        "*DLOAD, OP=NEW", "Eall, GRAV, 1.62, 0., -1., 0.", "*CLOAD, OP=NEW",
        "*NODE PRINT, NSET=Nall, FREQUENCY=100000", "U",
        "*EL PRINT, ELSET=Eall, FREQUENCY=100000", "S", "*END STEP"]


@contextmanager
def environment(tau):
    keys = ("CCX_MC_TCUT", "CCX_MC_TCUT_RATIO", "CCX_MC_VISCOSITY")
    previous = {key: os.environ.get(key) for key in keys}
    try:
        for key in keys:
            os.environ.pop(key, None)
        os.environ["CCX_MC_TCUT_RATIO"] = str(RATIO)
        if tau:
            os.environ["CCX_MC_VISCOSITY"] = repr(tau)
        yield
    finally:
        for key, value in previous.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def deck():
    with open(DECK) as f:
        lines = f.read().rstrip("\n").split("\n")
    if not lines[-1].upper().startswith("*END STEP"):
        raise ValueError("unexpected r160 layout")
    return lines + HOLD


def solve(root, case, binary, tau):
    directory = stage(root, case, "patched", deck())
    with environment(tau):
        rc = run_ccx(binary, directory, threads=2, timeout=240)
    if rc != 0:
        raise AssertionError(f"{case}: exit {rc}, see {directory}")
    with open(os.path.join(directory, "ccx.log")) as f:
        over = [float(x) for x in re.findall(r"viscous overstress = (\S+) of the cohesion", f.read())]
    blocks = last_blocks(os.path.join(directory, "job.dat"))
    u = blocks["displacements"][1]
    return directory, u[np.argsort(u[:, 0]), 1:3], blocks["stresses"][1][:, 2:6], over


def run(root, patched, stock=None):
    outcomes = []
    try:
        _, u0, s0, over0 = solve(root, "plain", patched, 0.)
        assert not over0, "overstress printed with the option unset"
        scale = abs(u0).max()
        rows = {}
        for tau in (1e-5, 1e-6):
            directory, u, s, over = solve(root, f"tau{tau:g}", patched, tau)
            assert over and over[-1] < 1e-9, f"tau {tau:g}: final overstress {over[-1] if over else None} of c"
            rows[tau] = (abs(u-u0).max()/scale, abs(s-s0).max()/COHESION, max(over), over[-1], directory)
        (d5, s5, p5, f5, _), (d6, s6, p6, f6, dir6) = rows[1e-5], rows[1e-6]
        assert d5 < .01 and d6 < .01, f"displacement differs from plain Newton by {d5:.3%} / {d6:.3%}"
        assert d6 < d5, f"no convergence as tau falls: {d5:.3%} then {d6:.3%}"
        outcomes.append(Outcome("viscosity/r160_hold", "pass",
                                f"end state vs plain Newton: displacement {d5:.3%} (tau 1e-5), {d6:.3%} (1e-6); "
                                f"stress/c {s5:.3g}, {s6:.3g}; peak overstress/c {p5:.3g}, {p6:.3g}; "
                                f"final {f5:.1e}, {f6:.1e}; see {os.path.dirname(dir6)}"))
    except (OSError, ValueError, AssertionError, IndexError, KeyError) as error:
        outcomes.append(Outcome("viscosity/r160_hold", "fail", str(error)))
    return outcomes


if __name__ == "__main__":
    args = dict(arg.split("=", 1) for arg in sys.argv[2:])
    result = run(sys.argv[1], args["patched"])
    for row in result:
        print(f"{row.status:7s} {row.check} {row.detail}", flush=True)
    raise SystemExit(any(row.status in FAILING for row in result))
