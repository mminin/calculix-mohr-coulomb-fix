"""Run the benchmarks and print one line per check.

usage: python3 run.py <work dir> patched=<ccx binary> [stock=<ccx binary>] [only=<name>,<name>...]
names: state, initial_state, nlgeom, keywords, uniaxial, apex, apex_stiffness, nonassociated, riks, erosion, eroding_contact, tunnel, viscosity (0033 on the case-A crop) (the default set), edge (issue 007),
also riks_restart (0021+ branch direction across restarts), newton_damping (0020+ optional residual backtracking), riks_plateau (0019+ exact perfectly plastic paths), rankine (core 0017+ load/unload/restart), thermal_cohesion (0018+ temperature endpoints), riks_arch (published collapse curve), riks_footing (Prandtl limit load), erosion_cutoff and riks_cavity (core 0017+ or older external overlay), and aster, aster_tunnel, mfront,
edge_mfront (need code_aster in docker or TFEL).
Without a stock binary the negative controls are skipped.
Exit code 0 if no check fails (statuses in common.py), 1 otherwise.
"""
import os
import sys
import time

import apex
import apex_stiffness
import aster
import aster_tunnel
import edge
import edge_mfront
import eroding_contact
import element_erosion
import erosion_cutoff
import keywords
import initial_state
import mfront
import nlgeom
import newton_damping
import nonassociated
import riks
import riks_arch
import riks_cavity
import riks_footing
import riks_plateau
import riks_restart
import rankine
import state
import thermal_cohesion
import tunnel
import uniaxial
import viscosity
from common import FAILING

BENCHMARKS = dict(state=state, initial_state=initial_state, erosion=element_erosion, eroding_contact=eroding_contact, nlgeom=nlgeom, keywords=keywords, uniaxial=uniaxial, apex=apex, apex_stiffness=apex_stiffness, nonassociated=nonassociated, riks=riks, riks_arch=riks_arch, riks_footing=riks_footing, tunnel=tunnel, aster=aster, aster_tunnel=aster_tunnel,
                  mfront=mfront, edge=edge, edge_mfront=edge_mfront, erosion_cutoff=erosion_cutoff, riks_cavity=riks_cavity, rankine=rankine, thermal_cohesion=thermal_cohesion, riks_plateau=riks_plateau, newton_damping=newton_damping, riks_restart=riks_restart, viscosity=viscosity)
DEFAULT = ("state", "initial_state", "nlgeom", "keywords", "uniaxial", "apex", "apex_stiffness", "nonassociated", "riks", "erosion", "eroding_contact", "tunnel", "viscosity")


def main(argv):
    if len(argv) < 2:
        sys.exit(__doc__)
    root, args = argv[0], dict(a.split("=", 1) for a in argv[1:])
    if "patched" not in args:
        sys.exit("a patched=<binary> argument is required")
    names = args.get("only", ",".join(DEFAULT)).split(",")
    results = []
    for name in names:
        t0 = time.time()
        res = BENCHMARKS[name].run(os.path.join(root, name), args["patched"], args.get("stock"))
        for r in res:
            print(f"{r.status:7s} {r.check:32s} {r.detail}", flush=True)
        print(f"        ({name}: {time.time() - t0:.0f} s)", flush=True)
        results += res
    bad = [r for r in results if r.status in FAILING]
    counts = {s: sum(r.status == s for r in results) for s in ("pass", "ctrl", "xfail", "fail", "xpass", "noctrl")}
    print("summary: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print("OK: every check passed" if not bad else f"FAILED: {len(bad)} check(s)")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
