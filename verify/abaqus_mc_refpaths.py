"""Issue 024: run the independent reference alone along every check path (no native code).

  python3 verify/abaqus_mc_refpaths.py [--only NAMES]

Reports, per path, the active sets and any increment where the reference finds no
admissible return (and that increment's principal trial stress).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from abaqus_mc_reference import AbaqusMCReference  # noqa: E402
from abaqus_mc_point import paths, E, NU, PHI, C, RATIO  # noqa: E402


def main(only=None):
    bad = 0
    for name, psi, cap, eps, e, table, strains in paths():
        if only and not any(o in name for o in only.split(",")):
            continue
        ref = AbaqusMCReference(E, NU, PHI, psi, C, eps=eps, e=(e or None), ratio=RATIO if cap else None, table=table)
        st, sets, msg = np.zeros(7), set(), ""
        for n, x in enumerate(strains):
            try:
                s, out, a = ref.update(x, st)
            except RuntimeError as er:
                el = np.asarray(x) - st[1:]
                sig = ref.G2 * el
                sig[:3] += ref.lam * el[:3].sum()
                w = np.linalg.eigvalsh(np.array([[sig[0], sig[3], sig[4]], [sig[3], sig[1], sig[5]], [sig[4], sig[5], sig[2]]]))
                msg = f"FAIL at {n + 1}: {er}; trial {np.round(w / 1e6, 5)} MPa"
                bad += 1
                break
            sets.add(a)
            st = out
        print(f"{name:46s} {msg or 'ok'}  sets {sorted(sets)}", flush=True)
    return bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only")
    sys.exit(1 if main(ap.parse_args().only) else 0)
