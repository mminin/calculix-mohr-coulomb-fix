"""Native material-point check of CCX_MC_VISCOSITY (patch 0033).

Random 3D strain states with random plastic history, sharp surface with tension cut-off, dtime = 1:
  off      identical to a build without the patch (bitwise), if --reference is given
  on       stress and plastic state equal the Duvaut-Lions mixture of trial and rate-independent return
  tangent  equals central differences of the stress away from regime switches
usage (repo root): check_viscosity_point.py SOURCE_DIR 2.21|master [--reference LIB.so]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
PHI, PSI, E, NU, C, RATIO = np.radians(68.7171), np.radians(15.), 30e9, .25, 1.833498e6, .2840254


def points(n=4000):
    rng = np.random.default_rng(33)
    strain = rng.normal(size=(n, 6))*3e-4; strain[:, :3] -= rng.uniform(0, 4e-4, (n, 1))
    history = np.zeros((n, 7)); history[:, 1:] = rng.normal(size=(n, 6))*2e-5; history[:, 0] = rng.uniform(0, 1e-3, n)
    return strain, history


def child(lib, out, tau):
    from newton_direction import native_material
    k = lambda a: (1+np.sin(a))/(1-np.sin(a))
    constants = np.array([E, NU, k(PHI), k(PSI), 0., 0., 0.])
    strain, history = points()
    with native_material(lib, RATIO) as update:
        if tau: os.environ['CCX_MC_VISCOSITY'] = repr(tau)   # read once, at the first material call
        s, st, T = update(constants, C, strain, history)
        h = 1e-10; fd = np.zeros_like(T)
        for j in range(6):
            d = np.zeros(6); d[j] = h
            fd[:, :, j] = (update(constants, C, strain+d, history)[0]-update(constants, C, strain-d, history)[0])/(2*h)
            if j >= 3: fd[:, :, j] /= 2      # tensor shear strain in, engineering-shear tangent out
        np.savez(out, s=s, st=st, T=T, fd=fd)


def main():
    p = argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('target', choices=('2.21', 'master'))
    p.add_argument('--reference'); a = p.parse_args()
    from material_point import build_library
    with tempfile.TemporaryDirectory() as tmp:
        lib = f'{tmp}/mc.so'; build_library(a.target, a.source, lib)
        def run(library, tau):
            out = f'{tmp}/r.npz'
            subprocess.run([sys.executable, __file__, '--child', str(library), out, repr(tau)], check=True, stdout=subprocess.DEVNULL)
            return dict(np.load(out))
        off = run(lib, 0.); strain, history = points()
        report = dict(points=len(strain), yielding=int((abs(off['st']-history).max(1) > 0).sum()))
        ok = report['yielding'] > 500
        if a.reference:
            ref = run(a.reference, 0.)
            report['off_bitwise_identical'] = all(np.array_equal(off[k], ref[k]) for k in ('s', 'st', 'T'))
            ok &= report['off_bitwise_identical']
        G = E/2/(1+NU); D = np.zeros((6, 6)); D[:3, :3] = E*NU/((1+NU)*(1-2*NU)); D[range(6), range(6)] += 2*G
        trial = (strain-history[:, 1:])@D
        for tau in (.01, .5, 10.):
            r = run(lib, tau); w = tau/(tau+1)
            y = abs(off['st']-history).max(1) > 0
            smooth = abs(off['fd']-off['T']).max((1, 2))/E < 1e-3
            report[f'tau {tau:g}'] = q = dict(
                stress_error_over_c=float(abs(r['s']-((1-w)*off['s']+w*trial)).max()/C),
                state_error=float(abs(r['st']-((1-w)*off['st']+w*history)).max()),
                tangent_error_over_E=float((abs(r['fd']-r['T']).max((1, 2))/E)[smooth].max()),
                smooth_yielding_points=int((smooth & y).sum()))
            ok &= q['stress_error_over_c'] < 1e-9 and q['state_error'] < 1e-14 and q['tangent_error_over_E'] < 2e-3 and q['smooth_yielding_points'] > 500
        report['passed'] = bool(ok); print(json.dumps(report, indent=1)); sys.exit(not ok)


if __name__ == '__main__':
    if sys.argv[1:2] == ['--child']: child(sys.argv[2], sys.argv[3], float(sys.argv[4]))
    else: main()
