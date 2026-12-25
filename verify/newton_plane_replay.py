"""Replay and finite-difference every active-plane material tangent in a capture.

Narrow scope: small-strain CPE8, one perfectly plastic Mohr-Coulomb material
with explicit properties at temperature one, seven state variables and only
native plane-expansion MPCs. Uses independent Q8 strains and the actual native
material library. A perturbation can cross a nonsmooth branch; a failed finite
difference check alone does not establish an incorrect tangent.

python3 verify/newton_plane_replay.py SNAPSHOT --library POINT.so \
    --cutoff-ratio .2840254 --output REPORT.json
"""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import time

import numpy as np

from newton_stall import Snapshot, kinematics, unpack


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def replay(directory, library, ratio):
    start = time.monotonic()
    s = Snapshot(directory); m = s.meta; library = Path(library).resolve()
    if (m['nmat'] != 1 or m['nstate'] != 7 or m['itg_bytes'] != 4
            or not np.isfinite(ratio) or ratio <= 0):
        raise ValueError('expected one 32-bit, seven-state material and a positive cutoff ratio')
    elcon = s.read('elcon', (1, m['ntmat'], m['ncmat']+1))
    elastic_rows = s.read('nelcon', (1, 2), s.integer)
    plicon = s.read('plicon', (1, m['ntmat'], 2*m['npmat']+1))
    counts = s.read('nplicon', (1, m['ntmat']+1), s.integer)
    if (elastic_rows[0, 0] != -53 or elastic_rows[0, 1] != 2
            or m['ntmat'] != 2 or elcon[0, 1, 0] != 1. or plicon[0, 1, 0] != 1.
            or counts[0, 0] != 2 or counts[0, 2] != 1):
        raise ValueError('expected an explicit temperature-one, perfectly plastic material row')
    # E, nu, k, m and (patch 0023, ncmat >= 5) the HYPERBOLIC flag; 0 for older captures
    constants = np.zeros(7); row = elcon[0, 1, 1:8]; constants[:len(row)] = row
    E, nu = constants[:2]
    cohesion = float(plicon[0, 1, 1])
    if E <= 0 or cohesion <= 0 or not -1 < nu < .5:
        raise ValueError('invalid material constants')
    elements, nodes, _, B, _ = kinematics(s)
    material = s.read('ielmat', (m['ne'], m['matstride']), s.integer)
    if not np.all(material[elements, 0] == 1):
        raise ValueError('unexpected active material assignment')
    G = E/(2*(1+nu))
    D = np.zeros((6, 6)); D[:3, :3] = E*nu/((1+nu)*(1-2*nu))
    D[np.arange(3), np.arange(3)] += 2*G; D[3:, 3:] = 2*G*np.eye(3)
    pre = s.read('prestr', (m['ne'], 27, 6))[elements] if m['iprestr'] else np.zeros((len(elements), 27, 6))
    strain = np.linalg.solve(D, pre.reshape(-1, 6).T).T.reshape(pre.shape)
    vold = s.read('vold', (m['nk'], m['mt']))
    local = vold[nodes, 1:3].reshape(-1, 16)
    strain[:, :, [0, 1, 3]] += np.einsum('egji,ei->egj', B, local)*np.array([1., 1., .5])
    strain = np.ascontiguousarray(strain)
    history = s.read('xstateini', (m['ne'], 27, 7))[elements].copy()
    original_history = history.copy()
    native_stress = s.read('sti', (m['ne'], 27, 6))[elements]
    native_state = s.read('xstate', (m['ne'], 27, 7))[elements]
    native_tangent = unpack(s.read('xstiff', (m['ne'], 27, 42))[elements])
    wrapper = Path(__file__).with_name('material_batch.c')
    os.environ.pop('CCX_MC_TCUT', None)
    os.environ['CCX_MC_TCUT_RATIO'] = str(ratio)
    os.environ['CCX_MC_SOFT_TANGENT'] = '1'
    with tempfile.TemporaryDirectory(prefix='ccx-material-batch-') as temporary:
        shared = Path(temporary)/'mc_batch.so'
        subprocess.run(shlex.split(os.environ.get('CC', 'cc'))+[
            '-O2', '-shared', '-fPIC', str(wrapper), str(library),
            '-Wl,-rpath,'+str(library.parent), '-o', str(shared)], check=True, capture_output=True)
        function = ct.CDLL(str(shared)).mc_batch
        array = np.ctypeslib.ndpointer(dtype=np.float64, flags='C_CONTIGUOUS')
        function.argtypes = [ct.c_int, array, ct.c_double]+[array]*6
        function.restype = None
        def update(eps):
            stress = np.zeros_like(strain); state = np.zeros_like(history)
            tangent = np.zeros((*strain.shape[:-1], 6, 6)); cut = np.zeros(strain.shape[:-1])
            function(stress.size//6, constants, cohesion, np.ascontiguousarray(eps),
                     history, stress, state, tangent, cut)
            if not all(np.isfinite(a).all() for a in (stress, state, tangent, cut)):
                raise ValueError('nonfinite material replay')
            return stress, state, tangent, cut
        stress, state, tangent, cut = update(strain)
        report = dict(points=int(cut.size), base_cutbacks=int(np.sum(cut < 1)),
                      stress_error_over_c=float(np.max(abs(stress-native_stress))/cohesion),
                      state_error=float(np.max(abs(state-native_state))),
                      tangent_error_over_E=float(np.max(abs(tangent-native_tangent))/E),
                      finite_differences=[])
        for scale in (1e-4, 1e-5, 1e-6):
            h = scale*cohesion/E
            differences = []
            for column in (0, 1, 3):
                delta = np.zeros(6); delta[column] = h*(.5 if column == 3 else 1.)
                plus = update(strain+delta); minus = update(strain-delta)
                numerical = (plus[0]-minus[0])/(2*h)
                error = np.max(abs((numerical-tangent[:, :, :, column])[:, :, [0, 1, 3]]), axis=2)/E
                index = np.unravel_index(np.argmax(error), error.shape)
                differences.append(dict(engineering_strain_column=column,
                    max_active_error_over_E=float(np.max(error)),
                    perturbed_cutbacks=int(np.sum((plus[3] < 1)|(minus[3] < 1))),
                    points_above_1e_5_E=int(np.sum(error > 1e-5)),
                    largest_error_element=int(elements[index[0]]+1), largest_error_gp=int(index[1]+1)))
            report['finite_differences'].append(dict(step_over_c_over_E=scale, columns=differences))
        if not np.array_equal(history, original_history):
            raise ValueError('material replay mutated accepted history')
    report.update(passed=bool(report['base_cutbacks'] == 0 and report['stress_error_over_c'] < 1e-6
                             and report['state_error'] < 1e-8 and report['tangent_error_over_E'] < 1e-6
                             and all(x['perturbed_cutbacks'] == 0 and x['max_active_error_over_E'] < 1e-5
                                     for x in report['finite_differences'][-1]['columns'])),
                  elapsed=time.monotonic()-start, scope=__doc__.split('\n\n')[1],
                  interpretation='Acceptance uses the finest tested perturbation. Larger perturbations '
                                 'can cross a material branch; retain all scales when interpreting discrepancies.',
                  library_sha256=digest(library), wrapper_sha256=digest(wrapper),
                  captured_files_sha256={p.name:digest(p) for p in s.path.iterdir()
                      if p.suffix == '.bin' or p.name == 'meta.json'})
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    parser.add_argument('--library', type=Path, required=True)
    parser.add_argument('--cutoff-ratio', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = replay(args.snapshot, args.library, args.cutoff_ratio)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2))
    raise SystemExit(0 if report['passed'] else 1)
