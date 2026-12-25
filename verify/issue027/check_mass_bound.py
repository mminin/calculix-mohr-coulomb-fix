#!/usr/bin/env python3
"""Native old-code failure and closed-form elastic unloading regression.

Checks all printed integration points, top displacements, complete checkpoint
plastic state and stresses, native process exits and the equilibrium decision.
This small regression does not qualify the large original excavation decks.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'verify/issue028'))
from resume import sha256
from check_r160_restart import displacements, fields


def printed(path):
    values = {'u': [], 'stress': [], 'peeq': []}
    mode = None
    block_has_rows = False
    for line in path.read_text().splitlines():
        title = line.strip().lower()
        if title.startswith('displacements ('):
            mode = 'u'
            block_has_rows = False
        elif title.startswith('stresses ('):
            mode = 'stress'
            block_has_rows = False
        elif title.startswith('equivalent plastic strain ('):
            mode = 'peeq'
            block_has_rows = False
        else:
            row = line.split()
            if mode and row and row[0].isdigit():
                skip = 1 if mode == 'u' else 2
                values[mode].append([float(x) for x in row[skip:]])
                block_has_rows = True
            elif mode and block_has_rows:
                mode = None
    return {name: np.asarray(data) for name, data in values.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--temperature', action='store_true',
                        help='check two increments with a 100-fold temperature-dependent stiffness increase')
    parser.add_argument('--no-baseline', action='store_true',
                        help='skip the old-code negative control (baseline binary not available); the candidate checks are unchanged')
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    fixture = ROOT/('tests/data/issue027-temperature-unloading.inp' if args.temperature
                    else 'tests/data/issue027-elastic-unloading.inp')
    increments = 2 if args.temperature else 1
    report = dict(scope=__doc__, input_sha256=sha256(fixture), temperature_change=args.temperature, passed=False, runs={})
    try:
        runs = (('candidate', args.candidate),) if args.no_baseline else (('baseline', args.baseline), ('candidate', args.candidate))
        report['baseline_skipped'] = args.no_baseline
        for name, binary in runs:
            binary = binary.resolve()
            directory = output/name
            directory.mkdir()
            (directory/'job.inp').write_bytes(fixture.read_bytes())
            env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
            env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
            start = time.monotonic()
            with (directory/'job.log').open('w') as log:
                native = subprocess.run([str(binary), '-i', 'job'], cwd=directory, env=env,
                                        stdout=log, stderr=subprocess.STDOUT, timeout=120)
            result = dict(native_exit=native.returncode, elapsed_seconds=time.monotonic()-start,
                          binary_sha256=sha256(binary), log_sha256=sha256(directory/'job.log'))
            report['runs'][name] = result
            log = (directory/'job.log').read_text(errors='replace')
            accepted = [row.split() for row in (directory/'job.sta').read_text().splitlines()
                        if len(row.split()) == 7 and row.split()[2].isdigit()]
            if name == 'baseline':
                if not (native.returncode == 201 and not accepted and 'NO EQUILIBRIUM' in log
                        and '*ERROR: too many cutbacks' in log and (directory/'job.relax').is_file()):
                    raise ValueError('baseline did not reproduce the native mass-instability budget failure')
                result['recognized_old_code_failure'] = True
                continue
            decisions = re.findall(r'relaxation:.*?unbalanced ratio (\S+) \(equilibrium\)', log)
            if native.returncode or len(accepted) != increments or len(decisions) != increments or any(not np.isfinite(float(v)) or float(v) >= 1e-8 for v in decisions):
                raise ValueError('candidate did not accept exactly the expected equilibrated increments')
            data = printed(directory/'job.dat')
            if data['u'].shape != (4*increments, 3) or data['stress'].shape != (8*increments, 6) or data['peeq'].shape != (8*increments, 1):
                raise ValueError('missing printed displacement/stress/PEEQ fields')
            expected_u = np.zeros((4*increments, 3))
            expected_u[:, 0] = (.5-1.2)/(1000/(2*(1+.25)))
            if args.temperature:
                expected_u[4:, 0] /= 100
            expected_stress = np.zeros((8*increments, 6))
            expected_stress[:, 4] = .5
            for actual, expected in ((data['u'], expected_u), (data['stress'], expected_stress),
                                     (data['peeq'], np.zeros((8*increments, 1)))):
                if not np.all(np.isfinite(actual)) or not np.allclose(actual, expected, rtol=1e-6, atol=1e-10):
                    raise ValueError('candidate differs from closed-form elastic unloading')
            state, stress = fields(directory/'job.rout')
            if not np.allclose(state, 0., rtol=0., atol=1e-10):
                raise ValueError('candidate retained an incorrect plastic state')
            if not np.allclose(stress.reshape(8, 6), expected_stress[-8:], rtol=1e-6, atol=1e-10):
                raise ValueError('candidate checkpoint stresses differ from closed form')
            native_u = displacements(directory/'job.rout')
            expected_native_u = np.zeros((8, 3))
            expected_native_u[4:, 0] = expected_u[-1, 0]
            if native_u.shape != (8, 3) or not np.allclose(native_u, expected_native_u, rtol=1e-6, atol=1e-10):
                raise ValueError('candidate checkpoint displacements differ from closed form')
            result.update(equilibrium_ratio=float(decisions[-1]), equilibrium_ratios=[float(v) for v in decisions], all_printed_fields_match=True,
                          full_checkpoint_state_matches=True, full_checkpoint_displacements_match=True, expected_top_ux=expected_u[::4, 0].tolist(),
                          expected_shear_stress=.5)
        report['passed'] = True
        print('PASS: ' + ('' if args.no_baseline else 'old native budget failure; ') + 'corrected equilibrium and complete fields match closed form')
    finally:
        (output/'results.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
