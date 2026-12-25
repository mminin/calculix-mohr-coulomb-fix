#!/usr/bin/env python3
"""Replay static MT outliers at fixed geometry against qualified serial output.

This checks displacement/stress fields and opt3 design responses at 1, 2 and 4
solver threads. It does not qualify modal bases, nonlinear paths, the optimization
chain that generated opt3.inc, or the complete MT suite.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np

CASES = {'2.21': ('beampdepmpc', 'opt3'), 'master': ('beamidset',)}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quantities(path):
    blocks, current, identifiers, values = [], None, [], []

    def finish():
        if current is not None:
            if not values:
                raise ValueError(f'{path}: empty field')
            blocks.append((current, identifiers[:], np.asarray(values)))

    for line in path.read_text().splitlines():
        lower = line.strip().lower()
        if lower.startswith(('displacements (', 'stresses (')):
            finish()
            current, identifiers, values = lower, [], []
            continue
        fields = line.split()
        if current is not None and fields and fields[0].isdigit():
            count = 1 if current.startswith('displacements') else 2
            identifiers.append(tuple(int(value) for value in fields[:count]))
            values.append([float(value.replace('D', 'E')) for value in fields[count:]])
        elif current is not None and values:
            finish()
            current, identifiers, values = None, [], []
        if fields and fields[0] in ('MISESSTRESS', 'MASS'):
            # Only the function-value/gradient table starts with these names.
            for label, value in zip(('function_value', 'gradient_length'), fields[1:3]):
                blocks.append((fields[0]+'/'+label, [],
                               np.asarray([float(value.replace('D', 'E'))])))
    finish()
    if not blocks:
        raise ValueError(f'{path}: no supported physical quantities')
    return blocks


def compare(actual, expected):
    left, right = quantities(actual), quantities(expected)
    if len(left) != len(right):
        raise ValueError('different field/response block count')
    result = []
    for (title, ids, a), (other, refids, b) in zip(left, right):
        if title != other or ids != refids or a.shape != b.shape:
            raise ValueError('different physical field structure')
        error = float(np.max(abs(a-b)))
        scale = float(np.max(abs(b)))
        passed = bool(np.all(np.isfinite(a)) and error <= 1e-12+1e-6*scale)
        result.append(dict(quantity=title, max_absolute_error=error,
                           relative_error=error/max(scale, 1e-30), passed=passed))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=CASES)
    parser.add_argument('binary', type=Path)
    parser.add_argument('serial_work', type=Path, help='qualified test-full-patched directory')
    parser.add_argument('output', type=Path, help='new directory')
    args = parser.parse_args()
    binary, source, output = (p.resolve() for p in (args.binary, args.serial_work, args.output))
    output.mkdir(parents=True, exist_ok=False)
    report = dict(scope=__doc__, target=args.target, binary=str(binary),
                  binary_sha256=sha(binary), tolerance='absolute 1e-12 plus relative 1e-6 per physical field',
                  runs=[], passed=False)
    try:
        for case in CASES[args.target]:
            for threads in (1, 2, 4):
                directory = output/f'{case}-t{threads}'
                directory.mkdir()
                shutil.copyfile(source/f'{case}.inp', directory/'job.inp')
                # Fixed geometry is deliberate: compare the same opt3.inc in
                # every run, independent of upstream optimization history.
                for include in source.glob('*.inc'):
                    shutil.copyfile(include, directory/include.name)
                env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
                env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                           CCX_NPROC_EQUATION_SOLVER=str(threads))
                start = time.monotonic()
                with (directory/'job.log').open('w') as log:
                    native = subprocess.run([str(binary), '-i', 'job'], cwd=directory, env=env,
                                            stdout=log, stderr=subprocess.STDOUT, timeout=120)
                result = dict(case=case, solver_threads=threads, native_exit=native.returncode,
                              elapsed_seconds=time.monotonic()-start,
                              input_sha256=sha(directory/'job.inp'),
                              reference_dat_sha256=sha(source/f'{case}.dat'),
                              output_dat_sha256=sha(directory/'job.dat') if (directory/'job.dat').exists() else None)
                if case == 'opt3':
                    result['geometry_include_sha256'] = sha(directory/'opt3.inc')
                report['runs'].append(result)
                if native.returncode:
                    raise ValueError(f'{case}: native exit {native.returncode}')
                result['quantities'] = compare(directory/'job.dat', source/f'{case}.dat')
                if not all(item['passed'] for item in result['quantities']):
                    raise ValueError(f'{case}: physical field mismatch at {threads} threads')
                print(f'{case}, {threads} solver threads: native exit 0, physical quantities agree', flush=True)
        report['passed'] = True
    finally:
        (output/'results.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    main()
