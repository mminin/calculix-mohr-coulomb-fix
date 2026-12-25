#!/usr/bin/env python3
"""Native checks for rebased stabilization, without the issue-025 acceptance runs.

Run with --help. Uses fresh directories, explicit process status and the
independent C3D8 reference. The r160 relaxation check reaches the end of its
remaining release interval; this is compatibility evidence for issue 026.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'verify'))
import stabilize_check as reference
from newton_history import numeric_rows


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run(binary, text, directory, ratio=False):
    directory.mkdir(parents=True)
    (directory/'job.inp').write_text(text)
    env = {k:v for k,v in os.environ.items() if not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if ratio:
        env['CCX_MC_TCUT_RATIO'] = '0.2840254'
    started = time.monotonic()
    timed_out = False
    with (directory/'job.log').open('w') as log:
        try:
            result = subprocess.run([str(binary), '-i', 'job'], cwd=directory, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, timeout=1800)
            code = result.returncode
        except subprocess.TimeoutExpired:
            code = None
            timed_out = True
    status = dict(exit=code, timeout=timed_out, elapsed=time.monotonic()-started,
                  input_sha256=sha(directory/'job.inp'), binary_sha256=sha(binary),
                  cutoff_ratio=env.get('CCX_MC_TCUT_RATIO'), threads=1)
    (directory/'status.json').write_text(json.dumps(status, indent=2)+'\n')
    return status


def identity(base, patched, text, directory, expected_exit=0, ratio=False):
    result = {}
    for name, binary in (('base', base), ('rebased', patched)):
        result[name] = run(binary, text, directory/name, ratio)
        if expected_exit is not None:
            require(result[name]['exit'] == expected_exit, f'{directory}: unexpected {name} exit')
    require(result['base']['exit'] == result['rebased']['exit']
            and result['base']['exit'] in (0, 201), f'{directory}: changed or abnormal process exit')
    hashes = {}
    for ext in ('dat', 'sta', 'cvg', 'frd'):
        contents = []
        for name in ('base', 'rebased'):
            file = directory/name/('job.'+ext)
            require(file.is_file(), f'missing {file}')
            data = file.read_bytes()
            if ext == 'frd':
                data = b''.join(line for line in data.splitlines(keepends=True)
                    if not re.match(rb'^ *1U(?:DATE|TIME|COMPILETIME)\b', line))
            contents.append(data)
        require(contents[0] == contents[1], f'{directory}: {ext} differs')
        hashes[ext] = hashlib.sha256(contents[0]).hexdigest()
    result.update(byte_identical=True, normalized_output_sha256=hashes)
    return result


def separate_steps(args, cube):
    """Both modes remain usable in successive steps, against linear references."""
    head, step = cube.split('*STEP, INC=100\n')
    full_step = '*STEP, INC=100\n'+step
    increased = re.sub(r'(?m)^([5-8], 3, )1(?:\.0*)?$', r'\g<1>2', full_step)
    require(increased != full_step, 'missing reference nodal loads')
    relax = ',RELAXATION,ALPHA=0.6,RATIO=1e-7,STEPS=10000'
    stabilize = ',STABILIZE,FACTOR=1000'
    stiffness, _ = reference.matrices()
    free = reference.free_dofs()
    static = np.linalg.solve(stiffness[np.ix_(free, free)], reference.load(1.)[free])
    lagged = reference.recursion(c=1000.)[0][-1]['u']
    result = {}
    for name, first, second, expected in (
        ('stabilize_then_relax', stabilize, relax, 2*static),
        ('relax_then_stabilize', relax, stabilize, static+lagged),
    ):
        text = head+full_step.replace('*STATIC, DIRECT', '*STATIC, DIRECT'+first)
        text += increased.replace('*STATIC, DIRECT', '*STATIC, DIRECT'+second)
        directory = args.output/'separate-steps'/name
        status = run(args.patched, text, directory)
        require(status['exit'] == 0, f'{name}: separate-step modes failed')
        rows = numeric_rows(directory/'job.sta', 7)
        require(rows and rows[-1][0] == 2 and abs(rows[-1][4]-2.) < 1e-7,
                f'{name}: incomplete second step')
        blocks = reference.read_dat(directory/'job.dat')
        require(blocks and abs(blocks[-1][0]-2.) < 1e-7,
                f'{name}: missing final displacement field')
        values = np.array([blocks[-1][1][i+1] for i in range(8)]).reshape(-1)[free]
        error = float(np.max(abs(values-expected))/np.max(abs(expected)))
        require(error < 5e-6, f'{name}: independent displacement reference mismatch')
        result[name] = dict(status=status, final_relative_displacement_error=error)
    return result


def check(args):
    args.output.mkdir(parents=True)
    report = dict(target=args.target, scope=__doc__.split('\n\n')[1], passed=False,
                  base_binary_sha256=sha(args.base), rebased_binary_sha256=sha(args.patched))
    try:
        reference.write(args.output/'reference')
        report['reference_status'] = {}
        for name in reference.VARIANTS:
            d = args.output/'reference'/name
            text = (d/'job.inp').read_text()
            # The reference writer creates these directories; the native runner
            # deliberately refuses to reuse any existing run directory.
            status = run(args.patched, text, args.output/'native-reference'/name)
            report['reference_status'][name] = status
            require(status['exit'] == 0, f'{name}: native reference run failed')
            blocks = reference.read_dat(args.output/'native-reference'/name/'job.dat')
            require(len(blocks) == 10 and all(len(nodes) == 8 for _,nodes in blocks),
                    f'{name}: incomplete reference displacement history')
        result = reference.check(str(args.output/'native-reference'))
        require(all(v < 5e-6 for key,v in result.items() if 'lag ' not in key),
                'independent stabilization reference mismatch')
        report['independent_reference'] = result
        fractions = reference.read_stab(args.output/'native-reference/fraction/job.stab')
        report['fraction_factors'] = [row['c'] for row in fractions]

        report['option_absent'] = {}
        decks = sorted(args.test_dir.glob('mohr*.inp'))
        require(len(decks) == 6, 'expected all six upstream Mohr-Coulomb decks')
        for deck in decks:
            report['option_absent'][deck.stem] = identity(args.base, args.patched, deck.read_text(),
                                                        args.output/'identity'/deck.stem)
        cube = (args.output/'reference/none/job.inp').read_text()
        report['option_absent']['C3D8'] = identity(args.base, args.patched, cube,
                                                 args.output/'identity/C3D8')
        r160 = (ROOT/'tests/data/issue020-r160.inp').read_text()
        report['option_absent']['r160'] = identity(args.base, args.patched, r160,
            args.output/'identity/r160', expected_exit=None, ratio=True)

        report['parser_controls'] = []
        cases = [
            ('STABILIZE,RELAXATION', 'STABILIZE and RELAXATION are incompatible'),
            ('RELAXATION,STABILIZE', 'STABILIZE and RELAXATION are incompatible'),
            ('STABILIZE=-1', 'invalid STABILIZE'),
            ('STABILIZE,CONTINUE=MAYBE', 'invalid STABILIZE'),
            ('RELAXATION,ALPHA=-1', 'RELAXATION parameters'),
            ('RELAXATION,RATIO=-1', 'RELAXATION parameters'),
            ('RELAXATION,STEPS=0', 'RELAXATION parameters'),
        ]
        for i,(params, message) in enumerate(cases):
            d = args.output/'parser'/str(i)
            status = run(args.patched, cube.replace('*STATIC, DIRECT', '*STATIC,'+params), d)
            require(status['exit'] == 201 and message in (d/'job.log').read_text(),
                    f'wrong parser result for {params}')
            report['parser_controls'].append(dict(parameters=params, expected=message, **status))

        report['separate_step_modes'] = separate_steps(args, cube)
        text = r160.replace('*STATIC\n', '*STATIC,RELAXATION\n')
        require(text != r160, 'missing r160 STATIC card')
        status = run(args.patched, text, args.output/'relaxation', ratio=True)
        require(status['exit'] == 0, 'r160 relaxation did not complete')
        rows = numeric_rows(args.output/'relaxation/job.sta', 7)
        period = float(r160.split('*STATIC\n')[1].splitlines()[0].split(',')[1])
        require(rows and abs(rows[-1][5]-period) < 5e-7,
                'r160 relaxation did not reach the requested release endpoint')
        report['r160_relaxation'] = dict(status=status, requested_remaining_release=period,
            final_accepted_STA=rows[-1], final_release_factor=1-period+rows[-1][5])
        report['passed'] = True
        return report
    except Exception as error:
        report['error'] = str(error)
        raise
    finally:
        (args.output/'result.json').write_text(json.dumps(report, indent=2)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target', choices=('2.21', 'master'))
    parser.add_argument('--base', type=lambda x:Path(x).resolve(), required=True)
    parser.add_argument('--patched', type=lambda x:Path(x).resolve(), required=True)
    parser.add_argument('--test-dir', type=Path, required=True,
                        help='patched test/ directory, including the added Mohr-Coulomb decks')
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args()
    require(not options.output.exists(), 'output directory must be fresh')
    print(json.dumps(check(options), indent=2))
