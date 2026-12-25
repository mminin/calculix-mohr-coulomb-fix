"""Bounded native controls for the private exact-MODALSTRESS domain guards.

Diagnostic variants are distinct from the original deck. The NLGEOM
variant uses a fixed large KS stress scale to avoid the original objective's
exponential overflow before the guard; this qualifies no numerical accuracy.
Every guard needs a successful production/default/explicit-zero control.
User elements and all possible material combinations remain outside this set.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from compare_frd import read_frd


def variants(text):
    material = '*ELASTIC\n  210000.0,        .3\n'
    frequency = '*FREQUENCY,STORAGE=YES\n10\n'
    objective = 'MODALSTRESS,NALL,10.,5.e7'
    if (text.count('*STEP\n') != 2 or text.count(material) != 1
            or text.count(frequency) != 1 or text.count(objective) != 1
            or '*ELSET,ELSET=EALL,GENERATE\n1,32\n' not in text):
        raise ValueError('expected the pinned small 32-C3D8 sens_modalstress layout')
    stress = ''.join(f'{e},{g},0.,0.,0.,0.,0.,0.\n'
                     for e in range(1, 33) for g in range(1, 9))
    large_ks = text.replace(objective, 'MODALSTRESS,NALL,10.,1.e30')
    return {
        'original': (text, None),
        'thermal_zero': (text.replace('*STEP\n',
            '*INITIAL CONDITIONS,TYPE=TEMPERATURE\nNALL,0.\n*STEP\n', 1).replace(
                frequency, frequency+'*TEMPERATURE\nNALL,0.\n'), 'thermal analysis'),
        'prestress_zero': (text.replace('*STEP\n',
            '*INITIAL CONDITIONS,TYPE=STRESS\n'+stress+'*STEP\n', 1), 'prestress'),
        'nlgeom': (large_ks.replace('*STEP\n', '*STEP,NLGEOM\n'), 'geometric nonlinearity'),
        'plastic': (text.replace('*DENSITY', '*PLASTIC\n1.e12,0.\n*DENSITY', 1),
                    'material that is not linear elastic')}


def outcome_ok(code, log, mode, reason):
    if mode == 'enabled' and reason is not None:
        errors = [s.strip() for s in log.splitlines() if '*ERROR' in s]
        expected = '*ERROR in stress_sen_dv: MODALSTRESS_EXACT_DGDU requested, but '+reason
        return type(code) is int and code == 201 and errors == [expected] and (
            'is outside the supported linear-elastic small-strain modal domain' in log)
    return type(code) is int and code == 0 and '*ERROR' not in log


def frames(directory):
    mesh, fields = read_frd(directory/'job.frd')
    if not fields or any(not f.ids or not np.isfinite(f.values).all() for f in fields):
        raise ValueError('missing or nonfinite supported native fields')
    return mesh, fields


def identical(a, b):
    ma, fa = frames(a); mb, fb = frames(b)
    return (ma == mb and len(fa) == len(fb)
            and (a/'job.dat').read_bytes() == (b/'job.dat').read_bytes()
            and all((x.header, x.quantity, x.descriptors, x.components, x.ids, x.modal)
                    == (y.header, y.quantity, y.descriptors, y.components, y.ids, y.modal)
                    and np.array_equal(x.values, y.values) for x, y in zip(fa, fb)))


def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def check(candidate, production, source, output, timeout=60.):
    if not math.isfinite(timeout) or not 0 < timeout <= 300:
        raise ValueError('positive per-run bound, at most 300 seconds, required')
    cases = variants(source.read_text())
    output.mkdir(parents=True, exist_ok=False); receipt = output/'results.json'
    report = dict(scope=__doc__, passed=False, full_mt_qualification=False,
                  candidate_sha256=sha(candidate), production_sha256=sha(production),
                  source_input_sha256=sha(source), tool_sha256=sha(Path(__file__)),
                  wall_bound_seconds=timeout, cases={})

    def save():
        temporary = receipt.with_suffix('.tmp')
        temporary.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
        temporary.replace(receipt)

    try:
        save()
        for name, (text, reason) in cases.items():
            entry = dict(expected_guard=reason, runs={}); report['cases'][name] = entry
            for mode, binary, flag in (('reference', production, None), ('default', candidate, None),
                                       ('zero', candidate, '0'), ('enabled', candidate, '1')):
                d = output/name/mode; d.mkdir(parents=True); (d/'job.inp').write_text(text)
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(('CCX_', 'MODALSTRESS_', 'OMP_'))}
                env.update(OMP_NUM_THREADS='1', NUMBER_OF_CPUS='1', OPENBLAS_NUM_THREADS='1',
                           CCX_NPROC_EQUATION_SOLVER='1')
                if flag is not None: env['MODALSTRESS_EXACT_DGDU'] = flag
                started = time.monotonic()
                with (d/'native.log').open('w') as log:
                    try:
                        code = subprocess.run([str(binary), '-i', 'job'], cwd=d, env=env,
                            stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
                    except subprocess.TimeoutExpired: code = 'timeout'
                log = (d/'native.log').read_text()
                threads = sorted(set(map(int, re.findall(r'Using up to (\d+) cpu\(s\) for spooles\.', log))))
                result = dict(native_exit=code, elapsed_seconds=time.monotonic()-started,
                    input_sha256=sha(d/'job.inp'), log_sha256=sha(d/'native.log'),
                    observed_solver_threads=threads,
                    expected_outcome=outcome_ok(code, log, mode, reason))
                entry['runs'][mode] = result; save()
                if not result['expected_outcome'] or threads != [1]:
                    raise ValueError(f'{name}/{mode}: invalid native outcome or thread evidence')
                if code == 0:
                    _, fields = frames(d); result['finite_field_frames'] = len(fields)
                    if mode in ('default', 'zero'):
                        result['identical_to_production'] = identical(d, output/name/'reference')
                        if not result['identical_to_production']:
                            raise ValueError('disabled/zero candidate differs from production')
                save()
        report['passed'] = True
    except BaseException as error:
        report['error'] = type(error).__name__+': '+str(error)
        raise
    finally: save()
    return report


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('candidate', 'production', 'source', 'output'): p.add_argument(name, type=Path)
    p.add_argument('--timeout', type=float, default=60.)
    a = p.parse_args()
    r = check(*(getattr(a, n).resolve() for n in ('candidate','production','source','output')), timeout=a.timeout)
    print(json.dumps(dict(passed=r['passed'], cases=len(r['cases']),
                         native_invocations=sum(len(c['runs']) for c in r['cases'].values()))))
