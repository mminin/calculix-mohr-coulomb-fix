"""Bounded old/new native test of elastic MC zero-increment acceptance.

Unloading and balanced-prestress controls use three length-unit conversions.
All printed fields, complete checkpoint stress/state/U, exact analytical force
balance and above-relative-limit acceptance telemetry are checked. This small
regression does not qualify a full excavation or waive a finite correction.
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
sys.path.insert(0, str(ROOT/'verify/issue020'))
from small_reproducer import blocks, data, keyword
from run_small import accepted_rows, printed_fields, sha, atomic
sys.path.insert(0, str(ROOT/'verify/issue027'))
from check_mass_bound import printed, fields, displacements
sys.path.insert(0, str(ROOT/'verify/issue021'))
from accepted_history import audit

EVENT = re.compile(r'actual-correction roundoff floor: step (\d+) inc (\d+) attempt (\d+) it (\d+) '
    r'correction (\S+) relative_limit (\S+) displacement_limit (\S+) '
    r'force_residual (\S+) instantaneous_force (\S+) force_limit (\S+) reference_length (\S+)')


def deck(scale, balanced):
    output = []
    for card, rows in blocks((ROOT/'tests/data/issue021-elastic-hold.inp').read_text()):
        kind = keyword(card)
        if kind == '*NODE':
            # Native free-format numeric fields are at most 20 characters.
            rows = [','.join([f[0]]+[f'{scale*float(v):.12e}' for v in f[1:]])
                    for row in data(rows) for f in [row.split(',')]]
        elif kind == '*CLOAD':
            rows = [','.join([f[0], f[1], f'{scale**2*float(f[2]):.12e}'])
                    for row in data(rows) for f in [row.split(',')]]
        elif kind == '*INITIALCONDITIONS' and balanced:
            rows = [','.join(f[:6]+['.5']+f[7:]) for row in data(rows) for f in [row.split(',')]]
        output += ([card] if card else [])+rows
    return '\n'.join(output)+'\n'


def assess(directory, scale, balanced, require_certification=True):
    accepted = accepted_rows((directory/'job.sta').read_text())
    if [(int(r[0]), int(r[1])) for r in accepted] != [(1, 1), (2, 1)]:
        raise ValueError('both complete held/unloaded steps must be accepted')
    history = audit((directory/'job.cvg').read_text(), (directory/'job.sta').read_text())
    complete = printed_fields(directory/'job.dat', accepted, range(5, 9), range(1, 2), 8)
    values = printed(directory/'job.dat'); expected_u = (0. if balanced else -.00175)*scale
    if values['u'].shape != (8, 3) or values['stress'].shape != (16, 6) or values['peeq'].shape != (16, 1):
        raise ValueError('unexpected complete printed field shape')
    u = np.zeros((8, 3)); u[:, 0] = expected_u
    stress = np.zeros((16, 6)); stress[:, 4] = .5
    if (np.max(abs(values['u']-u)) > 1e-6*max(abs(expected_u), .00125*scale)
            or np.max(abs(values['stress']-stress)) > 1e-10 or np.max(abs(values['peeq'])) > 1e-12):
        raise ValueError('printed solution differs from exact elastic held state')
    state, native_stress = fields(directory/'job.rout'); native_u = displacements(directory/'job.rout')
    target = np.zeros((8, 3)); target[4:, 0] = expected_u
    normalized_u_error = float(np.max(abs(native_u-target))/max(abs(expected_u), .00125*scale))
    if (native_u.shape != (8, 3) or normalized_u_error > 1e-10
            or np.max(abs(state)) > 1e-12 or np.max(abs(native_stress.reshape(8, 6)-stress[-8:])) > 1e-10):
        raise ValueError('complete native checkpoint differs from exact fields')
    # Only one free equation: all top x DOFs share U. Virtual work gives
    # F_internal = mean(sigma_xz)*area; this avoids native history-force scaling.
    force_error = abs(.5-float(native_stress.reshape(8, 6)[:, 4].mean()))/.5
    if force_error > 128*np.finfo(float).eps:
        raise ValueError('independent elastic force balance is not at round-off')
    certified = certify_events((directory/'job.log').read_text(), history, scale, require_certification)
    return dict(printed_fields=complete, accepted_history=history,
                certified_roundoff_acceptances=certified, checkpoint_u_normalized_error=normalized_u_error,
                independent_force_relative_error=force_error, complete_checkpoint_state_matches=True)


def certify_events(text, history, scale, require_certification=True):
    """Bind every above-relative-bound accepted row to both numerical floors."""
    events = {}
    for row in EVENT.findall(text):
        key = tuple(map(int, row[:4])); c, relative, floor, residual, force, force_floor, length = map(float, row[4:])
        if (key in events or not np.isfinite([c, relative, floor, residual, force, force_floor, length]).all()
                or min(c, relative, floor, residual, force, force_floor, length) < 0
                or not relative < c <= floor or residual > force_floor
                or not np.isclose(floor, 64*np.finfo(float).eps*length, rtol=1e-14, atol=0)
                or not np.isclose(force_floor, 64*np.finfo(float).eps*force, rtol=1e-14, atol=0)
                or not np.isclose(length, scale, rtol=1e-12, atol=0)
                or not np.isclose(force, scale**2/12, rtol=1e-10, atol=0)):
            raise ValueError('uncertified numerical-floor telemetry')
        events[key] = dict(correction=c, displacement_limit=floor, force_residual=residual, force_limit=force_floor)
    certified = []
    for row in history['accepted_states']:
        if row['exceeds_printed_bound'] and require_certification:
            key = tuple(row[k] for k in ('step', 'increment', 'attempt', 'iteration'))
            if key not in events:
                raise ValueError('above-relative-limit acceptance lacks round-off certification')
            certified.append(dict(step=key[0], increment=key[1], attempt=key[2], iteration=key[3], **events[key]))
    return certified


def run(old, new, output):
    old, new, output = old.resolve(), new.resolve(), output.resolve()
    if b'actual-correction roundoff floor' not in new.read_bytes():
        raise ValueError('new native candidate lacks numerical-floor implementation')
    output.mkdir(parents=True, exist_ok=False)
    report = dict(scope=__doc__, passed=False, old_sha256=sha(old), new_sha256=sha(new), runs=[])
    receipt = output/'results.json'
    try:
        # Smaller native cubes hit upstream's fixed Jacobian threshold; that
        # input rejection is not a correction-policy failure or a passing test.
        # The compiled criterion tests additionally cover 1e-9 and 1e9.
        for scale in (1e-3, 1., 1e3):
            for balanced in (False, True):
                text = deck(scale, balanced)
                for name, binary, enabled in (('old', old, True), ('new', new, True), ('disabled', new, False)):
                    d = output/f'{scale:g}-{int(balanced)}'/name; d.mkdir(parents=True); (d/'job.inp').write_text(text)
                    env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
                    env.update(OMP_NUM_THREADS='1', NUMBER_OF_CPUS='1', OPENBLAS_NUM_THREADS='1', CCX_NPROC_EQUATION_SOLVER='1')
                    if enabled: env['CCX_REQUIRE_ACTUAL_CORRECTION'] = '1'
                    entry = dict(scale=scale, balanced=balanced, candidate=name, input_sha256=sha(d/'job.inp'))
                    report['runs'].append(entry); started = time.monotonic(); atomic(receipt, report)
                    with (d/'job.log').open('w') as log:
                        result = subprocess.run([str(binary), '-i', 'job'], cwd=d, env=env,
                                                stdout=log, stderr=subprocess.STDOUT, timeout=30)
                    entry.update(native_exit=result.returncode, elapsed_seconds=time.monotonic()-started,
                                 log_sha256=sha(d/'job.log'))
                    if name == 'old' and result.returncode == 201:
                        errors = [x.strip() for x in (d/'job.log').read_text().splitlines() if x.lstrip().startswith('*ERROR')]
                        if (not errors or errors[-1] != '*ERROR: too many cutbacks'
                                or 'actual-correction guard: rejected static acceptance' not in (d/'job.log').read_text()):
                            raise ValueError('old candidate did not stop for recognized convergence failure')
                        entry['recognized_strict_failure'] = True
                    else:
                        if result.returncode: raise ValueError('native held-load control failed')
                        entry['assessment'] = assess(d, scale, balanced, require_certification=name != 'disabled')
                    atomic(receipt, report)
        baseline = next(r for r in report['runs'] if r['candidate'] == 'old' and r['scale'] == 1. and not r['balanced'])
        if not baseline.get('recognized_strict_failure'):
            raise ValueError('old strict candidate did not reproduce the unit-cube failure')
        report['passed'] = True
    except BaseException as error:
        report['error'] = type(error).__name__+': '+str(error)
        raise
    finally:
        atomic(receipt, report)
    print('PASS: old strict held-state failure; new round-off criterion and complete analytical fields pass all unit conversions.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('old', type=Path); parser.add_argument('new', type=Path); parser.add_argument('output', type=Path)
    args = parser.parse_args(); run(args.old, args.new, args.output)
