#!/usr/bin/env python3
"""Native r160 relaxation qualification: continuous, twice interrupted, and single.

Each target runs sequentially, with a four-hour bound per solver invocation.
This writes large native checkpoint files in a new output directory. It never
alters the installed solver or the source fixture. A split/single discrepancy
is reported separately from exact restart preservation.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import time

import numpy as np

from resume import checkpoint_steps, sha256

ROOT = Path(__file__).resolve().parents[2]



def driver_log(directory, job):
    """Keep controller logs outside the resume helper's reserved JOB.* namespace."""
    logs = directory/'driver-logs'
    logs.mkdir(exist_ok=True)
    return (logs/f'{job}.log').open('x')


def final_records(path):
    """Read the last checkpoint in the pinned native 4-byte LE record format."""
    records = []
    with path.open('rb') as stream:
        while marker := stream.read(4):
            if len(marker) != 4:
                raise ValueError('truncated checkpoint')
            length = struct.unpack('<i', marker)[0]
            if length < 0:
                raise ValueError('unsupported checkpoint format')
            data = stream.read(length)
            if len(data) != length or stream.read(4) != marker:
                raise ValueError('truncated checkpoint')
            if length == 80 and data.startswith(b'Version '):
                records = []
            records.append(data)
    if not records or records[0].strip() not in (b'Version 2.21', b'Version DEVELOPMENT'):
        raise ValueError('unsupported native restart version')
    offset = int(records[0].startswith(b'Version DEVELOPMENT'))
    if len(records) < 50 or records[45+offset] == struct.pack('<i', 1):
        raise ValueError('unexpected native restart layout (requires no mortar contact)')
    return records


def fields(path):
    records = final_records(path)
    integer = lambda i: struct.unpack('<i', records[i])[0]
    offset = int(records[0].startswith(b'Version DEVELOPMENT'))
    ne, nstate, nslavs = integer(10), integer(42+offset), integer(43+offset)
    mint = struct.unpack('<3i', records[13])[0]
    if nstate != 7 or nslavs != 0:
        raise ValueError('unexpected r160 material-state layout')
    # restartwrite.f: xstate, then ctrl, qaold, output, ttime, irstrt.
    state = np.frombuffer(records[-6], dtype='<f8')
    stress_index = -9 if integer(39+offset) == 1 else -8
    stress = np.frombuffer(records[stress_index], dtype='<f8')
    if state.size != ne*mint*nstate or stress.size != ne*mint*6:
        raise ValueError('unexpected native state/stress record sizes')
    return state, stress



def displacements(path):
    """Full nodal U for pinned static no-contact/no-CFD/no-cyclic checkpoints."""
    records = final_records(path)
    offset = int(records[0].startswith(b'Version DEVELOPMENT'))
    integer = lambda i: struct.unpack('<i', records[i])[0]
    if (integer(11) != 0 or integer(31+offset) != 0 or
            integer(32+offset) != 0 or integer(33+offset) != 0 or
            integer(34+offset) != 0 or integer(37+offset) != 1):
        raise ValueError('unexpected displacement checkpoint layout')
    mi = struct.unpack('<3i', records[13])
    nk, ne = integer(9), integer(10)
    perturbation = struct.unpack('<2i', records[38+offset])
    stress_index = -9 if integer(39+offset) == 1 else -8
    preceding = 9 if integer(35+offset) > 0 else 0
    preceding += int(perturbation[0] >= 2)  # veold in nonlinear static steps
    index = stress_index-preceding-1
    nodal = np.frombuffer(records[index], dtype='<f8')
    if (mi[1] != 3 or nodal.size != 4*nk or
            len(records[index-1]) != 4*mi[2]*ne or
            not np.isfinite(nodal).all()):
        raise ValueError('unexpected nodal/element-material record size')
    return nodal.reshape(nk, 4)[:, 1:4]


def relative(a, b):
    return float(np.max(np.abs(a-b))/max(float(np.max(np.abs(a))), 1e-30))


def run_target(target, binary, output, env, bound):
    target_dir = output/target
    target_dir.mkdir()
    report = dict(target=target, binary=str(binary), binary_sha256=sha256(binary),
                  cutoff_ratio=env['CCX_MC_TCUT_RATIO'], threads=env['OMP_NUM_THREADS'],
                  invocations=[], state='running', split_steps=20, maximum_increment=.01,
                  controller_pid=os.getpid(), fortran_unbuffered_all=env.get('GFORTRAN_UNBUFFERED_ALL'))
    receipt = target_dir/'qualification.json'

    def save():
        receipt.write_text(json.dumps(report, indent=2)+'\n')

    source = (ROOT/'tests/data/issue020-r160.inp').read_text()
    if source.count('*STATIC\n') != 1:
        raise ValueError('unexpected r160 procedure')
    source = source.replace('*STATIC\n', '*STATIC, RELAXATION\n')
    source = source.replace('0.42732231378555319, 1e-6, 0.05',
                            '0.42732231378555319, 1e-6, 0.01')
    if '0.42732231378555319, 1e-6, 0.01' not in source:
        raise ValueError('unexpected r160 time controls')
    single = target_dir/'single.inp'
    single.write_text(source)
    split = target_dir/'split.inp'
    subprocess.run([sys.executable, str(ROOT/'verify/issue028/split_release.py'),
                    str(single), str(split), '20'], check=True)
    single.write_text(source.replace('*END STEP', '*RESTART, WRITE, FREQUENCY=1\n*END STEP'))
    report['single_input_sha256'] = sha256(single)
    report['split_input_sha256'] = sha256(split)
    save()

    def invoke(directory, job, stop_after=None, resume=False):
        directory.mkdir(exist_ok=True)
        command = ([sys.executable, str(ROOT/'verify/issue028/resume.py'),
                    str(directory), job, str(binary)] if resume else [str(binary), '-i', job])
        new = job
        # For resumed jobs the prior global checkpoint determines the suffix.
        if resume:
            from resume import plan
            k, _ = plan((directory/f'{job}.inp').read_text(), (directory/f'{job}.sta').read_text())
            new = f'{job}_r{k}'
        start = time.monotonic()
        stopped, timed_out, last_accepted_step = False, False, None
        with driver_log(directory, new) as log:
            process = subprocess.Popen(command, cwd=directory, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            try:
                while process.poll() is None:
                    elapsed = time.monotonic()-start
                    status = directory/f'{new}.sta'
                    if stop_after and status.exists():
                        accepted = [r.split() for r in status.read_text().splitlines()]
                        steps = [int(r[0]) for r in accepted
                                 if len(r) == 7 and r[0].isdigit() and r[2].isdigit()]
                        last_accepted_step = max(steps, default=0)
                        if last_accepted_step > stop_after:
                            raise RuntimeError('status became visible after the requested interruption step')
                        if last_accepted_step == stop_after:
                            stopped = True
                            os.killpg(process.pid, signal.SIGTERM)
                            break
                    if elapsed > bound:
                        timed_out = True
                        os.killpg(process.pid, signal.SIGTERM)
                        break
                    time.sleep(.05)
                try:
                    code = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
            except BaseException as error:
                if process.poll() is None:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                try:
                    code = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    code = process.wait()
                report['invocations'].append(dict(job=new, command=command,
                    native_or_wrapper_exit=code, intentionally_interrupted=False,
                    timeout=timed_out, requested_interrupt_step=stop_after,
                    last_observed_accepted_step=last_accepted_step,
                    elapsed_seconds=time.monotonic()-start,
                    protocol_error=str(error) or type(error).__name__))
                save()
                raise
        result = dict(job=new, command=command, native_or_wrapper_exit=code,
                      intentionally_interrupted=stopped, timeout=timed_out,
                      requested_interrupt_step=stop_after, last_observed_accepted_step=last_accepted_step,
                      elapsed_seconds=time.monotonic()-start)
        report['invocations'].append(result)
        save()
        print(target, result, flush=True)
        if timed_out or (stop_after and not stopped) or (not stop_after and code != 0):
            raise RuntimeError(f'{target}: native run did not complete the requested protocol')
        return new

    try:
        continuous = target_dir/'continuous'
        continuous.mkdir()
        (continuous/'job.inp').write_bytes(split.read_bytes())
        invoke(continuous, 'job')
        interrupted = target_dir/'interrupted'
        interrupted.mkdir()
        (interrupted/'job.inp').write_bytes(split.read_bytes())
        job = invoke(interrupted, 'job', stop_after=3)
        report['first_checkpoint_steps'] = checkpoint_steps(interrupted/f'{job}.rout')
        job = invoke(interrupted, job, stop_after=5, resume=True)
        report['second_checkpoint_steps'] = checkpoint_steps(interrupted/f'{job}.rout')
        # All remaining steps after the second real interruption.
        job = invoke(interrupted, job, resume=True)
        expected = fields(continuous/'job.rout')
        actual = fields(interrupted/f'{job}.rout')
        expected_u = displacements(continuous/'job.rout')
        actual_u = displacements(interrupted/f'{job}.rout')
        exact = [np.array_equal(a, b) for a, b in zip(expected, actual)]
        exact.append(np.array_equal(expected_u, actual_u))
        report['restart'] = dict(xstate_bitwise_equal=exact[0], stress_bitwise_equal=exact[1],
                                 displacements_bitwise_equal=exact[2], displacement_relative_error=relative(expected_u, actual_u),
                                 xstate_relative_error=relative(expected[0], actual[0]),
                                 stress_relative_error=relative(expected[1], actual[1]))
        save()
        if not all(exact):
            raise RuntimeError('restart changed native integration-point state, stresses or displacements')
        unsplit = target_dir/'unsplit'
        unsplit.mkdir()
        (unsplit/'job.inp').write_bytes(single.read_bytes())
        invoke(unsplit, 'job')
        single_fields = fields(unsplit/'job.rout')
        errors = [relative(a, b) for a, b in zip(expected, single_fields)]
        report['split_vs_single'] = dict(xstate_relative_error=errors[0], stress_relative_error=errors[1],
                                        note='Plastic load-path discretization comparison; exact restart preservation does not establish increment independence.')
        report['state'] = 'restart_passed_split_comparison_recorded'
    except BaseException as error:
        report.update(state='failed_or_interrupted', error=str(error))
        raise
    finally:
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary_directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--bound', type=float, default=14400)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', CCX_MC_TCUT_RATIO='0.2840254')
    # Without this, libgfortran can hold STA records until several steps later.
    # Both continuous and interrupted controls use the same I/O setting.
    env['GFORTRAN_UNBUFFERED_ALL'] = '1'
    for target in ('2.21', 'master'):
        binary = args.binary_directory.resolve()/f'ccx-{target}-patched'
        run_target(target, binary, output, env, args.bound)


if __name__ == '__main__':
    main()
