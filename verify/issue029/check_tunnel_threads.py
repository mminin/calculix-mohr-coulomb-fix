#!/usr/bin/env python3
"""Compare complete binary-double tunnel fields at 1/4/16 assembly threads.

Default: original 2880-element psi30 benchmark and its closed-form bounds.
--small: 120-element diagnostic, without original-mesh physical qualification.
Each native invocation is bounded and sequential; respect the machine's overall
large-solve budget before starting the default control. New output directory only.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'benchmarks'))
import tunnel
import frd_binary
from common import last_time


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def thread_environment(assembly, solver):
    # NUMBER_OF_CPUS caps both assembly and the equation solver in native code.
    return dict(OMP_NUM_THREADS=str(assembly), NUMBER_OF_CPUS=str(max(assembly, solver)),
                CCX_NPROC_EQUATION_SOLVER=str(solver), OPENBLAS_NUM_THREADS='1', OMP_WAIT_POLICY='PASSIVE')


def observed_threads(log, requested_solver):
    solver = sorted(set(map(int, re.findall(r'Using(?: up to)? (\d+) cpu(?:\(s\))? for spooles', log))))
    if solver != [requested_solver]:
        raise ValueError(f'native solver thread count {solver} differs from requested {requested_solver}')
    stress = sorted(set(map(int, re.findall(r'Using up to (\d+) cpu\(s\) for the stress calculation', log))))
    return dict(solver=solver, stress_calculation=stress)


def qualify(binary, output, solver_threads=4, timeout=3600, small=False):
    binary = binary.resolve(); output = output.resolve()
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise ValueError('binary must be executable')
    if solver_threads <= 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('thread count and timeout must be positive and finite')
    output.mkdir(parents=True, exist_ok=False)
    original_nt = tunnel.NT
    try:
        if small: tunnel.NT = 6
        text = '\n'.join(tunnel.deck(30, nr=20 if small else tunnel.NR,
                                     h0=.05 if small else tunnel.H0, double=True))+'\n'
    finally:
        tunnel.NT = original_nt
    report = dict(scope=__doc__, state='running', small_diagnostic=small,
                  elements=120 if small else 2880, binary=str(binary), binary_sha256=sha(binary),
                  solver_threads=solver_threads, runs=[], comparisons=[],
                  tools_sha256={str(p.relative_to(ROOT)): sha(p) for p in
                                (Path(__file__), ROOT/'benchmarks/frd_binary.py', ROOT/'benchmarks/tunnel.py')})
    receipt = output/'qualification.json'

    def save():
        tmp = receipt.with_suffix('.tmp')
        tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n'); tmp.replace(receipt)

    process = None
    try:
        save()
        for threads in (1, 4, 16):
            directory = output/f'omp{threads}'; directory.mkdir()
            (directory/'job.inp').write_text(text)
            env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
            env.update(thread_environment(threads, solver_threads))
            run = dict(assembly_threads=threads, state='running', input_sha256=sha(directory/'job.inp'),
                       environment={k: env[k] for k in ('OMP_NUM_THREADS', 'NUMBER_OF_CPUS',
                           'CCX_NPROC_EQUATION_SOLVER', 'OPENBLAS_NUM_THREADS', 'OMP_WAIT_POLICY')})
            report['runs'].append(run); start = time.monotonic()
            with (directory/'job.log').open('x') as log:
                process = subprocess.Popen([str(binary), '-i', 'job'], cwd=directory, env=env,
                                           stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                run['pid'] = process.pid; save()
                try:
                    code = process.wait(timeout=timeout); timed_out = False
                except subprocess.TimeoutExpired:
                    timed_out = True; os.killpg(process.pid, signal.SIGTERM)
                    try: code = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL); code = process.wait()
            run.update(state='completed', native_exit=code, timeout=timed_out,
                       elapsed_seconds=time.monotonic()-start, log_sha256=sha(directory/'job.log'),
                       last_accepted_time=last_time(directory/'job.sta'))
            save()
            if code or timed_out or run['last_accepted_time'] < 1.-1e-9:
                raise ValueError('native run did not complete the unloading')
            run['observed_threads'] = observed_threads((directory/'job.log').read_text(), solver_threads)
            save()
            run['output_sha256'] = sha(directory/'job.frd'); save()
        for threads in (4, 16):
            comparison = frd_binary.compare(output/f'omp{threads}/job.frd', output/'omp1/job.frd')
            report['comparisons'].append(dict(assembly_threads=threads, **comparison)); save()
        if not small:
            errors = tunnel.closed_form_errors(output/'omp1/job.frd', 30, double=True)
            report['closed_form_errors'] = errors
            if not (errors['R'] <= .005 and errors['u'] <= .005
                    and errors['sr'] <= .01 and errors['st'] <= .02):
                raise ValueError('original-mesh closed-form bounds failed')
        if not all(c['passed'] for c in report['comparisons']):
            raise ValueError('thread field comparison failed')
        report['state'] = 'passed_small_diagnostic' if small else 'passed_original_mesh'
        save()
    except BaseException as error:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try: process.wait(timeout=10)
            except subprocess.TimeoutExpired: os.killpg(process.pid, signal.SIGKILL); process.wait()
        report.update(state='failed_or_interrupted', error=str(error) or type(error).__name__); save()
        raise
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path); parser.add_argument('output', type=Path)
    parser.add_argument('--solver-threads', type=int, default=4)
    parser.add_argument('--timeout', type=float, default=3600)
    parser.add_argument('--small', action='store_true')
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    qualify(args.binary, args.output, args.solver_threads, args.timeout, args.small)
