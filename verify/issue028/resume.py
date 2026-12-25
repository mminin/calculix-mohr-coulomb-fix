#!/usr/bin/env python3
"""Resume static split decks without overwriting earlier runs.

Checkpoint framing checks detect truncated writes. The native solver remains
responsible for interpreting the checkpoint's material and model state.
"""
import argparse
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import struct
import subprocess
import sys
import time


def number(value):
    return Decimal(value.strip().upper().replace('D', 'E'))


class NoCompletedStep(ValueError):
    pass


class AllStepsComplete(ValueError):
    def __init__(self, step):
        super().__init__('all steps are complete; nothing to resume')
        self.step = step


def plan(deck, status, max_step=None):
    lines = deck.splitlines()
    cards = [re.sub(r'\s+', '', line).upper() for line in lines]
    base = 0
    for card in cards:
        if card.startswith('*RESTART,') and 'READ' in card.split(','):
            match = re.search(r'(?:^|,)STEP=(\d+)(?:,|$)', card)
            if not match:
                raise ValueError('restart input must specify READ, STEP=k explicitly')
            base = int(match[1])
    starts = [i for i, card in enumerate(cards) if card.split(',')[0] == '*STEP']
    ends = [i for i, card in enumerate(cards) if card == '*ENDSTEP']
    if not starts or len(starts) != len(ends):
        raise ValueError('unbalanced or missing steps')
    periods = []
    for a, b in zip(starts, ends):
        if b <= a or any(a < other < b for other in starts):
            raise ValueError('unbalanced steps')
        static = [i for i in range(a, b) if cards[i].split(',')[0] == '*STATIC']
        if len(static) != 1:
            raise ValueError('resume supports static split decks only')
        data = next((lines[j] for j in range(static[0]+1, b)
                     if lines[j].strip() and not cards[j].startswith('**')), '')
        if not data or data.lstrip().startswith('*'):
            raise ValueError('missing static time parameters')
        fields = data.split(',')
        period = number(fields[1]) if len(fields) > 1 and fields[1].strip() else Decimal(1)
        if not period.is_finite() or period <= 0:
            raise ValueError('invalid static period')
        periods.append(period)
    done = base
    for row in status.splitlines():
        fields = row.split()
        if len(fields) != 7 or not all(value.isdigit() for value in fields[:3]):
            continue  # failed attempts have e.g. 1U in the ATT column
        step = int(fields[0])
        if max_step is not None and step > max_step:
            continue
        if not base < step <= base+len(periods):
            continue
        printed = number(fields[5])
        if not printed.is_finite():
            continue
        # Use the actual last printed place in the scientific STA output.
        half_place = Decimal(1).scaleb(printed.as_tuple().exponent)/2
        if abs(printed-periods[step-base-1]) <= half_place:
            done = max(done, step)
    if done == base:
        raise NoCompletedStep('no newly completed step in status file')
    if done == base+len(periods):
        raise AllStepsComplete(done)
    a = starts[done-base]
    while a > 0 and cards[a-1].startswith('**'):
        a -= 1
    return done, '\n'.join([f'*RESTART, READ, STEP={done}', *lines[a:]])+'\n'


def checkpoint_steps(path):
    """Check sequential Fortran records and locate native version/step headers."""
    size = path.stat().st_size
    for endian, width in (('<', 4), ('>', 4), ('<', 8), ('>', 8)):
        fmt = endian+('i' if width == 4 else 'q')
        try:
            with path.open('rb') as stream:
                def record():
                    marker = stream.read(width)
                    if len(marker) != width:
                        raise ValueError('truncated record marker')
                    length = struct.unpack(fmt, marker)[0]
                    if length < 0 or stream.tell()+length+width > size:
                        raise ValueError('truncated or unsupported continued record')
                    prefix = stream.read(min(length, 80))
                    stream.seek(length-len(prefix), 1)
                    if stream.read(width) != marker:
                        raise ValueError('record length mismatch')
                    return length, prefix
                length, version = record()
                if length != 80 or not version.startswith(b'Version '):
                    raise ValueError('missing native version header')
                steps = []
                expect_step = True
                while stream.tell() < size:
                    length, data = record()
                    if expect_step:
                        if length not in (4, 8):
                            raise ValueError('invalid native step header')
                        steps.append(int.from_bytes(data, 'little' if endian == '<' else 'big', signed=True))
                        expect_step = False
                    elif length == 80 and data == version:
                        expect_step = True
                if expect_step or not steps or any(s <= 0 for s in steps):
                    raise ValueError('incomplete checkpoint header')
                return steps
        except (ValueError, OSError, struct.error):
            continue
    raise ValueError('invalid or truncated native checkpoint; original files retained')


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            digest.update(block)
    return digest.hexdigest()


def process_start_ticks(pid):
    try:
        # comm is parenthesized and may contain spaces or closing parentheses.
        return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]
    except FileNotFoundError:
        return None


def run(directory, job, binary, *, new_job=None, max_step=None, timeout=None, pass_fds=()):
    directory = Path(directory).resolve()
    if timeout is not None and (not math.isfinite(timeout) or timeout <= 0):
        raise ValueError('timeout must be positive and finite')
    if Path(job).name != job or job in ('', '.', '..'):
        raise ValueError('JOB must be a filename without a directory')
    found = Path(binary).resolve() if Path(binary).is_file() else shutil.which(binary)
    if not found or not os.access(found, os.X_OK):
        raise ValueError(f'not an executable solver: {binary}')
    binary = Path(found).resolve()  # resolve before changing cwd
    source = directory/f'{job}.inp'
    status = directory/f'{job}.sta'
    checkpoint = directory/f'{job}.rout'
    step, deck = plan(source.read_text(), status.read_text(), max_step=max_step)
    steps = checkpoint_steps(checkpoint)
    if step not in steps:
        raise ValueError(f'checkpoint does not contain completed step {step}; contains {steps}')
    new = f'{job}_r{step}' if new_job is None else new_job
    if Path(new).name != new or new in ('', '.', '..'):
        raise ValueError('restart destination must be a filename without a directory')
    if any(directory.glob(new+'.*')):
        raise ValueError(f'{new}: destination already exists; original files retained')
    # Atomic reservation prevents two helpers starting the same new job.
    reservation = directory/f'{new}.reserve'
    reservation.mkdir()
    receipt = directory/f'{new}.resume.json'
    record = dict(schema=1, job=new, source_job=job, restart_step=step,
                  checkpoint_steps=steps, state='preparing', solver_exit=None,
                  binary=str(binary), binary_sha256=sha256(binary),
                  source_input_sha256=sha256(source), source_sta_sha256=sha256(status),
                  environment={k: os.environ.get(k) for k in (
                      'CCX_MC_TCUT', 'CCX_MC_TCUT_RATIO', 'OMP_NUM_THREADS',
                      'OPENBLAS_NUM_THREADS', 'OMP_WAIT_POLICY', 'GFORTRAN_UNBUFFERED_ALL')})
    start = time.monotonic()
    process = None
    try:
        (directory/f'{new}.inp').write_text(deck)
        shutil.copyfile(checkpoint, directory/f'{new}.rin')
        record['checkpoint_sha256'] = sha256(directory/f'{new}.rin')
        record['input_sha256'] = sha256(directory/f'{new}.inp')
        record['state'] = 'running'
        receipt.write_text(json.dumps(record, indent=2)+'\n')
        print(f'{new}: restart after step {step}', file=sys.stderr, flush=True)
        with (directory/f'{new}.log').open('x') as log:
            process = subprocess.Popen([str(binary), '-i', new], cwd=directory,
                                       stdout=log, stderr=subprocess.STDOUT,
                                       start_new_session=True, pass_fds=pass_fds)
            record['native_pid'] = process.pid
            record['native_start_ticks'] = process_start_ticks(process.pid)
            receipt.write_text(json.dumps(record, indent=2)+'\n')
            code = process.wait(timeout=timeout)
        record.update(state='completed' if code == 0 else 'solver_failed', solver_exit=code)
        return code if code >= 0 else 128-code
    except subprocess.TimeoutExpired:
        record['state'] = 'timed_out'
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        record['solver_exit'] = process.returncode
        return 124
    except BaseException:
        record['state'] = 'interrupted' if process else 'preparation_failed'
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            record['solver_exit'] = process.returncode
        raise
    finally:
        record['elapsed_seconds'] = time.monotonic()-start
        receipt.write_text(json.dumps(record, indent=2)+'\n')
        reservation.rmdir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir')
    parser.add_argument('job')
    parser.add_argument('binary')
    args = parser.parse_args()
    def interrupted(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupted)
    try:
        return run(args.run_dir, args.job, args.binary)
    except (ValueError, OSError, InvalidOperation) as error:
        print(f'resume: {error}', file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print('resume: interrupted; inspect the run record before retrying', file=sys.stderr)
        return 130


if __name__ == '__main__':
    sys.exit(main())
