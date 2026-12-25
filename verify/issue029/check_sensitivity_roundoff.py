#!/usr/bin/env python3
"""Measure serial round-off sensitivity of sens_modalstress SENSTRE output.

The MT/serial SENSTRE comparison fails although the stored double-precision
eigenpairs differ only at round-off. This control asks whether the serial
binary alone shows the same spread under physically identical inputs: the
original deck rigidly translated (coordinate-sensitivity normals, filter
distances and boundary conditions are translation-invariant; only floating-
point rounding changes). It also requires one-thread MT to be bit-identical to
serial and repeated four-thread MT to be deterministic.

It is a classification control only. It changes no physical parameter or
threshold, and the strict SENSTRE comparison remains failed and unqualified.
The serial-translation envelope is cause-classification evidence only, never
an acceptance tolerance or waiver. Identity claims (serial repeat, MT1 vs
serial, MT4 repeat) compare the parsed outputs and eigenpairs directly.
Native failures and timeouts still produce a failed receipt.

Usage: check_sensitivity_roundoff.py SERIAL MT TEST_DIRECTORY NEW_OUTPUT [DECK [QUANTITY]]
(defaults sens_modalstress SENSTRE). Only use decks whose loads and
constraints are translation-invariant.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_frd import read_frd  # noqa: E402

DECK = 'sens_modalstress'
SHIFTS = dict(tx=(0.1, 0., 0.), ty=(0., 0.3, 0.), tz=(0., 0., 0.7))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def translate(text, offset):
    lines = text.split('\n')
    start = next(i for i, l in enumerate(lines) if l.upper().startswith('*NODE'))+1
    end = next(i for i in range(start, len(lines))
               if lines[i].startswith('*') and not lines[i].startswith('**'))
    for i in range(start, end):
        if lines[i].startswith('**') or not lines[i].strip():
            continue
        fields = lines[i].split(',')
        if len(fields) != 4:
            raise ValueError('unexpected *NODE record')
        lines[i] = fields[0]+','+','.join(repr(float(fields[k+1])+offset[k]) for k in range(3))
    return '\n'.join(lines)


def run(binary, deck_text, directory, threads, deck=DECK):
    directory.mkdir(parents=True)
    (directory/f'{deck}.inp').write_text(deck_text)
    env = {k: v for k, v in os.environ.items() if not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CCX_NPROC_EQUATION_SOLVER=str(threads), NUMBER_OF_CPUS=str(threads))
    try:
        with (directory/'out.log').open('w') as log:
            code = subprocess.run([str(binary), deck], cwd=directory, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=300).returncode
    except subprocess.TimeoutExpired:
        return dict(exit='timeout', spooles_threads=[])
    text = (directory/'out.log').read_text()
    used = sorted(set(int(x) for x in re.findall(r'Using up to (\d+) cpu\(s\) for spooles', text)))
    return dict(exit=code, spooles_threads=used)


def dat_eigenvalues(directory, deck):
    """First EIGENVALUE OUTPUT table of the .dat file (7 significant digits)."""
    lines = (directory/f'{deck}.dat').read_text().splitlines()
    start = next((i for i, l in enumerate(lines) if 'E I G E N V A L U E   O U T P U T' in l), None)
    if start is None:
        raise ValueError('no eigenvalue table in .dat')
    values = []
    for line in lines[start+1:]:
        fields = line.split()
        if values and not fields:
            break
        if len(fields) >= 2 and fields[0].isdigit():
            if int(fields[0]) != len(values)+1:
                raise ValueError('eigenvalue table out of order')
            values.append(float(fields[1]))
    if not values:
        raise ValueError('empty eigenvalue table in .dat')
    return np.array(values)


def eigenpairs(directory, deck=DECK):
    """Eigenvalues and eigenvectors of a STORAGE=YES .eig file (int32 ITG).

    Only the two layouts written by arpack.c are accepted: header
    (0, 1, 0) followed by the mode count, or (0, 1, 1) followed by
    reference displacements and then the mode count. The mode count must equal
    the logged U^T*M*U count and the .dat eigenvalue table; in the perturbation
    layout exactly one offset may satisfy both. Eigenvalues must be finite,
    positive, ordered and match .dat to 1e-6; vectors finite and nonzero.
    """
    log = (directory/'out.log').read_text()
    found = re.findall(r'number of equations\s*\n\s*(\d+)', log)
    if len(set(found)) != 1:
        raise ValueError('missing or inconsistent number of equations')
    neq = int(found[0])
    expected = len(re.findall(r'U\^T\*M\*U=', log))
    table = dat_eigenvalues(directory, deck)
    if expected != len(table):
        raise ValueError('logged mode count differs from .dat eigenvalue table')
    raw = (directory/f'{deck}.eig').read_bytes()
    head = np.frombuffer(raw[:12], '<i4')
    if len(head) != 3 or list(head[:2]) != [0, 1] or head[2] not in (0, 1):
        raise ValueError('unsupported .eig header')

    def matches(offset):
        if offset+4+8*expected > len(raw) or np.frombuffer(raw[offset:offset+4], '<i4')[0] != expected:
            return False
        values = np.frombuffer(raw[offset+4:offset+4+8*expected], '<f8')
        return bool(np.isfinite(values).all() and np.allclose(values, table, rtol=1e-6, atol=0))

    if head[2] == 0:
        starts = [12] if matches(12) else []
    else:
        starts = [o for o in range(20, len(raw)-4, 8) if matches(o)]
    if len(starts) != 1:
        raise ValueError('mode count/eigenvalues not uniquely located in supported .eig layout')
    start = starts[0]
    nev = expected
    values = np.frombuffer(raw[start+4:start+4+8*nev], '<f8').copy()
    rest = np.frombuffer(raw[start+4+8*nev:], '<f8')
    if (len(raw)-start-4) % 8 or len(rest) < nev*neq + 2*neq:
        raise ValueError('truncated or misaligned .eig file')
    vectors = rest[-nev*neq:].reshape(nev, neq).copy()
    if (not np.isfinite(values).all() or np.any(values <= 0) or np.any(np.diff(values) < 0)
            or not np.isfinite(vectors).all() or np.any(np.max(abs(vectors), axis=1) == 0)):
        raise ValueError('nonfinite, nonpositive or unordered eigenpairs')
    return values, vectors


def mask(header):
    """Frame header with the 100CL value field (time/frequency) blanked."""
    return tuple(l[:12]+' '*12+l[24:] if l.startswith('  100CL') else l for l in header)


def frames(directory, base, deck, quantity):
    """Matched frames; every frame must agree in structure, ids and layout."""
    _, a = read_frd(directory/f'{deck}.frd')
    _, b = read_frd(base/f'{deck}.frd')
    if len(a) != len(b):
        raise ValueError('FRD frame count differs')
    for index, (x, y) in enumerate(zip(a, b), 1):
        if (x.quantity != y.quantity or x.ids != y.ids or x.components != y.components
                or x.descriptors != y.descriptors or x.values.shape != y.values.shape
                or mask(x.header) != mask(y.header)):
            raise ValueError(f'FRD frame {index} identity, header or layout differs')
    pairs = [(x, y) for x, y in zip(a, b) if x.quantity == quantity]
    if not pairs:
        raise ValueError(f'no {quantity} frames')
    return a, b, pairs


def differences(directory, base, deck=DECK, quantity='SENSTRE'):
    values, vectors = eigenpairs(directory, deck)
    refvalues, refvectors = eigenpairs(base, deck)
    if values.shape != refvalues.shape or vectors.shape != refvectors.shape:
        raise ValueError('eigenpair count or dimension differs')
    _, _, pairs = frames(directory, base, deck, quantity)
    sen = []
    for x, y in pairs:
        scale = np.max(abs(y.values), axis=0)
        if np.any(scale == 0):
            raise ValueError(f'{quantity} component with zero reference scale')
        sen.append(float(np.max(np.max(abs(x.values-y.values), axis=0)/scale)))
    vec = [float(np.max(abs(np.sign(a @ b)*a-b))/np.max(abs(b))) for a, b in zip(vectors, refvectors)]
    return dict(eigenvalue=[float(v) for v in abs(values-refvalues)/refvalues],
                eigenvector=vec, senstre=sen)


def identical(directory, other, deck=DECK, quantity='SENSTRE'):
    """Direct identity of parsed eigenpairs and every parsed FRD frame."""
    values, vectors = eigenpairs(directory, deck)
    othervalues, othervectors = eigenpairs(other, deck)
    a, b, _ = frames(directory, other, deck, quantity)
    return bool(np.array_equal(values, othervalues) and np.array_equal(vectors, othervectors)
                and all(x.header == y.header and np.array_equal(x.values, y.values)
                        for x, y in zip(a, b)))


def assess(runs, work, name, quantity):
    """Fill differences and checks; any inconsistency is recorded as failure."""
    base = work/'serial'
    for label, entry in runs.items():
        if label != 'serial' and entry['exit'] == 0 and runs['serial']['exit'] == 0:
            try:
                entry.update(differences(work/label, base, name, quantity))
            except (ValueError, OSError) as error:
                entry['error'] = str(error)
    ok = lambda *labels: all(runs[l]['exit'] == 0 and 'error' not in runs[l] for l in labels)

    def same(a, b):
        try:
            return ok(a, b) and identical(work/a, work/b, name, quantity)
        except (ValueError, OSError):
            return False
    integrity = dict(
        native_exits_zero=all(e['exit'] == 0 for e in runs.values()),
        outputs_consistent=all('error' not in e for e in runs.values()),
        serial_repeat_identical=same('serial', 'serial_repeat'),
        mt1_identical_to_serial=same('serial', 'mt1') and runs['mt1']['spooles_threads'] == [1],
        mt4_repeat_identical=same('mt4', 'mt4_repeat') and runs['mt4']['spooles_threads'] == [4],
        eigenpairs_roundoff_only=ok('mt4') and max(runs['mt4']['eigenvalue']
                                                   + runs['mt4']['eigenvector']) < 1e-10)
    controls = [f'serial_{n}' for n in SHIFTS]
    classification = dict(envelope=None, mt4_over_envelope=None,
                          serial_controls_show_comparable_spread=False)
    if ok('mt4', *controls) and len({len(runs[l]['senstre']) for l in controls+['mt4']}) == 1:
        envelope = [max(runs[l]['senstre'][i] for l in controls) for i in range(len(runs['mt4']['senstre']))]
        classification.update(
            envelope=envelope,
            mt4_over_envelope=[m/e if e else None for m, e in zip(runs['mt4']['senstre'], envelope)],
            serial_controls_show_comparable_spread=all(
                m <= 2*e for m, e in zip(runs['mt4']['senstre'], envelope)))
    return integrity, classification


def main():
    serial, mt, test, output = (Path(a).resolve() for a in sys.argv[1:5])
    name = sys.argv[5] if len(sys.argv) > 5 else DECK
    quantity = sys.argv[6] if len(sys.argv) > 6 else 'SENSTRE'
    work = output.with_suffix('.runs')
    deck = (test/f'{name}.inp').read_text()
    report = dict(scope=__doc__, deck=name, quantity=quantity, deck_sha256=sha(test/f'{name}.inp'),
                  serial_sha256=sha(serial), mt_sha256=sha(mt), tool_sha256=sha(__file__),
                  qualification=f'OPEN: strict {quantity} comparison still fails; this '
                  'classifies its cause, it does not waive it.', runs={})
    runs = report['runs']
    passed = False
    try:
        runs['serial'] = run(serial, deck, work/'serial', 1, name)
        runs['serial_repeat'] = run(serial, deck, work/'serial_repeat', 1, name)
        for label, shift in SHIFTS.items():
            runs[f'serial_{label}'] = run(serial, translate(deck, shift), work/f'serial_{label}', 1, name)
        runs['mt1'] = run(mt, deck, work/'mt1', 1, name)
        runs['mt4'] = run(mt, deck, work/'mt4', 4, name)
        runs['mt4_repeat'] = run(mt, deck, work/'mt4_repeat', 4, name)
        integrity, classification = assess(runs, work, name, quantity)
        report.update(integrity=integrity, cause_classification=classification)
        passed = all(integrity.values()) and classification['serial_controls_show_comparable_spread']
    except Exception as error:  # durable failed receipt, then re-raise
        report['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        report['passed'] = passed
        output.write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(integrity=report['integrity'],
                          cause_classification=report['cause_classification']), indent=1))
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
