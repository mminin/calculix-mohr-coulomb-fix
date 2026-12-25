#!/usr/bin/env python3
"""Assess reported cyclic MAXS and frequency sensitivities against serial output.

Every reported component is compared without sign/phase fitting. Outside the
strict field tolerance, apply the same release rule as assess_differences.py:
at most three times valid serial reordering scatter on the same component of
the same deck, or one last printed digit at every value. The selected MAXS
tensor can change phase, so its raw components are deliberately retained in
the assessment rather than silently discarded in favour of MAG alone.

Check each MAXS tensor's principal magnitude against MAG using only its actual
six-significant-digit printing uncertainty (Weyl's inequality). A wrong or
incomplete serial control supplies no evidence for any component of its deck.
This is an output certificate, not a general eigenspace/phase equivalence test.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assess_differences import decide, last_digit
import check_ordering_null as control
from compare_frd import read_frd, UnsupportedFRD
from compare_modal import metadata, direct_metadata

TENSOR = ('SXX', 'SYY', 'SZZ', 'SXY', 'SYZ', 'SZX', 'MAG')


def half_digit(values):
    """Maximum absolute rounding error for FRD's %12.5E fields."""
    result = np.zeros_like(values)
    used = abs(values) > 0
    result[used] = .5*10.**(np.floor(np.log10(abs(values[used])))-5)
    return result


def check_maxs(frame):
    if frame.components != TENSOR or not frame.ids:
        raise ValueError('incomplete MAXS components or empty node set')
    v = frame.values
    tensor, uncertainty = np.zeros((2, len(v), 3, 3))
    widths = half_digit(v)
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (1, 2), (0, 2))):
        tensor[:, i, j] = tensor[:, j, i] = v[:, k]
        uncertainty[:, i, j] = uncertainty[:, j, i] = widths[:, k]
    magnitude = np.max(abs(np.linalg.eigvalsh(tensor)), axis=1)
    # The Frobenius norm bounds the operator norm of any rounding perturbation.
    bound = np.linalg.norm(uncertainty, axis=(1, 2))+widths[:, 6]
    bound += 64*np.finfo(float).eps*np.maximum(magnitude, v[:, 6])
    if np.any(v[:, 6] < 0) or np.any(abs(magnitude-v[:, 6]) > bound):
        raise ValueError('MAXS MAG inconsistent with tensor at printing precision')


def components(actual, reference):
    """Validate the complete FRD layout, return supported raw cyclic fields."""
    mesh, a = read_frd(actual)
    refmesh, b = read_frd(reference)
    if mesh != refmesh or len(a) != len(b):
        raise ValueError('FRD mesh or frame count differs')
    result = {}
    for index, (x, y) in enumerate(zip(a, b), 1):
        if (x.quantity, x.descriptors, x.ids, x.values.shape, x.modal) != \
                (y.quantity, y.descriptors, y.ids, y.values.shape, y.modal):
            raise ValueError(f'FRD frame {index} layout differs')
        if not x.modal:
            if x.header != y.header:
                raise ValueError(f'FRD frame {index} nonmodal metadata differs')
            continue
        key, hid, act, generic = metadata(x)
        refkey, refhid, ref, refgeneric = metadata(y)
        if (key, hid, generic) != (refkey, refhid, refgeneric):
            raise ValueError(f'FRD frame {index} modal identity differs')
        if not (direct_metadata(act) and direct_metadata(ref)):
            raise ValueError(f'FRD frame {index} eigenvalue, frequency or mass differs/invalid')
        if hid is None or hid < 0 or x.quantity not in ('MSTRESS', 'SENFREQ'):
            raise ValueError('unsupported cyclic field family')
        if not x.ids:
            raise ValueError('empty cyclic node set')
        if x.quantity == 'MSTRESS':
            check_maxs(x)
            check_maxs(y)
        elif x.components != ('DFDN', 'DFDNFIL'):
            raise ValueError('unexpected sensitivity components')
        for name in ('1PGK', '1PGM', 'frequency'):
            result[index, key[0], key[1], 'metadata', name] = \
                np.array([act[name]]), np.array([ref[name]])
        for column, component in enumerate(x.components):
            result[index, key[0], key[1], x.quantity, component] = \
                x.values[:, column], y.values[:, column]
    if not result:
        raise ValueError('no supported cyclic fields')
    return result


def assess(actual, reference, controls):
    """Controls must already have passed native exits and whole-deck checks."""
    rows = components(actual, reference)
    variants = [components(p, reference) for p in controls]
    result = []
    for key, (x, y) in rows.items():
        error, scale = float(np.max(abs(x-y))), float(np.max(abs(y)))
        serial = [float(np.max(abs(v[key][0]-y))) for v in variants]
        verdict = 'strict' if error <= 1e-12+1e-6*scale else \
            decide(error, serial, key[3] != 'metadata' and last_digit(x, y, 6))
        result.append(dict(frame=key[0], step=key[1], mode=key[2], quantity=key[3],
            component=key[4], error=error, scale=scale, serial_errors=serial, verdict=verdict))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actual', type=Path)
    p.add_argument('reference', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--reordered', type=Path, nargs='+', required=True)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--timeout', type=float, default=180)
    args = p.parse_args()
    args.output.mkdir(parents=True)
    decks = []
    for f in sorted(args.reference.glob('*.frd')):
        try:
            frames = read_frd(f)[1]
        except UnsupportedFRD:
            continue
        if any(x.modal and x.quantity in ('MSTRESS', 'SENFREQ') for x in frames):
            decks.append(f.stem)
    runs = {'base': args.base, **{b.name: b for b in args.reordered}}

    def run(task):
        name, deck = task
        folder = args.output/name/deck
        status = control.run(runs[name].resolve(), deck, args.reference, folder, 1, args.timeout)
        problems = []
        try:
            if status['exit'] != 0 or status['timeout']:
                raise ValueError(f'native exit: {status}')
            components(folder/f'{deck}.frd', args.reference/f'{deck}.frd')
            # DAT parsing may leave unsupported quantities, but any malformed
            # file/layout invalidates this entire control. Modal exclusions in
            # FRD are covered by the reader above.
            _, errors = control.errors(folder, args.reference, deck)
            for ext, error in errors.items():
                if not error.endswith('requires separate assessment'):
                    raise ValueError(f'{ext}: {error}')
            if name == 'base':
                for ext in ('dat', 'frd'):
                    ref = args.reference/f'{deck}.{ext}'
                    if ref.is_file() and not control.same_text(folder/ref.name, ref):
                        raise ValueError(f'{ext}: baseline does not reproduce serial output')
        except (ValueError, OSError) as error:
            problems.append(str(error))
        return task, dict(status, problems=problems)

    with ThreadPoolExecutor(args.jobs) as pool:
        statuses = dict(pool.map(run, [(n, d) for d in decks for n in runs]))
    invalid, excluded, files = [], [], []
    for deck in decks:
        entry = dict(file=f'{deck}.frd', runs={n: statuses[n, deck] for n in runs})
        files.append(entry)
        for name in runs:
            errors = statuses[name, deck]['problems']
            if errors:
                (invalid if name == 'base' else excluded).append(dict(deck=deck, run=name, errors=errors))
        controls = [args.output/n/deck/f'{deck}.frd' for n in runs
                    if n != 'base' and not statuses[n, deck]['problems']]
        try:
            entry['components'] = assess(args.actual/f'{deck}.frd', args.reference/f'{deck}.frd', controls)
            entry['actual_sha256'] = control.sha(args.actual/f'{deck}.frd')
            entry['reference_sha256'] = control.sha(args.reference/f'{deck}.frd')
        except (ValueError, OSError) as error:
            entry['error'] = str(error)
    checks = [r for f in files for r in f.get('components', [])]
    failed = [dict(file=f['file'], **r) for f in files for r in f.get('components', []) if r['verdict'] == 'BLOCKS']
    errors = [f['file'] for f in files if 'error' in f]
    report = dict(scope=__doc__, files=files, invalid=invalid, excluded_controls=excluded,
        assessed_components=len(checks), assessed_modes=len({(f['file'], r['step'], r['mode'])
            for f in files for r in f.get('components', [])}),
        failed=failed, file_errors=errors, full_mt_qualified=False,
        passed=bool(checks) and not invalid and not failed and not errors,
        binaries={n: control.sha(b) for n, b in runs.items()})
    (args.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('assessed_components', 'assessed_modes', 'invalid', 'failed', 'file_errors', 'passed')}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
