#!/usr/bin/env python3
"""Assess joint refinement coordinates and fields on identical mesh topology.

Generated node coordinates are reported quantities too. With identical ordered
node IDs and connectivity, compare each coordinate axis and every field
component under the unchanged strict/serial-reordering/last-digit release rule.
This compares the complete reported remeshing result, including fields; it does
not interpolate different meshes or assert equality at identical spatial points.
Changed topology, identities, times or frame layouts remain blocking.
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
from compare_frd import read_frd, numbers


def read(path):
    mesh, frames = read_frd(path)
    layout, ids, xyz = [], [], []
    active, blocks, expected = False, 0, 0
    for line in mesh:
        if line.startswith('2C '):
            blocks += 1
            expected = int(line.split()[1])
            active = True
            layout.append(line)
        elif active and line.startswith(' -1'):
            node, values = int(line[3:13]), numbers(line)
            if node <= 0 or len(values) != 3:
                raise ValueError('invalid refinement coordinate row')
            ids.append(node); xyz.append(values)
            layout.append(('node', node))
        else:
            active = False
            layout.append(line)
    if blocks != 1 or expected <= 0 or len(ids) != expected or len(set(ids)) != len(ids):
        raise ValueError('invalid refinement node block/count/IDs')
    xyz = np.array(xyz)
    if not np.isfinite(xyz).all():
        raise ValueError('nonfinite refinement coordinates')
    values = {f'coordinates {c}': xyz[:, i] for i, c in enumerate('XYZ')}
    for index, frame in enumerate(frames, 1):
        if frame.modal or not frame.ids or not set(frame.ids) <= set(ids):
            raise ValueError('unsupported modal/empty field or invalid field node IDs')
        for column, component in enumerate(frame.components):
            values[f'frame {index} {frame.quantity} {component}'] = frame.values[:, column]
    if not frames:
        raise ValueError('expected refinement result fields')
    signature = tuple(layout), tuple((f.header, f.quantity, f.descriptors, f.ids, f.values.shape) for f in frames)
    return signature, values


def compare(actual, reference, controls=()):
    signature, ref = read(reference)
    variants = []
    for path in (actual, *controls):
        other, values = read(path)
        if signature != other or values.keys() != ref.keys():
            raise ValueError('refinement topology, IDs, time or field layout differs')
        variants.append(values)
    result = []
    for component, y in ref.items():
        x = variants[0][component]
        error, scale = float(np.max(abs(x-y))), float(np.max(abs(y)))
        serial = [float(np.max(abs(v[component]-y))) for v in variants[1:]]
        result.append(dict(component=component, rows=len(y), error=error, scale=scale,
            serial_errors=serial, verdict='strict' if error <= 1e-12+1e-6*scale else
            decide(error, serial, last_digit(x, y, 6))))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actual', type=Path); p.add_argument('reference', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--decks', nargs='+', required=True)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--reordered', type=Path, nargs='+', required=True)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--timeout', type=float, default=180)
    a = p.parse_args(); a.output.mkdir(parents=True)
    runs = {'base': a.base, **{b.name: b for b in a.reordered}}

    def run(task):
        name, deck = task; folder = a.output/name/deck
        status = control.run(runs[name].resolve(), deck, a.reference, folder, 1, a.timeout)
        problems = []
        try:
            if status['exit'] != 0 or status['timeout']:
                raise ValueError(f'native exit: {status}')
            compare(folder/f'{deck}.frd', a.reference/f'{deck}.frd')
            _, errors = control.errors(folder, a.reference, deck)
            for ext, error in errors.items():
                if not error.startswith('FRD mesh differs') and not error.endswith('requires separate assessment'):
                    raise ValueError(f'{ext}: {error}')
            if name == 'base':
                for ext in ('dat', 'frd'):
                    ref = a.reference/f'{deck}.{ext}'
                    if ref.is_file() and not control.same_text(folder/ref.name, ref):
                        raise ValueError(f'{ext}: baseline does not reproduce serial output')
        except (ValueError, OSError) as error:
            problems.append(str(error))
        return task, dict(status, problems=problems)

    with ThreadPoolExecutor(a.jobs) as pool:
        statuses = dict(pool.map(run, [(n, d) for d in a.decks for n in runs]))
    report = dict(scope=__doc__, files=[], invalid=[], excluded_controls=[], full_mt_qualified=False)
    for deck in a.decks:
        row = dict(file=f'{deck}.frd', runs={n: statuses[n, deck] for n in runs})
        report['files'].append(row)
        for n in runs:
            errors = statuses[n, deck]['problems']
            if errors:
                (report['invalid'] if n == 'base' else report['excluded_controls']).append(dict(deck=deck, run=n, errors=errors))
        controls = [a.output/n/deck/f'{deck}.frd' for n in runs if n != 'base' and not statuses[n, deck]['problems']]
        try:
            row['components'] = compare(a.actual/f'{deck}.frd', a.reference/f'{deck}.frd', controls)
            row.update(actual_sha256=control.sha(a.actual/f'{deck}.frd'), reference_sha256=control.sha(a.reference/f'{deck}.frd'))
        except (ValueError, OSError) as error:
            row['error'] = str(error)
    report['passed'] = bool(report['files']) and not report['invalid'] and all(
        f.get('components') and all(r['verdict'] != 'BLOCKS' for r in f['components']) for f in report['files'])
    report['binaries'] = {n: control.sha(b) for n, b in runs.items()}
    (a.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('passed', 'invalid', 'excluded_controls')}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
