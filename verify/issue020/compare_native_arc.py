"""Compare both native targets on the pinned compact ramp and matched load grid.

Full completion is required by default. --allow-prefix audits only the shared
accepted prefix after a recorded wall timeout; it cannot qualify the full ramp.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path


from run_small import accepted_rows, assess, audit, printed_fields, read_fields
from small_reproducer import FIXTURE, FIXTURE_SHA256, compact, profile


def compare(first, second, allow_prefix=False):
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    if digest(FIXTURE) != FIXTURE_SHA256:
        raise ValueError('pinned fixture changed')
    expected = profile(compact(FIXTURE.read_text())[0], hold=False)
    report = dict(scope=__doc__, full_original_model_accepted=False,
                  release_ready=False, targets=[], fields=[])
    tables, histories = [], []
    for directory in (first, second):
        receipt = json.loads((directory.parent/'results.json').read_text())
        runs = [r for r in receipt['runs'] if r['case'] == 'newton-ramp']
        if receipt['state'] != 'completed' or len(runs) != 1:
            raise ValueError('completed ramp receipt required')
        run = runs[0]
        if ((directory/'job.inp').read_text() != expected or
                digest(directory/'job.inp') != run['input_sha256']):
            raise ValueError('native input is not the pinned compact ramp')
        for name in ('job.sta', 'job.cvg', 'job.dat'):
            if digest(directory/name) != run['artifacts_sha256'].get(name):
                raise ValueError('native artifact changed after run')
        rows = accepted_rows((directory/'job.sta').read_text())
        if run['native_exit'] == 0 and not run['timeout']:
            assessment = assess(directory, 0, False, 'newton-ramp', expected)
            complete = True
        elif allow_prefix and run['timeout'] and run['native_exit'] in (-15, -9):
            assessment = dict(accepted_history=audit((directory/'job.cvg').read_text(),
                              (directory/'job.sta').read_text(), allow_empty=False),
                              fields=printed_fields(directory/'job.dat', rows,
                                     range(1, 624), range(1, 181), 27))
            complete = False
        else:
            raise ValueError('full native ramp completion required')
        if assessment['accepted_history']['loose_count'] or not rows:
            raise ValueError('accepted history fails correction limit')
        values, unsupported = read_fields(directory/'job.dat')
        if unsupported:
            raise ValueError('unassessed native output')
        histories.append(rows); tables.append(values)
        report['targets'].append(dict(directory=str(directory), complete=complete,
            binary_sha256=receipt['binary_sha256'], elapsed_seconds=run['elapsed_seconds'],
            native_exit=run['native_exit'], accepted_states=len(rows),
            last_accepted_step_time=rows[-1][5], assessment=assessment))
    common = min(map(len, histories))
    if [r[:2]+r[4:] for r in histories[0][:common]] != [r[:2]+r[4:] for r in histories[1][:common]]:
        raise ValueError('accepted increment grids differ')
    for (title, ids, x), (label, refids, y) in zip(tables[0][:3*common], tables[1][:3*common]):
        if title != label or ids != refids or x.shape != y.shape:
            raise ValueError('matched fields differ in time, identifiers or shape')
        error, scale = float(abs(x-y).max()), float(abs(y).max())
        limit = 1.e-12+1.e-6*scale
        report['fields'].append(dict(quantity=title, error=error, limit=limit,
                                     passed=math.isfinite(error) and error <= limit))
    report.update(matched_increments=common,
                  both_complete=all(t['complete'] for t in report['targets']),
                  fields_passed=len(report['fields']) == 3*common and
                                all(f['passed'] for f in report['fields']))
    if report['both_complete'] and len(histories[0]) != len(histories[1]):
        raise ValueError('complete native increment grids differ')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('first', type=Path)
    parser.add_argument('second', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--allow-prefix', action='store_true')
    args = parser.parse_args()
    result = compare(args.first.resolve(), args.second.resolve(), args.allow_prefix)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False); stream.write('\n')
    raise SystemExit(0 if result['fields_passed'] else 1)
