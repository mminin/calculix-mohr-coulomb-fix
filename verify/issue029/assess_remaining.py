#!/usr/bin/env python3
"""Certify output left unassessed by the typed MT field reader.

Identical reported output is a sufficient certificate even for an unknown
quantity. Otherwise DAT files may use a conservative numeric-table comparison:
all headings, integer identifiers, time/load labels and row/column layouts must
match. Each uninterrupted table column gets its own scale. Numbers outside
numeric records are structural text, never floating tolerances. Native F/B
turning direction is its orientation sign (+1/-1), with no printed-digit
exception: a changed direction needs the same change in a valid serial control.
No sign fitting,
row matching or interpolation is performed. Differences use the established
strict/three-times-serial-scatter/one-printed-digit rule. Unknown FRD formats
that differ remain unassessed; this tool cannot qualify them by control failure.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assess_differences import decide
import check_ordering_null as control

NUMBER = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[EeDd][+-]?\d+)?\Z')


def identical(a, b):
    """Only textual FRD's volatile 1U records may be omitted, never binary."""
    volatile = a.suffix == b.suffix == '.frd'
    a, b = a.read_bytes(), b.read_bytes()
    if a == b:
        return True
    if not volatile:
        return False
    try:
        a, b = a.decode('ascii'), b.decode('ascii')
    except UnicodeDecodeError:
        return False
    def strip(text):
        prefix, lines = True, []
        for line in text.splitlines():
            if line.startswith(('    2C', '    3C', '    1PSTEP')):
                prefix = False
            if not (prefix and line.startswith('    1U')):
                lines.append(line)
        return lines
    return strip(a) == strip(b)


def digit(token):
    mantissa, _, exponent = token.lower().replace('d', 'e').partition('e')
    decimals = len(mantissa.partition('.')[2])
    return 10.**(int(exponent or '0')-decimals)


def read_tables(path):
    signature, tables, active = [], {}, None
    turning = False
    for line, text in enumerate(path.read_text(encoding='ascii').splitlines(), 1):
        tokens = text.split()
        turning_header = ' '.join(tokens) == 'MODE NO TURNING DIRECTION (F=FORWARD,B=BACKWARD)'
        if turning_header:
            turning = True
        direction = turning and len(tokens) == 2 and tokens[0].isdigit() and tokens[1] in ('F', 'B')
        if turning and tokens and not turning_header and not direction:
            turning = False
        if any(t.lower().strip('+-') in ('nan', 'inf', 'infinity') for t in tokens):
            raise ValueError('nonfinite DAT token')
        total = bool(tokens) and tokens[0] == 'TOTAL'
        numeric = direction or bool(tokens) and all(NUMBER.fullmatch(t) for t in (tokens[1:] if total else tokens))
        floats = (1,) if direction else tuple(i for i, t in enumerate(tokens) if '.' in t or 'e' in t.lower() or 'd' in t.lower())
        if not numeric or not floats:
            signature.append(('text', text.rstrip()))
            active = None
            continue
        kind = '<direction>' if direction else '<float>'
        signature.append(('row', tuple(kind if i in floats else t for i, t in enumerate(tokens))))
        if total:
            active = None  # an explicitly labelled one-row physical total
        if active is not None and tables[active]['columns'] != floats:
            # Native matrices can wrap a physical row across records of
            # different widths. Keep each fixed-layout segment separate;
            # the complete row signature still has to match the reference.
            active = None
        if active is None:
            active = line
            tables[active] = dict(columns=floats, values=[], units=[])
        table = tables[active]
        table['values'].append([1. if tokens[1] == 'F' else -1.] if direction else
            [float(tokens[i].replace('D', 'E').replace('d', 'e')) for i in floats])
        table['units'].append([0.] if direction else [digit(tokens[i]) for i in floats])
        if total:
            active = None
    for table in tables.values():
        table['values'] = np.array(table['values'])
        table['units'] = np.array(table['units'])
        if not np.isfinite(table['values']).all() or not np.isfinite(table['units']).all():
            raise ValueError('nonfinite DAT number or print unit')
    return signature, tables


def compare(actual, reference, controls=()):
    signature, ref = read_tables(reference)
    variants = []
    for path in (actual, *controls):
        other, tables = read_tables(path)
        if other != signature or tables.keys() != ref.keys():
            raise ValueError('DAT headings, integer IDs or numeric table layout differs')
        variants.append(tables)
    checks = []
    for line, table in ref.items():
        for i, column in enumerate(table['columns']):
            y, x = table['values'][:, i], variants[0][line]['values'][:, i]
            error, scale = float(np.max(abs(x-y))), float(np.max(abs(y)))
            serial = [float(np.max(abs(v[line]['values'][:, i]-y))) for v in variants[1:]]
            units = np.minimum(table['units'][:, i], variants[0][line]['units'][:, i])
            rounded = bool(np.all(abs(x-y) <= 1.001*units))
            checks.append(dict(table_line=line, column=column, rows=len(y), error=error, scale=scale,
                serial_errors=serial, verdict='strict' if error <= 1e-12+1e-6*scale else decide(error, serial, rounded)))
    return checks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actual', type=Path)
    p.add_argument('reference', type=Path)
    p.add_argument('ordinary_report', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--reordered', type=Path, nargs='+', required=True)
    p.add_argument('--jobs', type=int, default=2)
    p.add_argument('--timeout', type=float, default=180)
    a = p.parse_args()
    a.output.mkdir(parents=True)
    report = dict(scope=__doc__, files=[], invalid=[], excluded_controls=[], full_mt_qualified=False)
    candidates = {r['file']: r for r in json.loads(a.ordinary_report.read_text())['results']
                  if r['verdict'] == 'unassessed' and
                  (r['file'].endswith('.dat') or 'modal field' not in r.get('structure', ''))}
    flagged, entries = [], {}
    for name in sorted(candidates):
        row = dict(file=name, original_reason=candidates[name]['structure'])
        entries[name] = row
        report['files'].append(row)
        try:
            actual, ref = a.actual/name, a.reference/name
            row.update(actual_sha256=control.sha(actual), reference_sha256=control.sha(ref))
            if identical(actual, ref):
                row['certificate'] = 'identical reported output'
            elif ref.suffix == '.dat':
                checks = compare(actual, ref)
                row['components'] = checks
                if checks and all(r['verdict'] != 'BLOCKS' for r in checks):
                    row['certificate'] = 'numeric tables'
                else:
                    flagged.append(ref.stem)
            else:
                row['unassessed'] = 'different unsupported FRD output'
        except (ValueError, OSError) as error:
            row['error'] = str(error)
    runs = {'base': a.base, **{b.name: b for b in a.reordered}}

    def run(task):
        name, deck = task
        folder = a.output/name/deck
        status = control.run(runs[name].resolve(), deck, a.reference, folder, 1, a.timeout)
        problems = []
        try:
            if status['exit'] != 0 or status['timeout']:
                raise ValueError(f'native exit: {status}')
            compare(folder/f'{deck}.dat', a.reference/f'{deck}.dat')
            _, errors = control.errors(folder, a.reference, deck)
            for ext, error in errors.items():
                if not error.endswith('requires separate assessment'):
                    raise ValueError(f'{ext}: {error}')
            if name == 'base':
                for ext in ('dat', 'frd'):
                    ref = a.reference/f'{deck}.{ext}'
                    if ref.is_file() and not identical(folder/ref.name, ref):
                        raise ValueError(f'{ext}: baseline does not reproduce serial output')
        except (ValueError, OSError) as error:
            problems.append(str(error))
        return task, dict(status, problems=problems)

    with ThreadPoolExecutor(a.jobs) as pool:
        statuses = dict(pool.map(run, [(n, d) for d in flagged for n in runs]))
    for deck in flagged:
        row = entries[f'{deck}.dat']
        row['runs'] = {n: statuses[n, deck] for n in runs}
        for n in runs:
            errors = statuses[n, deck]['problems']
            if errors:
                (report['invalid'] if n == 'base' else report['excluded_controls']).append(dict(deck=deck, run=n, errors=errors))
        controls = [a.output/n/deck/f'{deck}.dat' for n in runs if n != 'base' and not statuses[n, deck]['problems']]
        row['components'] = compare(a.actual/f'{deck}.dat', a.reference/f'{deck}.dat', controls)
        if row['components'] and all(c['verdict'] != 'BLOCKS' for c in row['components']):
            row['certificate'] = 'numeric tables'
    report.update(certified_files=sum('certificate' in f for f in report['files']),
        unresolved=[f['file'] for f in report['files'] if 'certificate' not in f],
        binaries={n: control.sha(b) for n, b in runs.items()})
    report['passed'] = bool(report['files']) and not report['invalid'] and not report['unresolved']
    (a.output/'report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('certified_files', 'unresolved', 'invalid', 'passed')}))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
