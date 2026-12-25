#!/usr/bin/env python3
"""Assess supported DAT physical fields against qualified serial patched output.

IDs, set names, times, ordering and field shapes must match. Compare each physical
field separately, excluding identifiers from its scale. Modal fields, unsupported
quantities, FRD data and unprinted internal state need separate assessment. This
report never declares complete MT qualification, even if every supported field
matches. Run only after collecting native solver statuses separately.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np

PREFIXES = ('displacements (', 'velocities (', 'accelerations (', 'forces (',
            'stresses (', 'strains (', 'equivalent plastic strain (',
            'temperatures', 'static temperatures', 'static pressures',
            'internal energy density (', 'global coordinates (')


def read_fields(path):
    blocks, unassessed = [], []
    title, identifiers, values = None, [], []
    modal = False

    def finish():
        if title is not None:
            if not values:
                unassessed.append(dict(title=title, reason='empty output set; no field values'))
            else:
                blocks.append((title, identifiers[:], np.asarray(values)))

    for line in path.read_text().splitlines():
        text = ' '.join(line.lower().split())
        if re.fullmatch(r's t e p \d+', text):
            modal = False
        if 'e i g e n v a l u e' in text or 'b u c k l i n g' in text:
            modal = True
        # Native PEEQ headers print ')for set' without the space after ')'.
        if re.search(r'\bfor set\s', text):
            finish()
            title, identifiers, values = None, [], []
            if modal:
                unassessed.append(dict(title=text, reason='modal field requires basis assessment'))
            elif text.startswith(PREFIXES):
                title = text
            else:
                unassessed.append(dict(title=text, reason='unsupported physical quantity'))
            continue
        row = text.split()
        if title is not None and row and row[0].isdigit():
            skip = 2 if 'integ.pnt.' in title else 1
            identity = tuple(int(x) for x in row[:skip])
            data = row[skip:]
            if title.startswith(('stresses (', 'strains (')) and len(data) == 7:
                # Native output may append a named local coordinate system.
                # Preserve it as identity; its digits must never enter a scale.
                try:
                    float(data[-1].replace('d', 'e'))
                except ValueError:
                    identity += (data[-1],)
                    data = data[:-1]
                else:
                    raise ValueError('unexpected seventh stress/strain component')
            if skip == 1 and len(data) == 4 and data[-1] == 'l':
                identity += (data[-1],)
                data = data[:-1]
            identifiers.append(identity)
            values.append([float(x.replace('d', 'e')) for x in data])
        elif title is not None and values:
            finish()
            title, identifiers, values = None, [], []
    finish()
    return blocks, unassessed


def compare(actual, reference):
    a, unassessed_a = read_fields(actual)
    b, unassessed_b = read_fields(reference)
    if len(a) != len(b) or unassessed_a != unassessed_b:
        raise ValueError('physical field or unassessed quantity structure differs')
    assessments = []
    for (title, ids, x), (label, refids, y) in zip(a, b):
        if title != label or ids != refids or x.shape != y.shape or not x.size:
            raise ValueError('field times, sets, identifiers or shapes differ')
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('nonfinite physical field')
        error, scale = float(np.max(abs(x-y))), float(np.max(abs(y)))
        assessments.append(dict(quantity=title, rows=len(ids), maximum_absolute_error=error,
                                reference_scale=scale, passed=error <= 1e-12+1e-6*scale))
    return assessments, unassessed_a


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('actual', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    report = dict(scope=__doc__, tolerance='1e-12 absolute + 1e-6 of each reference field maximum',
                  files=[], supported_fields_match=False,
                  qualification='OPEN: this is a partial DAT field assessment, not complete MT qualification.')
    for reference in sorted(args.reference.glob('*.dat')):
        actual = args.actual/reference.name
        entry = dict(file=reference.name)
        report['files'].append(entry)
        if not actual.is_file():
            entry['error'] = 'missing actual output'
            continue
        entry.update(actual_sha256=hashlib.sha256(actual.read_bytes()).hexdigest(),
                     reference_sha256=hashlib.sha256(reference.read_bytes()).hexdigest())
        try:
            fields, unassessed = compare(actual, reference)
            entry.update(fields=fields, unassessed=unassessed)
        except (ValueError, UnicodeError) as error:
            entry['error'] = str(error)
    fields = [x for f in report['files'] for x in f.get('fields', [])]
    errors = [f for f in report['files'] if 'error' in f]
    failed = [x for x in fields if not x['passed']]
    report.update(supported_fields_match=bool(fields) and not errors and not failed,
                  assessed_fields=len(fields), failed_fields=len(failed), file_errors=len(errors),
                  unassessed_quantities=sum(len(f.get('unassessed', [])) for f in report['files']))
    with args.output.open('x') as f:
        f.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('supported_fields_match','assessed_fields',
                                            'failed_fields','file_errors','unassessed_quantities')},indent=2))
    raise SystemExit(0 if report['supported_fields_match'] else 1)


if __name__ == '__main__':
    main()
