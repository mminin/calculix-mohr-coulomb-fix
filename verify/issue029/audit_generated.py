#!/usr/bin/env python3
"""Audit DAT/FRD reports that have no same-stem input deck.

The ordinary assessor selects same-stem input/output pairs. Generated network,
substructure and refinement reports also need coverage. Exact output equality
(except leading textual FRD 1U metadata) is sufficient against a qualified
reference. Different supported binary mesh-only files must preserve identities
and topology and pass the strict coordinate tolerance separately on each axis.
Anything else remains explicitly unresolved rather than inheriting its parent's
result. Extra or missing reports block complete coverage.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from assess_remaining import identical
from compare_binary_mesh import compare
from check_ordering_null import sha


def audit(actual, reference):
    reports = lambda p: {f.name for ext in ('dat', 'frd') for f in p.glob(f'*.{ext}')}
    report = dict(scope=__doc__, files=[], extra_actual_reports=sorted(reports(actual)-reports(reference)),
                  missing_reports=sorted(reports(reference)-reports(actual)), full_mt_qualified=False)
    for name in sorted(reports(reference)):
        if (reference/f'{Path(name).stem}.inp').is_file():
            continue
        row = dict(file=name); report['files'].append(row)
        try:
            a, b = actual/name, reference/name
            row.update(actual_sha256=sha(a), reference_sha256=sha(b))
            if identical(a, b):
                row.update(certificate='identical reported output', passed=True)
            elif b.suffix == '.frd':
                row['comparison'] = compare(a, b)
                row.update(certificate='binary mesh-only coordinates', passed=row['comparison']['passed'])
            else:
                row.update(passed=False, error='different generated output needs separate assessment')
        except (ValueError, OSError) as error:
            row.update(passed=False, error=str(error))
    report['passed'] = not report['extra_actual_reports'] and not report['missing_reports'] \
        and all(f['passed'] for f in report['files'])
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('actual', type=Path); p.add_argument('reference', type=Path)
    p.add_argument('output', type=Path)
    a = p.parse_args(); report = audit(a.actual, a.reference)
    with a.output.open('x') as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(passed=report['passed'], generated_reports=len(report['files']),
                         missing=report['missing_reports'], extra=report['extra_actual_reports'])))
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
