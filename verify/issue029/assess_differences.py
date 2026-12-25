#!/usr/bin/env python3
"""Apply the release rule for multithreaded differences (decided 2026-12-20).

Input: a completed MT suite and the qualified serial suite. Every component
outside the strict tolerance (1e-12 + 1e-6 of the reference maximum; the
components of one FRD vector or tensor share their largest value) must be
  (1) at most 3 times the largest difference that reordered SERIAL solvers show
      on the same component of the same deck, or
  (2) at most one unit in the last printed digit at every value.
Everything else blocks release. A changed mesh or output layout is accepted
only if a reordered serial solver also changes it; its fields stay unassessed.

Accepted differences are listed in the report and belong in the release notes.
The rule says nothing about modal, binary or other unassessed output. It is no
substitute for check_factorizations.py: a rare wrong solve need not occur in
one suite run. Build the controls with build_reordered.sh.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_ordering_null as control
import compare_fields
import compare_frd

FACTOR = 3.0
DIGITS = dict(dat=7, frd=6)  # significant digits that CalculiX prints


def last_digit(actual, reference, digits):
    """True if every value differs by at most one unit in its last printed digit."""
    size = np.maximum(abs(actual), abs(reference))
    unit = np.zeros_like(size)
    used = size > 0
    unit[used] = 10.0**(np.floor(np.log10(size[used]))-digits+1)
    return bool(np.all(abs(actual-reference) <= 1.001*unit))


def columns(path, ext):
    """Values behind each assessed component, in the order of the comparators."""
    if ext == 'dat':
        return [x for _, _, x in compare_fields.read_fields(path)[0]]
    return [f.values[:, c] for f in compare_frd.read_frd(path)[1]
            if not f.modal and f.ids for c in range(len(f.components))]


def decide(error, serial_errors, digit_only):
    if error <= FACTOR*max(serial_errors, default=0.):
        return 'serial reordering'
    return 'last printed digit' if digit_only else 'BLOCKS'

def structure_kind(text):
    """Classify a structural problem; only two kinds may ride on controls.

    'mesh changed' is the documented valid changed-mesh case (its fields stay
    unassessed); 'unassessed' is a recognized format needing a different
    reader; 'blocks' covers missing files, nonfinite fields, malformed or
    truncated output and parser failures.
    """
    if text.startswith('FRD mesh differs'):
        return 'mesh changed'
    if text.endswith('requires separate assessment'):
        return 'unassessed'
    return 'blocks'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mt_suite', type=Path)
    p.add_argument('serial_suite', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--base', type=Path, required=True)
    p.add_argument('--reordered', type=Path, nargs='+', required=True)
    p.add_argument('--jobs', type=int, default=6)
    p.add_argument('--timeout', type=float, default=300)
    a = p.parse_args()
    a.output.mkdir(parents=True)
    decks = sorted({f.stem for e in ('dat', 'frd') for f in a.serial_suite.glob(f'*.{e}')
                    if (a.serial_suite/f'{f.stem}.inp').is_file()})
    flagged, assessed, unassessed = {}, 0, []
    for deck in decks:
        rows, problems = control.errors(a.mt_suite, a.serial_suite, deck)
        assessed += len(rows)
        outside = {k: v for k, v in rows.items() if not v[2]}
        # Reordering cannot qualify unsupported quantities. Preserve their
        # coverage without launching solver controls solely for those fields.
        for ext, text in list(problems.items()):
            if structure_kind(text) == 'unassessed':
                unassessed.append(dict(file=f'{deck}.{ext}', structure=text,
                                       structure_kind='unassessed', verdict='unassessed'))
                del problems[ext]
        if outside or problems:
            flagged[deck] = outside, problems
    runs = {'base': a.base, **{b.name: b for b in a.reordered}}

    def work(task):
        name, deck = task
        folder = a.output/name/deck
        status = control.run(runs[name].resolve(), deck, a.serial_suite, folder, 1, a.timeout)
        return task, status, *control.errors(folder, a.serial_suite, deck), folder

    with ThreadPoolExecutor(a.jobs) as pool:
        done = {t: r for t, *r in pool.map(work, [(r, d) for d in flagged for r in runs])}
    invalid, excluded_controls = [], []
    usable = {}
    for (name, deck), (status, _, problems, _) in done.items():
        failures = {ext: text for ext, text in problems.items()
                    if structure_kind(text) == 'blocks'}
        usable[name, deck] = status['exit'] == 0 and not status.get('timeout') and not failures
        if status['exit'] != 0 or status.get('timeout'):
            invalid.append(f'{deck} {name}: {status}')
        for ext, text in failures.items():
            detail = f'{deck}.{ext} {name}: {text}'
            if name == 'base':
                invalid.append(detail)
            else:
                # The release rule needs valid evidence on the same deck,
                # not every ordering variant. Never use this control's
                # numbers; other complete controls may still establish it.
                excluded_controls.append(detail)
    results = list(unassessed)
    for deck, (outside, problems) in flagged.items():
        for ext in ('dat', 'frd'):  # the unchanged rebuild must repeat the serial suite exactly
            ref, new = a.serial_suite/f'{deck}.{ext}', done['base', deck][3]/f'{deck}.{ext}'
            if ref.is_file() and not (new.is_file() and control.same_text(ref, new)):
                invalid.append(f'{deck}.{ext}: serial rebuild differs from the serial suite')
        others = [done[r, deck] for r in runs if r != 'base' and usable[r, deck]]
        values = {e: (columns(a.mt_suite/f'{deck}.{e}', e), columns(a.serial_suite/f'{deck}.{e}', e))
                  for e in {k[0] for k in outside}}
        for key, (error, scale, _) in outside.items():
            serial = [o[1][key][0] for o in others if key in o[1]]
            x, y = (v[key[1]] for v in values[key[0]])
            results.append(dict(file=f'{deck}.{key[0]}', component=key[2], index=key[1], error=error, scale=scale,
                                serial_errors=serial, verdict=decide(error, serial, last_digit(x, y, DIGITS[key[0]]))))
        for ext, text in problems.items():
            same = any(o[2].get(ext) == text for o in others)
            kind = structure_kind(text)
            # A missing file, nonfinite/malformed/truncated output or parser
            # failure is a structural problem, not an elimination-order
            # difference: identical control failures cannot authorize it.
            # Unsupported formats stay explicitly unassessed, never qualified.
            if kind == 'mesh changed':
                verdict = 'serial reordering' if same else 'BLOCKS'
            elif kind == 'unassessed':
                # A recognized format with a different reader: explicitly
                # unassessed, never qualified, so it can never pass or block
                # on control agreement either.
                verdict = 'unassessed'
            else:
                verdict = 'BLOCKS'
            results.append(dict(file=f'{deck}.{ext}', structure=text, structure_kind=kind,
                                verdict=verdict))
    count = {v: sum(r['verdict'] == v for r in results)
             for v in ('serial reordering', 'last printed digit', 'unassessed', 'BLOCKS')}
    passed = not invalid and not count['BLOCKS'] and assessed > 0
    report = dict(scope=__doc__, assessed=assessed,
                  outside_strict_tolerance=len(results)-count['unassessed'], verdicts=count,
                  invalid=invalid, passed=passed, results=results,
                  excluded_controls=excluded_controls,
                  complete_output_assessment=bool(assessed) and not invalid
                      and not any('structure' in r for r in results),
                  full_mt_qualified=False,
                  binaries={n: control.sha(b) for n, b in runs.items()})
    (a.output/'report.json').write_text(json.dumps(report, indent=1, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('assessed', 'outside_strict_tolerance', 'verdicts', 'invalid', 'passed')}))
    for r in results:
        if r['verdict'] != 'serial reordering':
            print(r)
    raise SystemExit(0 if passed else 1)


if __name__ == '__main__':
    main()
