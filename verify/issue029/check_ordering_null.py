#!/usr/bin/env python3
"""Compare MT output differences with those of reordered SERIAL solvers.

Null experiment for issue 029. Serial builds that differ only in the SPOOLES
elimination ordering constants (spooles.c RNDSEED, TUNE_*) solve the same
equations with equally valid arithmetic. Their spread against the retained
serial output shows how far each printed component moves from round-off alone.

A strict MT flag is 'reproduced by serial reordering' only if (1) at least one
reordered serial run also fails the unchanged strict gate on the same component
and (2) the largest MT error is at most FACTOR times the largest serial error.
Everything else is 'unexplained'. The unmodified serial rebuild must reproduce
the retained output exactly, otherwise the whole report is invalid.

This classifies causes. It waives no strict flag and does not assess modal
vectors, binary files, or fields that the strict comparators leave unassessed.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_fields
import compare_frd

FACTOR = 3.0
CAPS = ('NUMBER_OF_CPUS', 'CCX_NPROC_EQUATION_SOLVER', 'CCX_NPROC_STIFFNESS', 'CCX_NPROC_RESULTS')
# Match scripts/test.sh: restart/view-factor inputs must come from the same
# control binary, not the retained serial run. Otherwise a restart-only step
# can show zero control scatter merely because every control read one identical
# checkpoint, while the MT suite correctly generated its own prerequisite.
PREREQUISITES = {
    'beamhtfc2': ('beamhtfc', 'beamhtfc.rout', 'beamhtfc2.rin'),
    'beamread': ('beamwrite', 'beamwrite.rout', 'beamread.rin'),
    'beamread4': ('beamwrite', 'beamwrite.rout', 'beamread4.rin'),
    'beamread2': ('beamwrite2', 'beamwrite2.rout', 'beamread2.rin'),
    'beamread3': ('beamwrite3', 'beamwrite3.rout', 'beamread3.rin'),
    'axrad2': ('axrad2', 'axrad2.vwf', 'axrad2.vwf'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(binary, deck, source, folder, threads, timeout, _prerequisite=False):
    """One isolated native run; inputs are copied, retained data is only read."""
    folder.mkdir(parents=True)
    text = (source/f'{deck}.inp').read_text(errors='replace')
    names = {f'{deck}.inp', f'{deck}.rin', f'{deck}.vwf'}
    names |= {n.strip().strip('"') for n in re.findall(r'(?:INPUT|FILE)\s*=\s*([^,\s]+)', text, re.I)}
    for name in names:
        if (source/name).is_file():
            shutil.copy(source/name, folder/name)
    prerequisites = []
    if _prerequisite and deck == 'axrad2':
        (folder/f'{deck}.inp').write_text(re.sub(r'^\*VIEWFACTOR,READ', '*VIEWFACTOR,WRITE', text, flags=re.M))
    if not _prerequisite and deck in PREREQUISITES:
        job, generated, destination = PREREQUISITES[deck]
        parent = folder/'_prereq'/job
        status = run(binary, job, source, parent, threads, timeout, _prerequisite=True)
        prerequisites.append(dict(job=job, status=status))
        product = parent/generated
        if status['exit'] != 0 or status['timeout'] or not product.is_file() or not product.stat().st_size:
            return dict(exit=None, timeout=status['timeout'], solver_threads=[],
                        error='prerequisite failed or produced no input', prerequisites=prerequisites)
        shutil.copy(product, folder/destination)
        prerequisites[-1].update(input_sha256=sha(source/f'{job}.inp'),
                                  generated_sha256=sha(product), destination=destination)
    env = {k: v for k, v in os.environ.items() if k not in CAPS and not k.startswith('CCX_')}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    if threads > 1:
        env['CCX_NPROC_EQUATION_SOLVER'] = str(threads)
    with (folder/'run.log').open('w') as log:
        try:
            code = subprocess.run([str(binary), deck], cwd=folder, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return dict(exit=None, timeout=True, solver_threads=None, prerequisites=prerequisites)
    found = re.findall(r'Using up to (\d+) cpu\(s\) for spooles|Using (\d+) cpu[s]? for spooles',
                       (folder/'run.log').read_text(errors='replace'))
    return dict(exit=code, timeout=False, prerequisites=prerequisites,
                solver_threads=sorted({int(a or b) for a, b in found}))


def errors(folder, reference, deck):
    """{(extension, index, label): (error, scale, passed)} plus structural errors."""
    out, problems = {}, {}
    for ext, module in (('dat', compare_fields), ('frd', compare_frd)):
        ref, new = reference/f'{deck}.{ext}', folder/f'{deck}.{ext}'
        if not ref.is_file():
            continue
        if not new.is_file():
            problems[ext] = 'missing output'
            continue
        try:
            rows, unassessed = module.compare(new, ref)
        except compare_frd.UnsupportedFRD as error:
            problems[ext] = str(error)
            continue
        except ValueError as error:
            problems[ext] = str(error)
            continue
        if unassessed:
            reasons = sorted({entry.get('reason', 'unsupported quantity') for entry in unassessed})
            problems[ext] = '; '.join(reasons)+' requires separate assessment'
        for i, r in enumerate(rows):
            label = r['quantity']+(' '+r['component'] if 'component' in r else '')
            out[ext, i, label] = r['maximum_absolute_error'], r['reference_scale'], r['passed']
    return out, problems


def same_text(a, b):
    strip = lambda p: [l for l in p.read_bytes().splitlines() if not l.lstrip().startswith(b'1U')]
    return strip(a) == strip(b)


def classify(mt, null):
    """mt, null: lists of (error, passed). Return label for one component."""
    if all(ok for _, ok in mt):
        return 'passes'
    worst, spread = max(e for e, _ in mt), max((e for e, _ in null), default=0.)
    if any(not ok for _, ok in null) and worst <= FACTOR*spread:
        return 'reproduced by serial reordering'
    return 'unexplained'


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('reference', type=Path, help='retained serial test-full-patched directory')
    p.add_argument('retained_mt', type=Path, help='retained MT test-full-patched directory')
    p.add_argument('output', type=Path)
    p.add_argument('--base', type=Path, required=True, help='unmodified serial rebuild')
    p.add_argument('--null', type=Path, nargs='+', required=True, help='reordered serial binaries')
    p.add_argument('--mt', type=Path, required=True)
    p.add_argument('--repeats', type=int, default=4)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--decks', nargs='+', required=True)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--timeout', type=float, default=120)
    a = p.parse_args()
    a.output.mkdir(parents=True)
    runs = {'base': (a.base, 1)}
    runs |= {f'null:{b.name}': (b, 1) for b in a.null}
    runs |= {f'mt:{i}': (a.mt, a.threads) for i in range(1, a.repeats+1)}
    tasks = [(r, d) for d in a.decks for r in runs]

    def work(task):
        name, deck = task
        binary, threads = runs[name]
        folder = a.output/name.replace(':', '-')/deck
        status = run(binary.resolve(), deck, a.reference, folder, threads, a.timeout)
        return task, status, *errors(folder, a.reference, deck), folder

    with ThreadPoolExecutor(a.jobs) as pool:
        done = {t: (s, e, q, f) for t, s, e, q, f in pool.map(work, tasks)}

    report = dict(scope=__doc__, factor=FACTOR, threads=a.threads,
                  binaries={n: sha(b) for n, (b, _) in runs.items() if n in ('base', 'mt:1') or n.startswith('null')},
                  decks=[])
    invalid = []
    for deck in a.decks:
        entry = dict(deck=deck, input_sha256=sha(a.reference/f'{deck}.inp'), runs={}, components=[])
        report['decks'].append(entry)
        for r in runs:
            status, _, problems, folder = done[r, deck]
            entry['runs'][r] = dict(status, problems=problems)
            if status['exit'] != 0 or (r.startswith('mt') and status['solver_threads'] not in ([a.threads], [])):
                invalid.append(f'{deck} {r}: {status}')
            if r == 'base':
                for ext in ('dat', 'frd'):
                    ref = a.reference/f'{deck}.{ext}'
                    if ref.is_file() and not same_text(ref, folder/f'{deck}.{ext}'):
                        invalid.append(f'{deck}.{ext}: serial rebuild does not reproduce retained output')
        kept, kept_problems = errors(a.retained_mt, a.reference, deck)
        mts = [kept]+[done[r, deck][1] for r in runs if r.startswith('mt')]
        nulls = [done[r, deck][1] for r in runs if r.startswith('null')]
        for key in sorted({k for m in mts for k in m}):
            mt = [(m[key][0], m[key][2]) for m in mts if key in m]
            null = [(n[key][0], n[key][2]) for n in nulls if key in n]
            label = classify(mt, null)
            if label != 'passes':
                entry['components'].append(dict(file=f'{deck}.{key[0]}', index=key[1], component=key[2],
                    scale=next(m[key][1] for m in mts if key in m), mt_errors=[e for e, _ in mt],
                    mt_failed=sum(not ok for _, ok in mt), null_errors=[e for e, _ in null],
                    null_failed=sum(not ok for _, ok in null), classification=label))
        # Structural differences (for example another refined mesh) have no component error.
        entry['retained_mt_problems'] = kept_problems
    everything = [c for d in report['decks'] for c in d['components']]
    report.update(invalid=invalid, flagged=len(everything),
                  reproduced=sum(c['classification'].startswith('repro') for c in everything),
                  unexplained=sum(c['classification'] == 'unexplained' for c in everything))
    (a.output/'report.json').write_text(json.dumps(report, indent=1, allow_nan=False)+'\n')
    print(json.dumps({k: report[k] for k in ('flagged', 'reproduced', 'unexplained', 'invalid')}, indent=1))
    for d in report['decks']:
        c = d['components']
        s = {r: v['problems'] for r, v in d['runs'].items() if v['problems']}
        worst = max((max(x['mt_errors'])/max(max(x['null_errors'], default=0), 1e-300) for x in c), default=0)
        print(f"{d['deck']:34s} flagged {len(c):3d} unexplained {sum(x['classification']=='unexplained' for x in c):3d}"
              f" worst MT/serial {worst:.3g}", s or '')
    raise SystemExit(2 if invalid else 1 if report['unexplained'] else 0)


if __name__ == '__main__':
    main()
