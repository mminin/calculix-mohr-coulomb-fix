#!/usr/bin/env python3
"""Small native controls for the private MODALSTRESS exact-derivative candidate.

Per deck (original inputs): production MT binary at 1 thread (reference),
candidate default, candidate opt-in (MODALSTRESS_EXACT_DGDU=1). Non-MODALSTRESS
decks must be identical (all parsed FRD frames and .dat bytes) in every mode.
sens_modalstress: default and opt-in+MODALSTRESS_DIAG_FD must equal the
reference; opt-in serial vs two four-thread runs go through the unchanged
strict compare_frd.py / compare_modal.py gates. A plastic-material copy must
fail closed under opt-in. assess_report() derives the controls_passed boolean
and actionable reasons; main() exits nonzero unless every present deck passes.
Missing sens_modalstress never qualifies an empty run. Target-specific absent
SMALL decks (for example plate2dpeeq on master) stay explicit skips, not
fabricated passes. Writes a receipt even when runs fail.
Usage: run_controls.py CANDIDATE PRODUCTION_MT TEST_DIRECTORY NEW_OUTPUT_DIR
"""
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from compare_frd import read_frd  # noqa: E402

SMALL = ['sens_freq_orien', 'beam_sens_stress_coord1', 'beam_sens_ps13', 'plate2dpeeq',
         'sensitivity_V', 'opt3']
MANDATORY = 'sens_modalstress'
ORDINARY_EXITS = dict(reference=0, default=0, optin=0)
EXACT_EXITS = dict(ORDINARY_EXITS, optin_fd=0, zero_flag=0, mt4=0, mt4_repeat=0,
                   plastic_optin=201, plastic_default=0)
IDENTITY_FIELDS = ('default_vs_reference', 'optin_fd_vs_reference', 'zero_flag_vs_reference')
COMPARATORS = ('compare_frd', 'compare_modal')
REPEATS = ('mt4', 'mt4_repeat')


def stage_includes(text, source, directory, seen=None):
    """Copy only named input dependencies, confined to the test directory."""
    seen = set() if seen is None else seen
    for line in text.splitlines():
        match = re.match(r'\s*\*INCLUDE\s*,\s*INPUT\s*=\s*(.*?)\s*$', line, re.I)
        if not match:
            continue
        relative = Path(match[1].strip('"\''))
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('include escapes the staged test directory')
        path = (source/relative).resolve()
        if not path.is_relative_to(source.resolve()) or not path.is_file():
            raise ValueError('missing or unsafe input dependency')
        if relative in seen:
            continue
        seen.add(relative)
        dest = directory/relative; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        stage_includes(path.read_text(), source, directory, seen)


def run(binary, deck_text, name, directory, threads=1, extra=None, resources=None):
    directory.mkdir(parents=True)
    (directory/f'{name}.inp').write_text(deck_text)
    if resources is not None:
        stage_includes(deck_text, resources, directory)
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(('CCX_', 'MODALSTRESS_'))}
    env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               CCX_NPROC_EQUATION_SOLVER=str(threads), NUMBER_OF_CPUS=str(threads), **(extra or {}))
    try:
        with (directory/'out.log').open('w') as log:
            code = subprocess.run([str(binary), name], cwd=directory, env=env, stdout=log,
                                  stderr=subprocess.STDOUT, timeout=300).returncode
    except subprocess.TimeoutExpired:
        code = 'timeout'
    return code


def identical(a, b, name):
    try:
        ma, fa = read_frd(a/f'{name}.frd')
        mb, fb = read_frd(b/f'{name}.frd')
        # Two empty or mesh-only FRD outputs are not evidence of agreement.
        if not fa or not fb:
            return dict(identical=False, error='empty or mesh-only FRD output')
        frd = ma == mb and len(fa) == len(fb) and all(
            (x.header, x.quantity, x.descriptors, x.components, x.ids, x.modal) ==
            (y.header, y.quantity, y.descriptors, y.components, y.ids, y.modal)
            and bool(x.ids) and bool(y.ids) and x.values.shape == y.values.shape
            and (x.values == y.values).all()
            for x, y in zip(fa, fb))
    except (ValueError, OSError) as error:
        return dict(identical=False, error=str(error))
    try:
        dat = (a/f'{name}.dat').read_bytes() == (b/f'{name}.dat').read_bytes()
    except OSError as error:
        return dict(identical=False, frd=bool(frd), error=str(error))
    return dict(identical=bool(frd and dat), frd=bool(frd), dat=dat)


def assess_report(report):
    """Require complete, well-typed evidence for the supported control subset."""
    if not isinstance(report, dict) or not isinstance(report.get('decks'), dict):
        return False, ['decks is missing or malformed']
    decks = report['decks']; reasons = []
    if 'aborted' in report:
        reasons.append('control run aborted: ' + str(report['aborted']))
    expected_decks = SMALL + [MANDATORY]
    for name in decks:
        if name not in expected_decks:
            reasons.append(f'unexpected deck {name!r}')
    for name in expected_decks:
        where = f'{name}: '
        entry = decks.get(name)
        if not isinstance(entry, dict):
            reasons.append(where + 'entry is missing or malformed')
            continue
        if 'missing' in entry:
            if name == MANDATORY:
                reasons.append(where + f'mandatory deck missing: {entry["missing"]}')
            # Optional absence must be explicitly recorded, not silently omitted.
            continue
        if 'error' in entry:
            reasons.append(where + f'run aborted: {entry["error"]}')
            continue
        expected = EXACT_EXITS if name == MANDATORY else ORDINARY_EXITS
        exits = entry.get('exits')
        if not isinstance(exits, dict):
            reasons.append(where + 'exits is missing or malformed')
            exits = {}
        for key, want in expected.items():
            got = exits.get(key)
            if type(got) is not int or got != want:
                reasons.append(where + f'exit {key} is {got!r}, expected {want}')
        identity_fields = IDENTITY_FIELDS if name == MANDATORY else (
            'default_vs_reference', 'optin_vs_reference')
        for field in identity_fields:
            result = entry.get(field)
            if not isinstance(result, dict) or result.get('identical') is not True:
                reasons.append(where + f'{field} is missing or not identical')
        if name != MANDATORY:
            continue
        if entry.get('plastic_fails_closed') is not True:
            reasons.append(where + 'plastic_fails_closed is not true')
        for repeat in REPEATS:
            for tool in COMPARATORS:
                key = f'strict_{tool}_{repeat}'
                result = entry.get(key)
                if not isinstance(result, dict):
                    reasons.append(where + f'{key} is missing or was not run')
                    continue
                code = result.get('exit')
                if type(code) is not int or code != 0:
                    reasons.append(where + f'{key} exit is {code!r}')
                summary = result.get('summary')
                if not isinstance(summary, dict):
                    reasons.append(where + f'{key} summary is missing or malformed')
                    continue
                is_frd = tool == 'compare_frd'
                matched = 'supported_components_match' if is_frd else 'supported_modal_subset_matches'
                if summary.get(matched) is not True:
                    reasons.append(where + f'{key} supported subset does not match')
                positive = ('assessed_components',) if is_frd else (
                    'modal_files', 'assessed_checks', 'assessed_eigenvector_modes')
                nonnegative = ('unassessed_quantities',) if is_frd else ('unassessed_modes',)
                for field in positive + nonnegative:
                    count = summary.get(field)
                    minimum = 1 if field in positive else 0
                    if type(count) is not int or count < minimum:
                        reasons.append(where + f'{key} missing or invalid {field}: {count!r}')
                failed = 'failed_components' if is_frd else 'failed_checks'
                if type(summary.get(failed)) is not int or summary[failed] != 0:
                    reasons.append(where + f'{key} missing or nonzero {failed}')
                errors = summary.get('file_errors')
                if (is_frd and (type(errors) is not int or errors != 0)) or (
                        not is_frd and (not isinstance(errors, list) or errors)):
                    reasons.append(where + f'{key} missing, malformed or nonempty file errors')
    return not reasons, reasons


def main():
    cand, prod, test, out = (Path(x).resolve() for x in sys.argv[1:5])
    out.mkdir()
    report = dict(scope=__doc__, candidate=str(cand), production=str(prod), decks={})
    opt = dict(MODALSTRESS_EXACT_DGDU='1')
    try:
        for name in SMALL+[MANDATORY]:
            if not (test/f'{name}.inp').is_file():
                report['decks'][name] = dict(missing='deck not in this target test directory')
                continue
            text = (test/f'{name}.inp').read_text()
            d = out/name
            def invoke(binary, text, name, directory, **kwargs):
                return run(binary, text, name, directory, resources=test, **kwargs)
            entry = report['decks'][name] = dict(
                exits=dict(reference=invoke(prod, text, name, d/'reference'),
                           default=invoke(cand, text, name, d/'default'),
                           optin=invoke(cand, text, name, d/'optin', extra=opt)))
            if any(code != 0 for code in entry['exits'].values()):
                entry['comparison'] = 'NOT RUN: native exit nonzero (counts as failure)'
                continue
            entry['default_vs_reference'] = identical(d/'default', d/'reference', name)
            if name != MANDATORY:
                entry['optin_vs_reference'] = identical(d/'optin', d/'reference', name)
                continue
            entry['exits']['optin_fd'] = invoke(cand, text, name, d/'optin_fd',
                                             extra=dict(opt, MODALSTRESS_DIAG_FD='1'))
            entry['optin_fd_vs_reference'] = identical(d/'optin_fd', d/'reference', name)
            entry['exits']['zero_flag'] = invoke(cand, text, name, d/'zero_flag',
                                                extra=dict(MODALSTRESS_EXACT_DGDU='0'))
            entry['zero_flag_vs_reference'] = identical(d/'zero_flag', d/'reference', name)
            for rep in REPEATS:
                entry['exits'][rep] = invoke(cand, text, name, d/rep, threads=4, extra=opt)
                if entry['exits'][rep] != 0 or entry['exits']['optin'] != 0:
                    entry[f'strict_{rep}'] = 'NOT RUN: native exit nonzero (counts as failure)'
                    continue
                for tool in COMPARATORS:
                    r = subprocess.run([sys.executable, str(HERE.parent/f'{tool}.py'), str(d/rep),
                                        str(d/'optin'), str(out/f'strict-{tool}-{rep}.json')],
                                       capture_output=True, text=True)
                    try:
                        summary = json.loads(r.stdout)
                    except json.JSONDecodeError:
                        summary = dict(unparseable_stdout=r.stdout[:400])
                    entry[f'strict_{tool}_{rep}'] = dict(exit=r.returncode, summary=summary)
            plastic = text.replace('*DENSITY', '*PLASTIC\n1.e12,0.\n*DENSITY', 1)
            if plastic == text:
                raise ValueError('could not build plastic negative control')
            entry['exits']['plastic_optin'] = invoke(cand, plastic, name, d/'plastic_optin', extra=opt)
            log = (d/'plastic_optin'/'out.log').read_text()
            entry['plastic_fails_closed'] = (entry['exits']['plastic_optin'] != 0
                                             and '*ERROR in stress_sen_dv' in log and 'outside the supported' in log)
            entry['exits']['plastic_default'] = invoke(cand, plastic, name, d/'plastic_default')
    except BaseException as error:
        report['decks'].setdefault(name, {})['error'] = f'{type(error).__name__}: {error}'
        report['aborted'] = dict(deck=name, error=f'{type(error).__name__}: {error}')
    finally:
        passed, reasons = assess_report(report)
        report['controls_passed'] = passed
        report['failure_reasons'] = reasons
        (out/'controls.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(dict(controls_passed=passed, failure_reasons=reasons,
                          decks=report['decks']), indent=1))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())
