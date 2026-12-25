"""Controls assessment must report failures instead of exiting zero silently."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT/'verify/issue029/modalstress'
spec = importlib.util.spec_from_file_location('modal_controls', HERE/'run_controls.py')
controls = importlib.util.module_from_spec(spec); spec.loader.exec_module(controls)


def frd(values=(1.,), ids=(7,), modal=False, time=1., kind='DISP'):
    line = list(' '*75)
    line[:7] = '  100CL'
    line[12:24] = f'{time:12.5E}'
    line[24:36] = f'{len(ids):12d}'
    line[54:58] = f'{2 if modal else 0:4d}'
    line[74] = '1'
    text = '    1PSTEP                         1           1           1\n'
    if modal:
        text += ('    1PGM          1.0000000000E+00\n'
                 '    1PGK          1.0000000000E+00\n'
                 '    1PHID                         1\n'
                 '    1PMODE                         1\n')
    text += ''.join(line)+f'\n -4  {kind:<12}1    1\n'
    text += ' -5  D1             1    1    0    0\n'
    for node in ids:
        text += (f' -1{node:10d}' if node == ids[0] else ' -2          ')
        text += ''.join(f'{v:12.5E}' for v in values)+'\n'
    return text+' -3\n'


def stress_frd(values=(1.,), modal=False):
    """Stress output the strict FRD gate can actually assess (modal flag optional)."""
    line = list(' '*75)
    line[:7] = '  100CL'
    line[12:24] = f'{1.0:12.5E}'
    line[24:36] = f'{1:12d}'
    line[54:58] = f'{2 if modal else 0:4d}'
    line[74] = '1'
    text = '    1PSTEP                         1           1           1\n'
    if modal:
        text += ('    1PGM          1.0000000000E+00\n'
                 '    1PGK          1.0000000000E+00\n'
                 '    1PHID                         1\n'
                 '    1PMODE                         1\n')
    text += ''.join(line)+'\n -4  STRESS       1    1\n'
    text += ' -5  S11            1    1    0    0\n'
    for v in values:
        text += f' -1{7:10d}' + f'{v:12.5E}\n'
    return text+' -3\n'


def write_run(directory, name, modal=False, log='ok\n', frd_text=None):
    directory.mkdir(parents=True, exist_ok=True)
    (directory/'out.log').write_text(log)
    (directory/f'{name}.frd').write_text(frd_text if frd_text is not None else frd(modal=modal))
    (directory/f'{name}.dat').write_bytes(b'1\n')


def frd_summary_frd(passed=True):
    return dict(assessed_components=23, failed_components=0 if passed else 2,
                file_errors=0, unassessed_quantities=30, supported_components_match=passed)


def frd_summary_modal(passed=True):
    return dict(modal_files=1, assessed_checks=110, assessed_eigenvector_modes=8,
                failed_checks=0 if passed else 1, file_errors=[] if passed else ['x.frd'],
                unassessed_modes=2, supported_modal_subset_matches=passed)


def good_exact_entry():
    entry = dict(exits=dict(reference=0, default=0, optin=0, optin_fd=0, zero_flag=0,
                            mt4=0, mt4_repeat=0, plastic_optin=201, plastic_default=0),
                 default_vs_reference=dict(identical=True, frd=True, dat=True),
                 optin_fd_vs_reference=dict(identical=True, frd=True, dat=True),
                 zero_flag_vs_reference=dict(identical=True, frd=True, dat=True),
                 plastic_fails_closed=True)
    for rep in ('mt4', 'mt4_repeat'):
        entry[f'strict_compare_frd_{rep}'] = dict(exit=0, summary=frd_summary_frd())
        entry[f'strict_compare_modal_{rep}'] = dict(exit=0, summary=frd_summary_modal())
    return entry


def good_report():
    decks = {name: dict(exits=dict(reference=0, default=0, optin=0),
                        default_vs_reference=dict(identical=True),
                        optin_vs_reference=dict(identical=True)) for name in controls.SMALL}
    decks['plate2dpeeq'] = dict(missing='deck not in this target test directory')
    decks[controls.MANDATORY] = good_exact_entry()
    return dict(decks=decks)


def assess(report):
    return controls.assess_report(report)


class AssessReportTests(unittest.TestCase):
    def test_good_complete_report_passes(self):
        passed, reasons = assess(good_report())
        self.assertTrue(passed)
        self.assertEqual(reasons, [])

    def test_unassessed_quantities_do_not_fail_or_qualify(self):
        report = good_report()
        entry = report['decks'][controls.MANDATORY]
        entry['strict_compare_frd_mt4']['summary']['unassessed_quantities'] = 5
        entry['strict_compare_modal_mt4']['summary']['unassessed_modes'] = 3
        self.assertEqual(assess(report), (True, []))

    def test_native_crash_and_timeout_fail(self):
        for bad in (1, 'timeout'):
            report = good_report()
            report['decks'][controls.MANDATORY]['exits']['default'] = bad
            passed, reasons = assess(report)
            self.assertFalse(passed)
            self.assertTrue(any('exit default' in r for r in reasons), reasons)

    def test_unexpected_plastic_exit_fails(self):
        report = good_report()
        report['decks'][controls.MANDATORY]['exits']['plastic_optin'] = 0
        passed, reasons = assess(report)
        self.assertFalse(passed)
        self.assertTrue(any('plastic_optin' in r for r in reasons), reasons)

    def test_plastic_not_failing_closed_fails(self):
        report = good_report()
        report['decks'][controls.MANDATORY]['plastic_fails_closed'] = False
        passed, reasons = assess(report)
        self.assertFalse(passed)
        self.assertTrue(any('plastic_fails_closed' in r for r in reasons), reasons)

    def test_missing_or_false_identity_check_fails(self):
        for mutation in ('absent', 'false', 'error'):
            report = good_report()
            entry = report['decks'][controls.MANDATORY]
            if mutation == 'absent':
                del entry['zero_flag_vs_reference']
            elif mutation == 'false':
                entry['zero_flag_vs_reference'] = dict(identical=False, frd=False, dat=True)
            else:
                entry['zero_flag_vs_reference'] = dict(identical=False, error='missing file')
            passed, reasons = assess(report)
            self.assertFalse(passed, mutation)
            self.assertTrue(any('zero_flag_vs_reference' in r for r in reasons), reasons)

    def test_failed_or_empty_comparator_fails(self):
        cases = (
            ('exit', lambda e: e['strict_compare_frd_mt4'].__setitem__('exit', 1)),
            ('subset', lambda e: e['strict_compare_modal_mt4']['summary'].__setitem__(
                'supported_modal_subset_matches', False)),
            ('failed_components', lambda e: e['strict_compare_frd_mt4']['summary'].__setitem__(
                'failed_components', 3)),
            ('file_errors_frd', lambda e: e['strict_compare_frd_mt4']['summary'].__setitem__(
                'file_errors', 1)),
            ('file_errors_modal', lambda e: e['strict_compare_modal_mt4']['summary'].__setitem__(
                'file_errors', ['a.frd'])),
            ('empty_frd', lambda e: e['strict_compare_frd_mt4']['summary'].__setitem__(
                'assessed_components', 0)),
            ('empty_modal', lambda e: e['strict_compare_modal_mt4']['summary'].__setitem__(
                'assessed_checks', 0)),
            ('not_run', lambda e: e.__setitem__('strict_compare_modal_mt4',
                                                'NOT RUN: native exit nonzero (counts as failure)')),
        )
        for label, mutate in cases:
            report = good_report()
            mutate(report['decks'][controls.MANDATORY])
            passed, reasons = assess(report)
            self.assertFalse(passed, label)
            self.assertTrue(any('mt4' in r for r in reasons), (label, reasons))

    def test_both_repeats_required(self):
        report = good_report()
        report['decks'][controls.MANDATORY]['strict_compare_frd_mt4_repeat'] = dict(
            exit=0, summary=frd_summary_frd(passed=False))
        passed, reasons = assess(report)
        self.assertFalse(passed)
        self.assertTrue(any('mt4_repeat' in r for r in reasons), reasons)

    def test_absent_mandatory_deck_never_qualifies(self):
        report = good_report()
        report['decks'][controls.MANDATORY] = dict(missing='deck not in this target test directory')
        passed, reasons = assess(report)
        self.assertFalse(passed)
        self.assertTrue(any('sens_modalstress' in r for r in reasons), reasons)
        report = good_report()
        del report['decks'][controls.MANDATORY]
        self.assertFalse(assess(report)[0])

    def test_absent_optional_deck_is_a_skip_not_a_pass_or_failure(self):
        report = good_report()
        report['decks']['plate2dpeeq'] = dict(missing='deck not in this target test directory')
        self.assertEqual(assess(report), (True, []))
        report['decks']['opt3']['exits']['optin'] = 'timeout'
        self.assertFalse(assess(report)[0])

    def test_aborted_deck_fails_with_reason(self):
        report = good_report()
        report['decks']['opt3'] = dict(exits=dict(reference=0, default=0, optin=0),
                                       error='ValueError: could not build plastic negative control')
        passed, reasons = assess(report)
        self.assertFalse(passed)
        self.assertTrue(any('opt3' in r and 'aborted' in r for r in reasons), reasons)

    def test_malformed_report_fails(self):
        self.assertFalse(assess({})[0])
        self.assertFalse(assess(dict(decks=None))[0])

    def test_malformed_entries_and_summaries_fail_without_raising(self):
        for value in (None, 1, [1], 'bad'):
            for field in ('entry', 'exits', 'summary'):
                report = good_report(); e = report['decks'][controls.MANDATORY]
                if field == 'entry': report['decks'][controls.MANDATORY] = value
                elif field == 'exits': e['exits'] = value
                else: e['strict_compare_frd_mt4']['summary'] = value
                with self.subTest(value=value, field=field):
                    self.assertFalse(assess(report)[0])

    def test_missing_or_invalid_required_counts_fail(self):
        for tool, field in (('frd','assessed_components'),('frd','failed_components'),
                ('frd','file_errors'),('frd','unassessed_quantities'),
                ('modal','modal_files'),('modal','assessed_checks'),
                ('modal','assessed_eigenvector_modes'),('modal','failed_checks'),
                ('modal','file_errors'),('modal','unassessed_modes')):
            for value in ('missing', None, True, -1, '0'):
                report = good_report()
                summary = report['decks'][controls.MANDATORY][f'strict_compare_{tool}_mt4']['summary']
                if value == 'missing': summary.pop(field)
                else: summary[field] = value
                with self.subTest(tool=tool, field=field, value=value):
                    self.assertFalse(assess(report)[0])

    def test_no_modal_eigenvectors_cannot_pass_on_metadata_checks(self):
        report = good_report()
        report['decks'][controls.MANDATORY]['strict_compare_modal_mt4']['summary']['assessed_eigenvector_modes'] = 0
        self.assertFalse(assess(report)[0])

    def test_boolean_and_float_native_or_comparator_exits_are_invalid(self):
        for code in (False, 0.0):
            for field in ('native', 'comparator'):
                report = good_report(); e = report['decks'][controls.MANDATORY]
                if field == 'native': e['exits']['default'] = code
                else: e['strict_compare_frd_mt4']['exit'] = code
                with self.subTest(code=code, field=field):
                    self.assertFalse(assess(report)[0])

    def test_silent_omission_or_abort_cannot_qualify(self):
        report = good_report(); del report['decks']['opt3']
        self.assertFalse(assess(report)[0])
        report = good_report(); report['aborted'] = {'error': 'interrupted'}
        self.assertFalse(assess(report)[0])


class IdenticalTests(unittest.TestCase):
    def run_identical(self, a_text, b_text, a_dat=b'1\n', b_dat=b'1\n'):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'a', Path(d)/'b'
            for root, text, dat in ((a, a_text, a_dat), (b, b_text, b_dat)):
                (root).mkdir(); (root/'d.frd').write_text(text); (root/'d.dat').write_bytes(dat)
            return controls.identical(a, b, 'd')

    def test_matching_outputs_are_identical(self):
        self.assertTrue(self.run_identical(frd(), frd())['identical'])

    def test_value_difference_is_not_identical(self):
        result = self.run_identical(frd((1.,)), frd((2.,)))
        self.assertFalse(result['identical'])
        self.assertTrue(result['frd'] is False)

    def test_missing_files_fail_explicitly(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'a', Path(d)/'b'
            a.mkdir(); b.mkdir()
            (a/'d.frd').write_text(frd()); (b/'d.frd').write_text(frd())
            result = controls.identical(a, b, 'd')  # both .dat missing
            self.assertFalse(result['identical'])
            self.assertIn('error', result)

    def test_unreadable_frd_fails_explicitly(self):
        result = self.run_identical('garbage', frd())
        self.assertFalse(result['identical'])
        self.assertIn('error', result)

    def test_mesh_only_outputs_are_not_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'a', Path(d)/'b'
            mesh_only = ('    2C 1\n                         1\n    3C 1\n'
                         '    1 node, 0 constraints\n -1         1         0         0         0\n -3\n')
            for root, text in ((a, frd()), (b, mesh_only)):
                root.mkdir(); (root/'d.frd').write_text(text); (root/'d.dat').write_bytes(b'')
            result = controls.identical(a, b, 'd')
            self.assertFalse(result['identical'])
            self.assertIn('empty or mesh-only', result.get('error', ''))

    def test_both_mesh_only_outputs_are_not_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = Path(d)/'a', Path(d)/'b'
            mesh_only = ('    2C 1\n                         1\n    3C 1\n'
                         '    1 node, 0 constraints\n -1         1         0         0         0\n -3\n')
            for root in (a, b):
                root.mkdir(); (root/'d.frd').write_text(mesh_only); (root/'d.dat').write_bytes(b'')
            result = controls.identical(a, b, 'd')
            self.assertFalse(result['identical'])
            self.assertIn('empty or mesh-only', result.get('error', ''))

    def test_identical_nonempty_outputs_still_pass(self):
        self.assertTrue(self.run_identical(frd(), frd())['identical'])

    def test_field_quantity_and_component_labels_are_part_of_identity(self):
        self.assertFalse(self.run_identical(frd(), frd(kind='TEMP'))['identical'])
        self.assertFalse(self.run_identical(frd(), frd().replace(' -5  D1', ' -5  T1'))['identical'])

    def test_broadcastable_different_shapes_do_not_match(self):
        fields = [SimpleNamespace(header=(),quantity='DISP',descriptors=(),components=(),
                  ids=(1,2),modal=False,values=np.zeros(shape)) for shape in ((2,1),(2,2))]
        with patch.object(controls,'read_frd',side_effect=[((),[fields[0]]),((),[fields[1]])]):
            with tempfile.TemporaryDirectory() as d:
                a,b = Path(d)/'a',Path(d)/'b'; a.mkdir(); b.mkdir()
                (a/'x.dat').write_bytes(b''); (b/'x.dat').write_bytes(b'')
                self.assertFalse(controls.identical(a,b,'x')['identical'])


class FakeNative:
    """Minimal stand-in for the real binaries: scripted exits and outputs."""

    def __init__(self, exits=None, modal_outcome=0):
        self.exits = exits or {}
        self.modal_outcome = modal_outcome

    def __call__(self, binary, name):
        code = self.exits.get(name, 0)
        return code


def build_tree(root, decks, mandatory=True):
    test = root/'test'; test.mkdir()
    for name in decks:
        text = '*DECOMMENT\n*DENSITY\n1.\n'
        if name == controls.MANDATORY:
            text = '*DECOMMENT\n*MODAL\n*PLASTIC-DUMMY\n*DENSITY\n1.\n'
        (test/f'{name}.inp').write_text(text)
    return test


class EntryClassTests(unittest.TestCase):
    """Entry-point behavior with fake binaries via monkeypatched run()."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.addCleanup(self.tmp.cleanup)
        self.calls = []

    def fake_run(self, exits_by_mode=None, crash=None, plastic_log=None):
        def fake(binary, deck_text, name, directory, threads=1, extra=None, resources=None):
            plastic = '*PLASTIC\n1.e12,0.\n*DENSITY' in deck_text
            mode = ('plastic_default' if Path(directory).name.endswith('plastic_default')
                    else 'plastic_optin' if plastic else 'ordinary')
            log = (plastic_log or '*ERROR in stress_sen_dv: outside the supported domain\n') \
                if plastic else 'ok\n'
            write_run(directory, name, modal=name == controls.MANDATORY, log=log,
                      frd_text=stress_frd(modal=name == controls.MANDATORY)
                      if name == controls.MANDATORY else None)
            self.calls.append((Path(binary).name, name, threads))
            if crash and crash(name):
                return 1
            return (exits_by_mode or {}).get(mode, 201 if mode == 'plastic_optin' else 0)
        return fake

    def run_main(self, decks, fake, expect_code=None, compare=None):
        test = build_tree(self.root, decks)
        out = self.root/'out'
        saved_run, saved_sub = controls.run, controls.subprocess.run
        controls.run = fake
        if compare is not None:
            summary_frd, summary_modal, exit_frd, exit_modal = compare
            def fake_sub(cmd, **kwargs):
                tool = Path(cmd[1]).stem
                class Result:
                    returncode = exit_frd if tool == 'compare_frd' else exit_modal
                    stdout = json.dumps(summary_frd if tool == 'compare_frd' else summary_modal)
                return Result()
            controls.subprocess.run = fake_sub
        argv = sys.argv
        sys.argv = ['run_controls.py', str(self.root/'candidate'), str(self.root/'production'),
                    str(test), str(out)]
        try:
            code = controls.main()
        finally:
            controls.run, controls.subprocess.run = saved_run, saved_sub
            sys.argv = argv
        receipt = json.loads((out/'controls.json').read_text())
        self.assertEqual(code, expect_code if expect_code is not None else code)
        self.assertEqual(receipt['controls_passed'], code == 0)
        return receipt

    GOOD = (frd_summary_frd(), frd_summary_modal(), 0, 0)

    def test_good_run_exits_zero(self):
        decks = controls.SMALL+[controls.MANDATORY]
        receipt = self.run_main(decks, self.fake_run(), expect_code=0, compare=self.GOOD)
        self.assertTrue(receipt['decks'][controls.MANDATORY]['plastic_fails_closed'])

    def test_native_crash_exits_nonzero_and_persists_receipt(self):
        decks = controls.SMALL+[controls.MANDATORY]
        receipt = self.run_main(decks, self.fake_run(crash=lambda n: n == 'sens_modalstress'),
                                expect_code=1)
        entry = receipt['decks'][controls.MANDATORY]
        self.assertIn('NOT RUN', entry.get('comparison', ''))
        self.assertFalse(receipt['controls_passed'])
        self.assertTrue(receipt['failure_reasons'])

    def test_plastic_expected_rejection(self):
        decks = controls.SMALL+[controls.MANDATORY]
        log = '*ERROR in stress_sen_dv: outside the supported domain\n'
        receipt = self.run_main(decks, self.fake_run(plastic_log=log),
                                expect_code=0, compare=self.GOOD)
        self.assertTrue(receipt['decks'][controls.MANDATORY]['plastic_fails_closed'])

    def test_plastic_wrong_exit_fails(self):
        decks = controls.SMALL+[controls.MANDATORY]
        log = '*ERROR in stress_sen_dv: outside the supported domain\n'
        receipt = self.run_main(
            decks, self.fake_run(exits_by_mode={'plastic_optin': 0}, plastic_log=log),
            expect_code=1, compare=self.GOOD)
        self.assertTrue(any('plastic_optin' in r for r in receipt['failure_reasons']))

    def test_absent_mandatory_deck_exits_nonzero(self):
        receipt = self.run_main(list(controls.SMALL), self.fake_run(), expect_code=1)
        self.assertEqual(receipt['decks'][controls.MANDATORY],
                         dict(missing='deck not in this target test directory'))
        self.assertTrue(any('sens_modalstress' in r for r in receipt['failure_reasons']))

    def test_absent_optional_deck_is_skip(self):
        decks = [n for n in controls.SMALL if n != 'plate2dpeeq']+[controls.MANDATORY]
        receipt = self.run_main(decks, self.fake_run(), expect_code=0, compare=self.GOOD)
        self.assertEqual(receipt['decks']['plate2dpeeq'],
                         dict(missing='deck not in this target test directory'))

    def test_exception_keeps_partial_receipt_marked_failed(self):
        decks = controls.SMALL+[controls.MANDATORY]
        def boom(binary, deck_text, name, directory, **kwargs):
            if name == 'opt3':
                raise ValueError('could not build plastic negative control')
            directory.mkdir(parents=True, exist_ok=True)
            (directory/'out.log').write_text('ok\n')
            (directory/f'{name}.frd').write_text(frd())
            (directory/f'{name}.dat').write_bytes(b'1\n')
            return 0
        receipt = self.run_main(decks, boom, expect_code=1)
        self.assertIn('error', receipt['decks']['opt3'])
        self.assertIn('aborted', receipt)

    def test_cli_returns_nonzero_on_failure(self):
        decks = [controls.MANDATORY]
        test = build_tree(self.root, decks)
        out = self.root/'cli-out'
        script = (
            'import importlib.util, sys\n'
            f'spec = importlib.util.spec_from_file_location("c", r"{HERE}/run_controls.py")\n'
            'c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)\n'
            'def fake(binary, deck_text, name, directory, threads=1, extra=None, resources=None):\n'
            '    directory.mkdir(parents=True, exist_ok=True)\n'
            '    (directory/"out.log").write_text("ok\\n")\n'
            f'    (directory/"x.frd").write_text({frd()!r})\n'
            '    (directory/"x.dat").write_bytes(b"1\\n")\n'
            '    return 0 if "PLASTIC" in deck_text else 1\n'
            'c.run = fake\n'
            f'sys.argv = ["run_controls", r"{self.root}/candidate", r"{self.root}/production", r"{test}", r"{out}"]\n'
            'sys.exit(c.main())\n')
        result = subprocess.run([sys.executable, '-c', script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 1)
        receipt = json.loads((out/'controls.json').read_text())
        self.assertFalse(receipt['controls_passed'])

    def test_malformed_comparator_json_preserves_failed_receipt(self):
        receipt = self.run_main(controls.SMALL+[controls.MANDATORY], self.fake_run(),
                                expect_code=1, compare=([1], frd_summary_modal(), 0, 0))
        self.assertTrue(any('summary' in r for r in receipt['failure_reasons']))

    def test_interrupt_preserves_failed_receipt(self):
        def interrupt(*args, **kwargs): raise KeyboardInterrupt()
        receipt = self.run_main(controls.SMALL+[controls.MANDATORY], interrupt, expect_code=1)
        self.assertIn('KeyboardInterrupt', receipt['aborted']['error'])


if __name__ == '__main__':
    unittest.main()
