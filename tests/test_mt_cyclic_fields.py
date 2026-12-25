"""Cyclic certificates retain tensors, metadata and valid same-deck controls."""
from pathlib import Path
import sys
import tempfile
import unittest
import json
import subprocess

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue029'))
import assess_cyclic as cyclic
from test_mt_modal_fields import frame


class CyclicTests(unittest.TestCase):
    def text(self, tensor=None, mag=10., gk=100., hid=2):
        tensor = tensor or [10., 0., 0., 0., 0., 0.]
        return frame(1, gk, 'MSTRESS', list(cyclic.TENSOR), [tensor+[mag]]*3, hid=hid)

    def assess(self, actual, reference, controls=()):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i, text in enumerate((actual, reference, *controls)):
                p = Path(folder)/f'{i}.frd'
                p.write_text(text)
                paths.append(p)
            return cyclic.assess(paths[0], paths[1], paths[2:])

    def test_identical_fields_and_metadata_pass(self):
        rows = self.assess(self.text(), self.text())
        self.assertEqual(len(rows), 10)
        self.assertEqual({r['verdict'] for r in rows}, {'strict'})

    def test_phase_sign_is_not_silently_waived(self):
        flipped = self.text(tensor=[-10., 0., 0., 0., 0., 0.])
        rows = self.assess(flipped, self.text())
        self.assertEqual([r['component'] for r in rows if r['verdict'] == 'BLOCKS'], ['SXX'])
        rows = self.assess(flipped, self.text(), [flipped])
        self.assertEqual([r['component'] for r in rows if r['verdict'] == 'serial reordering'], ['SXX'])

    def test_equal_mag_does_not_hide_wrong_tensor(self):
        rotated = self.text(tensor=[0., 10., 0., 0., 0., 0.])
        rows = self.assess(rotated, self.text())
        self.assertEqual({r['component'] for r in rows if r['verdict'] == 'BLOCKS'}, {'SXX', 'SYY'})

    def test_inconsistent_mag_rejected_even_in_control(self):
        for a, b, controls in ((self.text(mag=9.), self.text(), []),
                               (self.text(), self.text(), [self.text(mag=9.)])):
            with self.assertRaisesRegex(ValueError, 'inconsistent'):
                self.assess(a, b, controls)

    def test_rounded_off_diagonal_tensor_is_consistent(self):
        tensor = [1.23457, 2.34568, 3.45679, .345678, .456789, .567891]
        a = np.array([[tensor[0], tensor[3], tensor[5]],
                      [tensor[3], tensor[1], tensor[4]],
                      [tensor[5], tensor[4], tensor[2]]])
        mag = float(f'{max(abs(np.linalg.eigvalsh(a))):.5e}')
        self.assertTrue(all(r['verdict'] == 'strict' for r in
            self.assess(self.text(tensor=tensor, mag=mag), self.text(tensor=tensor, mag=mag))))

    def test_eigenvalue_change_requires_evidence(self):
        changed = self.text(gk=100.01)
        self.assertTrue(any(r['verdict'] == 'BLOCKS' for r in self.assess(changed, self.text())))
        self.assertFalse(any(r['verdict'] == 'BLOCKS' for r in self.assess(changed, self.text(), [changed])))

    def test_noncyclic_or_changed_identity_cannot_supply_evidence(self):
        for text in (self.text(hid=-1), self.text(hid=3)):
            with self.assertRaises(ValueError):
                self.assess(text, self.text())

    def test_sensitivity_is_compared_without_phase_fitting(self):
        def sens(value):
            return frame(1, 100., 'SENFREQ', ['DFDN', 'DFDNFIL'], [[value, 0.]]*3, hid=1)
        rows = self.assess(sens(1.001), sens(1.))
        self.assertEqual([r['component'] for r in rows if r['verdict'] == 'BLOCKS'], ['DFDN'])
        self.assertFalse(any(r['verdict'] == 'BLOCKS' for r in self.assess(sens(1.001), sens(1.), [sens(1.0005)])))

    def test_one_last_printed_digit_is_the_only_digit_exception(self):
        def sens(value):
            return frame(1, 100., 'SENFREQ', ['DFDN', 'DFDNFIL'], [[value, 0.]]*3, hid=1)
        for value, expected in ((1.00001, 'last printed digit'), (1.00002, 'BLOCKS')):
            rows = self.assess(sens(value), sens(1.))
            self.assertEqual(next(r['verdict'] for r in rows if r['component'] == 'DFDN'), expected)

    def cli(self, baseline_exit=0, truncated_control=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            actual, reference = root/'actual', root/'reference'
            actual.mkdir(); reference.mkdir()
            def sens(value, mode):
                return frame(mode, 100.*mode, 'SENFREQ', ['DFDN', 'DFDNFIL'], [[value, 0.]]*3, hid=1)
            ref = sens(1., 1)+sens(1., 2)
            new = sens(1.01, 1)+sens(1., 2)
            for directory, text in ((actual, new), (reference, ref)):
                (directory/'case.inp').write_text('')
                (directory/'case.dat').write_text('')
                (directory/'case.frd').write_text(text)
            bins = []
            for name, text, code in (('base', ref, baseline_exit),
                    ('reordered', (sens(1.02, 1)+sens(1., 2))[:-8] if truncated_control else new, 0)):
                binary = root/name
                binary.write_text('#!'+sys.executable+'\nfrom pathlib import Path\n'
                    f"Path('case.dat').write_text('')\nPath('case.frd').write_text({text!r})\nraise SystemExit({code})\n")
                binary.chmod(0o755); bins.append(binary)
            result = subprocess.run([sys.executable, str(Path(cyclic.__file__)), str(actual), str(reference),
                str(root/'output'), '--base', str(bins[0]), '--reordered', str(bins[1])], capture_output=True, text=True)
            report = json.loads((root/'output/report.json').read_text())
            return result.returncode, report

    def test_cli_baseline_failure_cannot_pass_with_complete_matching_outputs(self):
        code, report = self.cli(baseline_exit=1)
        self.assertEqual(code, 1)
        self.assertFalse(report['passed'])
        self.assertTrue(report['invalid'])

    def test_cli_truncated_control_supplies_no_early_frame_scatter(self):
        code, report = self.cli(truncated_control=True)
        self.assertEqual(code, 1)
        self.assertTrue(report['excluded_controls'])
        self.assertTrue(report['failed'])
        self.assertTrue(all(r['serial_errors'] == [] for r in report['files'][0]['components']))

    def test_cli_valid_complete_control_can_qualify_reported_fields(self):
        code, report = self.cli()
        self.assertEqual(code, 0)
        self.assertTrue(report['passed'])


if __name__ == '__main__':
    unittest.main()
