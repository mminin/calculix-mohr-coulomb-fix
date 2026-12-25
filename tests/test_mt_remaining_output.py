"""Untyped tables may not lose identities or pool distinct component units."""
from pathlib import Path
import sys
import tempfile
import unittest
import json
import subprocess

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue029'))
import assess_remaining as remaining


class RemainingTests(unittest.TestCase):
    def compare(self, actual, reference, controls=()):
        with tempfile.TemporaryDirectory() as folder:
            paths = []
            for i, text in enumerate((actual, reference, *controls)):
                p = Path(folder)/f'{i}.dat'
                p.write_text(text)
                paths.append(p)
            return remaining.compare(paths[0], paths[1], paths[2:])

    def test_numeric_columns_have_separate_scales(self):
        # Use enough printed digits that the 1% error cannot use a coarse
        # one-digit exception. The large first component cannot hide it.
        rows = self.compare('stress\n 1 1.000000E+09 1.010000E+00\n', 'stress\n 1 1.000000E+09 1.000000E+00\n')
        self.assertEqual([r['column'] for r in rows if r['verdict'] == 'BLOCKS'], [2])

    def test_tables_keep_their_own_scales(self):
        a = 'large\n 1 1.000000E+09\nsmall\n 1 1.010000E+00\n'
        b = a.replace('1.010000', '1.000000')
        rows = self.compare(a, b)
        self.assertEqual([r['table_line'] for r in rows if r['verdict'] == 'BLOCKS'], [4])

    def test_explicit_total_is_a_separate_numeric_row(self):
        reference = ' 1 1.000000E+09\nTOTAL 1.000000E+00\n'
        actual = reference.replace('TOTAL 1.000000', 'TOTAL 1.010000')
        rows = self.compare(actual, reference)
        self.assertEqual([r['table_line'] for r in rows if r['verdict'] == 'BLOCKS'], [2])
        self.assertEqual(self.compare(actual, reference, [actual])[-1]['verdict'], 'serial reordering')

    def test_wrapped_matrix_rows_keep_the_full_record_signature(self):
        reference = 'matrix\n 1.000000E+00 2.000000E+00\n 3.000000E+00\n'
        self.assertEqual(len(self.compare(reference, reference)), 3)
        with self.assertRaisesRegex(ValueError, 'layout differs'):
            self.compare(reference.replace(' 2.000000E+00', ''), reference)

    def test_turning_direction_sign_requires_a_valid_control_change(self):
        header = ' MODE NO TURNING DIRECTION (F=FORWARD,B=BACKWARD)\n\n'
        reference, changed = header+' 1 B\n', header+' 1 F\n'
        self.assertEqual(self.compare(changed, reference)[0]['verdict'], 'BLOCKS')
        self.assertEqual(self.compare(changed, reference, [changed])[0]['verdict'], 'serial reordering')
        with self.assertRaises(ValueError):
            self.compare(header+' 1 X\n', reference, [changed])
        with self.assertRaises(ValueError):
            self.compare('other heading\n 1 F\n', 'other heading\n 1 B\n')

    def test_last_digit_uses_the_actual_print_format(self):
        reference = ' 1 1.0000000E+00\n'
        self.assertEqual(self.compare(' 1 1.0000001E+00\n', reference)[0]['verdict'], 'strict')
        # Small fields need the absolute term included: choose a sufficiently
        # large relative error while changing exactly one print unit.
        reference = ' 1 1.00000E+03\n'
        self.assertEqual(self.compare(' 1 1.00001E+03\n', reference)[0]['verdict'], 'last printed digit')
        self.assertEqual(self.compare(' 1 1.00002E+03\n', reference)[0]['verdict'], 'BLOCKS')

    def test_scatter_is_same_table_and_column(self):
        reference = ' 1 1.000000E+00 2.000000E+00\n'
        actual = ' 1 1.010000E+00 2.000000E+00\n'
        good = ' 1 1.005000E+00 2.000000E+00\n'
        other = ' 1 1.000000E+00 2.005000E+00\n'
        self.assertEqual(self.compare(actual, reference, [good])[0]['verdict'], 'serial reordering')
        self.assertEqual(self.compare(actual, reference, [other])[0]['verdict'], 'BLOCKS')

    def test_identifiers_headings_times_and_truncation_are_structural(self):
        reference = 'stress for time 1.000000E+00\n 1 1.000000E+00\n 2 2.000000E+00\n'
        for text in (reference.replace(' 1 ', ' 3 '), reference.replace('stress', 'force'),
                     reference.replace('time 1.', 'time 2.'), reference.splitlines()[0]+'\n'):
            with self.assertRaisesRegex(ValueError, 'headings, integer IDs'):
                self.compare(text, reference, [text])

    def test_nonfinite_values_and_malformed_control_cannot_supply_scatter(self):
        reference = ' 1 1.000000E+00\n'
        for text in (' 1 NaN\n', ' 1 inf\n', ' 1 1.0E+309\n'):
            with self.assertRaises((ValueError, OverflowError)):
                self.compare(text, reference)
        with self.assertRaises(ValueError):
            self.compare(reference, reference, [' 2 1.000000E+00\n'])

    def test_identical_binary_and_empty_files_have_exact_certificates(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/'a.frd', Path(folder)/'b.frd'
            for data in (b'', b'\xff\x00\x01'):
                a.write_bytes(data); b.write_bytes(data)
                self.assertTrue(remaining.identical(a, b))
                b.write_bytes(data+b'X')
                self.assertFalse(remaining.identical(a, b))

    def test_volatile_frd_headers_do_not_hide_data_or_dat_changes(self):
        with tempfile.TemporaryDirectory() as folder:
            a, b = Path(folder)/'a.frd', Path(folder)/'b.frd'
            a.write_text('    1UDATE today\n    2C mesh\nvalues\n')
            b.write_text('    1UDATE yesterday\n    2C mesh\nvalues\n')
            self.assertTrue(remaining.identical(a, b))
            b.write_text('    1UDATE yesterday\n    2C mesh\n    1U hidden\nvalues\n')
            self.assertFalse(remaining.identical(a, b))

            a, b = Path(folder)/'a.dat', Path(folder)/'b.dat'
            a.write_text('    1U field A\n'); b.write_text('    1U field B\n')
            self.assertFalse(remaining.identical(a, b))

    def cli(self, baseline_exit=0, truncated_control=False):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            actual, reference = root/'actual', root/'reference'
            actual.mkdir(); reference.mkdir()
            ref = 'unknown quantity\n 1 1.000000E+00\n 2 2.000000E+00\n'
            new = ref.replace('1.000000', '1.010000')
            for directory, text in ((actual, new), (reference, ref)):
                (directory/'case.inp').write_text('')
                (directory/'case.dat').write_text(text)
            ordinary = root/'ordinary.json'
            ordinary.write_text(json.dumps({'results':[dict(file='case.dat', verdict='unassessed',
                structure='unsupported physical quantity requires separate assessment')]}))
            bins = []
            for name, text, code in (('base', ref, baseline_exit),
                    ('reordered', new.splitlines()[0]+'\n' if truncated_control else new, 0)):
                binary = root/name
                binary.write_text('#!'+sys.executable+'\nfrom pathlib import Path\n'
                    f"Path('case.dat').write_text({text!r})\nraise SystemExit({code})\n")
                binary.chmod(0o755); bins.append(binary)
            result = subprocess.run([sys.executable, str(Path(remaining.__file__)), str(actual), str(reference),
                str(ordinary), str(root/'output'), '--base', str(bins[0]), '--reordered', str(bins[1])], capture_output=True, text=True)
            return result.returncode, json.loads((root/'output/report.json').read_text())

    def test_cli_baseline_native_failure_invalidates_matching_output(self):
        code, report = self.cli(baseline_exit=1)
        self.assertEqual(code, 1)
        self.assertFalse(report['passed'])
        self.assertTrue(report['invalid'])

    def test_cli_truncated_serial_control_is_excluded_for_entire_deck(self):
        code, report = self.cli(truncated_control=True)
        self.assertEqual(code, 1)
        self.assertTrue(report['excluded_controls'])
        self.assertEqual(report['unresolved'], ['case.dat'])

    def test_cli_complete_serial_control_qualifies_numeric_tables(self):
        code, report = self.cli()
        self.assertEqual(code, 0)
        self.assertTrue(report['passed'])


if __name__ == '__main__':
    unittest.main()
