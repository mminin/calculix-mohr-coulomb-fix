"""Physical quantities must not be normalized by identifiers or unrelated units."""
import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mt_static', ROOT/'verify/issue029/check_static_outliers.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class StaticOutlierTests(unittest.TestCase):
    def compare(self, actual, reference):
        with tempfile.TemporaryDirectory() as temporary:
            a, b = Path(temporary)/'a.dat', Path(temporary)/'b.dat'
            a.write_text(actual)
            b.write_text(reference)
            return audit.compare(a, b)

    def test_large_identifiers_do_not_hide_stress_error(self):
        header = ' stresses (elem, integ.pnt.,sxx,syy,szz,sxy,sxz,syz) for set EALL and time 1.0\n\n'
        actual = header+' 999999999 1 2.0 0 0 0 0 0\n\n'
        expected = header+' 999999999 1 1.0 0 0 0 0 0\n\n'
        row, = self.compare(actual, expected)
        self.assertEqual(row['relative_error'], 1.)
        self.assertFalse(row['passed'])

    def test_large_gradient_does_not_hide_function_value_error(self):
        rows = self.compare(' MISESSTRESS 1.01 1e9 STRESS_RESP\n',
                            ' MISESSTRESS 1.00 1e9 STRESS_RESP\n')
        self.assertFalse(rows[0]['passed'])
        self.assertTrue(rows[1]['passed'])

    def test_changed_field_identifiers_are_rejected(self):
        header = ' displacements (vx,vy,vz) for set NALL and time 1.0\n\n'
        with self.assertRaisesRegex(ValueError, 'field structure'):
            self.compare(header+'1 0 0 0\n', header+'2 0 0 0\n')

    def test_nonfinite_field_fails_and_roundoff_passes(self):
        header = ' displacements (vx,vy,vz) for set NALL and time 1.0\n\n'
        row, = self.compare(header+'1 NaN 0 0\n', header+'1 1 0 0\n')
        self.assertFalse(row['passed'])
        row, = self.compare(header+'1 1.0000001 0 0\n', header+'1 1 0 0\n')
        self.assertTrue(row['passed'])


if __name__ == '__main__':
    unittest.main()
