import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('accepted_history', ROOT/'verify/issue021/accepted_history.py')
history = importlib.util.module_from_spec(spec); spec.loader.exec_module(history)

CVG = '1 1 1 1 0 1 100 0 0\n1 1 1 2 0 .1 5.91 0 0\n1 1 2 1 0 .1 2 0 0\n1 1 2 2 0 .001 .5 0 0\n'
STA = '1 1 1U 2 0 0 1\n1 1 2 2 1 1 1\n'


class AcceptedHistoryTests(unittest.TestCase):
    def test_only_accepted_attempts_and_exact_final_iterations_count(self):
        result = history.audit(CVG, STA)
        self.assertEqual(result['accepted_count'], 1)
        self.assertEqual(result['loose_count'], 0)
        self.assertEqual(result['maximum_printed_correction_percent'], .5)
        self.assertFalse(result['full_release_accepted'])

    def test_loose_actual_correction_is_reported(self):
        result = history.audit(CVG, '1 1 1 2 1 1 1\n')
        self.assertEqual(result['loose_count'], 1)
        self.assertEqual(result['maximum_printed_correction_percent'], 5.91)

    def test_missing_repeated_or_nonfinal_join_is_rejected(self):
        for cvg, sta in ((CVG, STA*2), (CVG, STA.replace('1 1 2 2', '1 1 2 1')),
                         (CVG, STA.replace('1 1 2 2', '1 1 3 2')), (CVG+CVG, STA)):
            with self.subTest(sta=sta), self.assertRaises(ValueError): history.audit(cvg, sta)

    def test_invalid_values_and_malformed_numeric_rows_are_rejected(self):
        for cvg in (CVG.replace('.5', 'nan'), CVG.replace('.5', '-.5'), CVG.replace('.5', 'inf'),
                    CVG+'1 2 3 4 5\n'):
            with self.subTest(cvg=cvg), self.assertRaises(ValueError): history.audit(cvg, STA)

    def test_empty_history_is_not_a_pass(self):
        with self.assertRaises(ValueError): history.audit('', '')
        self.assertEqual(history.audit('', '', allow_empty=True)['accepted_count'], 0)

    def test_bound_uses_native_printed_precision(self):
        self.assertEqual(history.audit(CVG.replace(' .5 ', ' 1.000E+00 '), STA)['loose_count'], 0)
        self.assertEqual(history.audit(CVG.replace(' .5 ', ' 1.001E+00 '), STA)['loose_count'], 1)

    def test_reordered_iterations_or_nonpositive_identities_are_rejected(self):
        reordered = CVG.replace('1 1 2 1 0 .1 2 0 0\n', '')+'1 1 2 1 0 .1 2 0 0\n'
        for cvg in (reordered, CVG.replace('1 1 2 2', '-1 1 2 2'), CVG.replace('1 1 2 2', '1 0 2 2')):
            with self.subTest(cvg=cvg), self.assertRaises(ValueError): history.audit(cvg, STA)


if __name__ == '__main__': unittest.main()
