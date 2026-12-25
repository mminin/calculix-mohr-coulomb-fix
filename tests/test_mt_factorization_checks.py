import importlib.util
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'verify/issue029'))
spec = importlib.util.spec_from_file_location('ordering_null', ROOT/'verify/issue029/check_ordering_null.py')
null = importlib.util.module_from_spec(spec)
spec.loader.exec_module(null)

import assess_differences as rule
import numpy as np


class OrderingNullTests(unittest.TestCase):
    def test_serial_scatter_explains_only_comparable_errors(self):
        label = 'reproduced by serial reordering'
        self.assertEqual(null.classify([(2., False)], [(1., False)]), label)
        self.assertEqual(null.classify([(0., True)], [(1., False)]), 'passes')
        # One intermittent wrong run must not be hidden by good repeats.
        self.assertEqual(null.classify([(0., True), (9., False)], [(1., False)]), 'unexplained')
        # Serial variants that stay within the strict gate explain nothing.
        self.assertEqual(null.classify([(2., False)], [(1., True)]), 'unexplained')
        self.assertEqual(null.classify([(1., False)], []), 'unexplained')


class ReleaseRuleTests(unittest.TestCase):
    def test_wrong_solve_blocks_and_serial_scatter_does_not(self):
        self.assertEqual(rule.decide(2., [1., .5], False), 'serial reordering')
        self.assertEqual(rule.decide(3.1, [1.], False), 'BLOCKS')
        self.assertEqual(rule.decide(1., [0., 0.], False), 'BLOCKS')
        self.assertEqual(rule.decide(1., [], False), 'BLOCKS')
        self.assertEqual(rule.decide(1., [0.], True), 'last printed digit')

    def test_last_digit_is_checked_at_every_value(self):
        a = np.array([1.23456, 4.5e-3, 0.])
        self.assertTrue(rule.last_digit(a+[1e-5, 0, 0], a, 6))
        self.assertTrue(rule.last_digit(a, a, 6))
        self.assertFalse(rule.last_digit(a+[2e-5, 0, 0], a, 6))
        # One large value must not excuse a relative error in a small one.
        self.assertFalse(rule.last_digit(a+[0, 1e-6, 0], a, 6))
        self.assertFalse(rule.last_digit(a+[0, 0, np.nan], a, 6))


class ListPatchTests(unittest.TestCase):
    def test_patch_locks_both_lists_and_records_authorship(self):
        patch = (ROOT/'patches/spooles/0001-lock-shared-list-handoffs.patch').read_text()
        self.assertTrue(patch.startswith('From: Mikhail Minin <mminin2010@gmail.com>'))
        self.assertIn('Co-Authored-By: Claude', patch)
        for name in ('ChvList', 'SubMtxList'):
            self.assertIn(f'+++ b/{name}/src/util.c', patch)
        # The unlocked shortcut on a zero count is what lost updates.
        for name in ('chvlist', 'list'):
            self.assertIn(f'-     || ({name}->counts != NULL && {name}->counts[ilist] == 0) ) {{', patch)

    def test_fixture_matrix_is_symmetric(self):
        lines = (ROOT/'tests/data/issue029-plate2dpeeq-matrix.txt').read_text().split('\n')
        n, nz, form = map(int, lines[0].split())
        entries = {(int(r), int(c)): v for r, c, v in (l.split() for l in lines[n+1:n+1+nz])}
        self.assertEqual((n, len(entries), form), (78, nz, 0))
        self.assertTrue(all(entries[c, r] == v for (r, c), v in entries.items()))


if __name__ == '__main__':
    unittest.main()
