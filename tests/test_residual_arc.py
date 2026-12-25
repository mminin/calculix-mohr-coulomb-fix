"""Original-law roots require full force removal, including through folds."""
from pathlib import Path
import sys
import time
import unittest

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue020'))
from residual_arc import solve_root


class Operator:
    n = 1

    def __init__(self, folded=False, mutate=None, invalid=False, delay=0.):
        self.constants = np.array([1., .25, 3., 1., 0., 0., 0.])
        self.history = np.zeros((1, 1, 7))
        self.folded, self.mutate, self.invalid, self.delay = folded, mutate, invalid, delay
        self.calls = []

    def evaluate(self, x):
        time.sleep(self.delay)
        self.calls.append((self.constants.copy(), self.history.copy()))
        if self.mutate:
            getattr(self, self.mutate).flat[0] += 1
        u = float(x[0])
        force = u*(u*u-1)**2 if self.folded else 2*u
        tangent = 5*u**4-6*u*u+1 if self.folded else 2.
        residual = np.array([np.nan if self.invalid else 1-force])
        return residual, sparse.csc_matrix([[tangent]]), np.array([[force]]), self.history.copy()


class ResidualArcTests(unittest.TestCase):
    def test_linear_root_has_exact_original_force_and_unchanged_physics(self):
        op = Operator(); constants = op.constants.copy(); history = op.history.copy()
        report, root = solve_root(op, sparse.eye(1))
        self.assertTrue(report['original_physics_root_found'])
        self.assertEqual(report['last_load_fraction'], 1.)
        self.assertAlmostEqual(root['correction'][0], .5)
        self.assertLess(abs(root['residual'][0]), 1e-12)
        self.assertTrue(all(np.array_equal(c, constants) and np.array_equal(h, history)
                            for c, h in op.calls))

    def test_two_turning_points_are_traversed_before_target_root(self):
        # f(u)=u(u^2-1)^2 has a positive local maximum at u=1/sqrt(5),
        # then returns to zero at u=1 before reaching f(u)=1 on the far branch.
        # Monotonically increasing virtual load cannot follow this whole path.
        report, root = solve_root(Operator(folded=True), sparse.eye(1))
        self.assertIsNotNone(root)
        self.assertGreater(root['correction'][0], 1.)
        self.assertLess(abs(root['residual'][0]), .01)
        fractions = [r['load_fraction'] for r in report['arcs'] if r['converged']]
        self.assertTrue(any(b < a-.01 for a, b in zip(fractions, fractions[1:])))
        self.assertEqual(report['last_load_fraction'], 1.)

    def test_virtual_equilibria_and_exhausted_budgets_emit_no_root(self):
        for kwargs in ({'max_evaluations': 1}, {'max_arcs': 1}):
            with self.subTest(kwargs=kwargs):
                report, root = solve_root(Operator(), sparse.eye(1), **kwargs)
                self.assertIsNone(root)
                self.assertFalse(report['original_physics_root_found'])
                self.assertIn('bound' if 'max_evaluations' in kwargs else 'count', report['stop'])

    def test_time_bound_and_invalid_material_response_emit_no_root(self):
        for op, timeout in ((Operator(delay=.01), .001), (Operator(invalid=True), 1.)):
            report, root = solve_root(op, sparse.eye(1), timeout=timeout)
            self.assertIsNone(root)
            self.assertFalse(report['original_physics_root_found'])

    def test_mutated_history_or_material_is_fatal(self):
        for field in ('history', 'constants'):
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, 'changed'):
                solve_root(Operator(mutate=field), sparse.eye(1))

    def test_invalid_metrics_and_work_limits_are_rejected(self):
        for metric in (sparse.csc_matrix([[-1.]]), sparse.csc_matrix([[np.nan]]), sparse.eye(2)):
            with self.subTest(metric=metric), self.assertRaises(ValueError):
                solve_root(Operator(), metric)
        for kwargs in ({'timeout': 0}, {'timeout': np.inf}, {'timeout': 121},
                       {'max_evaluations': True}, {'max_evaluations': 0},
                       {'max_evaluations': 2.5}, {'max_arcs': 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                solve_root(Operator(), sparse.eye(1), **kwargs)


if __name__ == '__main__':
    unittest.main()
