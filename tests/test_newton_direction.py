"""Analytic controls for the frozen-history directional residual diagnostic."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'))
from newton_direction import assemble_stiffness, audit, FrozenOperator


class DirectionTests(unittest.TestCase):
    def test_nonsymmetric_assembly_matches_force_change_with_constraints_and_shared_equations(self):
        rng = np.random.default_rng(47)
        B = rng.normal(size=(2, 2, 3, 4)); volume = np.array([[2., 3.], [1., 4.]])
        equations = np.array([[0, -1, 1, 0], [1, 2, -1, 0]])
        tangent = np.zeros((2, 2, 6, 6))
        C = np.array([[3., 2., 1.], [-1., 4., .5], [.2, -.7, 2.]])
        for i, row in enumerate((0, 1, 3)):
            for j, col in enumerate((0, 1, 3)):
                tangent[:, :, row, col] = C[i, j]
        matrix = assemble_stiffness(equations, B, volume, tangent, 3)
        def force(q):
            result = np.zeros(3)
            for e in range(2):
                u = np.array([q[index] if index >= 0 else 0. for index in equations[e]])
                for g in range(2):
                    stress = C@(B[e, g]@u)
                    local = B[e, g].T@stress*volume[e, g]
                    for i, index in enumerate(equations[e]):
                        if index >= 0:
                            result[index] += local[i]
            return result
        q, delta = rng.normal(size=(2, 3))
        np.testing.assert_allclose(matrix@delta, force(q+delta)-force(q), atol=1e-12)
        self.assertGreater(np.max(abs((matrix-matrix.T).toarray())), 1.)

    def synthetic(self, path, mode):
        class Operator:
            n = 1; cohesion = 1.; elements = [0]; rhs = direction = np.ones(1)
            native_matrix = sparse.eye(1, format='csr')
            native_tangent = np.ones((1, 1)); native_stress = native_state = np.zeros((1, 1))
            snapshot = SimpleNamespace(path=path, meta={'synthetic': True})
            def matrix(self, tangent):
                return self.native_matrix
            def evaluate(self, q):
                x = q[0]
                if mode == 'cutback' and x > 0:
                    raise ValueError('material requested cutback')
                if mode == 'corner':
                    # A valid alternate generalized derivative at the corner:
                    # R=1-x for x<0 and R=1-2*x for x>=0.
                    r, k = 1.-x-max(x, 0.), 2. if x > 0 else 1.
                else:
                    r, k = 1.-x-10*x*x, 1.+20*x
                return np.array([r]), sparse.csr_matrix([[k]]), self.native_stress, self.native_state
        return Operator()

    def test_correct_local_derivative_can_have_bad_full_newton_trial(self):
        with tempfile.TemporaryDirectory() as temp:
            report = audit(self.synthetic(Path(temp), 'smooth'), (1., 1e-5))
        large, small = report['samples']
        self.assertAlmostEqual(large['merit_ratio'], 100.)
        self.assertAlmostEqual(small['native_action_error'], 1e-4, places=9)
        self.assertLess(small['merit_ratio'], 1.)
        self.assertAlmostEqual(small['normalized_merit_slope'], -1., places=3)

    def test_corner_discrepancy_is_measured_against_both_sides(self):
        with tempfile.TemporaryDirectory() as temp:
            report = audit(self.synthetic(Path(temp), 'corner'), (1e-3, 1e-5))
        for sample in report['samples']:
            self.assertAlmostEqual(sample['native_action_error'], 1., places=9)
            self.assertLess(sample['lookahead_action_error'], 1e-10)

    def test_cutback_is_an_invalid_trial_without_fabricated_residual(self):
        with tempfile.TemporaryDirectory() as temp:
            op = self.synthetic(Path(temp), 'cutback')
            trial = audit(op, (1.,))['samples'][0]
            self.assertIn('cutback', trial['invalid_trial'])
            self.assertNotIn('residual_inf', trial)
            for alphas in ((), (0.,), (-1.,), (np.nan,), (1.1,)):
                with self.subTest(alphas=alphas), self.assertRaises(ValueError):
                    audit(op, alphas)

    def test_incompatible_integer_abi_is_rejected_before_material_replay(self):
        import json
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path/'meta.json').write_text(json.dumps({'itg_bytes': 8}))
            with self.assertRaisesRegex(ValueError, '32-bit'):
                FrozenOperator(path, None)


if __name__ == '__main__':
    unittest.main()
