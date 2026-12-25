"""Check the derivative convention and diagnostic Newton solve analytically."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from material_point import differentiate, newton


class LinearPoint:
    """Known nonsymmetric two-variable tangent, with engineering shear terms."""
    material = {"c": 1.0}

    def __init__(self, cut=1):
        self.derivative = np.diag([2., 4., 5., 8., 8., 8.])
        self.derivative[0, 1], self.derivative[1, 0] = 1, 3
        self.cut = cut

    def update(self, strain, state):
        engineering = self.derivative.copy()
        engineering[:, 3:] /= 2
        tangent = (engineering + engineering.T) / 2
        return self.derivative @ strain, state.copy(), tangent, self.cut


class MaterialPointTests(unittest.TestCase):
    def test_derivative_uses_engineering_shear_and_preserves_asymmetry(self):
        point = LinearPoint()
        derivative = differentiate(point, np.arange(6) * 1e-4, np.zeros(7))
        self.assertAlmostEqual(derivative[0, 1], 1., places=7)
        self.assertAlmostEqual(derivative[1, 0], 3., places=7)
        self.assertAlmostEqual(derivative[3, 3], 4., places=7)

    def test_full_and_symmetric_newton_recover_the_same_known_strains(self):
        point = LinearPoint()
        strains = np.array([[1e-3, -2e-3, 0, 0, 0, 0], [2e-3, -1e-3, 0, 0, 0, 0]])
        stresses = np.array([point.derivative @ e for e in strains])
        for symmetric in (False, True):
            result = newton(point, strains, stresses, symmetric)
            self.assertEqual(result["completed"], len(strains))
            self.assertLess(result["max_strain_error"], 1e-8)
            if not symmetric:
                self.assertEqual(result["max_iterations"], 1)
            else:
                self.assertGreater(result["max_iterations"], 1)

    def test_a_cutback_is_not_counted_as_a_converged_newton_increment(self):
        point = LinearPoint(cut=0.25)
        strains = np.zeros((2, 6))
        for symmetric in (False, True):
            result = newton(point, strains, strains, symmetric)
            self.assertEqual(result["completed"], 0)
        with self.assertRaisesRegex(ValueError, "cutback"):
            differentiate(point, strains[0], np.zeros(7))


if __name__ == "__main__":
    unittest.main()
