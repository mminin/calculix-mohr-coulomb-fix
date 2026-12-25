"""Validate the apex regression states with an independent six-plane return."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from apex_tangent import cases
from mc_reference import MohrCoulomb


class ApexTangentReferenceTests(unittest.TestCase):
    def test_all_regression_states_are_admissible_interior_apex_returns(self):
        count = 0
        for material, hardening, strain, expected_stress, expected_state, _ in cases():
            with self.subTest(phi=material["phi"], psi=material["psi"], hardening=hardening):
                cohesion = material["c"] + hardening*expected_state[0]
                mat = MohrCoulomb(material["E"], material["nu"], material["phi"], material["psi"], cohesion)
                stress, active, multiplier = mat.update(mat.D6() @ strain)
                self.assertIsNotNone(stress)
                self.assertEqual(active, 3)
                np.testing.assert_allclose(stress, expected_stress, rtol=1e-10, atol=1e-9*material["c"])
                dm = np.sqrt(2*(mat.m*mat.m+1)/3)
                self.assertAlmostEqual(multiplier*dm/expected_state[0], 1., places=8)
                count += 1
        self.assertEqual(count, 32)

    def test_only_perfect_plasticity_has_a_zero_apex_tangent(self):
        for material, hardening, _, _, _, tangent in cases():
            if hardening == 0:
                np.testing.assert_array_equal(tangent, np.zeros((6, 6)))
            else:
                self.assertGreater(tangent[0, 0], 0)
                self.assertLess(tangent[0, 0], material["E"]/(3*(1-2*material["nu"])))


if __name__ == "__main__":
    unittest.main()
