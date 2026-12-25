"""Check the manufactured apex states against independent six-plane KKT solves."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from apex_return import cases
from mc_reference import MohrCoulomb


class ApexReturnReferenceTests(unittest.TestCase):
    def test_manufactured_returns_satisfy_all_six_planes_and_flow_rule(self):
        count = 0
        for material, table, strain, history, stress, state, _ in cases():
            cohesion = np.interp(state[0], table[:, 0], table[:, 1])
            mat = MohrCoulomb(material["E"], material["nu"], material["phi"], material["psi"], cohesion)
            actual, active, multiplier = mat.update(mat.D6() @ (strain-history[1:]))
            self.assertIsNotNone(actual)
            self.assertEqual(active, 3)
            np.testing.assert_allclose(actual, stress, rtol=1e-10, atol=1e-8*cohesion)
            dm = np.sqrt(2*(mat.m**2+1)/3)
            self.assertAlmostEqual(dm*multiplier/(state[0]-history[0]), 1., places=8)
            np.testing.assert_allclose(mat.D6() @ (strain-state[1:]), stress,
                                       rtol=1e-10, atol=1e-8*cohesion)
            count += 1
        self.assertEqual(count, 192)


if __name__ == "__main__":
    unittest.main()
