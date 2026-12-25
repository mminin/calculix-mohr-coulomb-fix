"""Independent physical references and rejection of invalid arc histories."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"benchmarks"),
               str(Path(__file__).resolve().parents[1]/"verify")]
import riks
from continuation import two_bar
from mc_reference import MohrCoulomb


class RiksTests(unittest.TestCase):
    def test_two_bar_vector_equilibrium_matches_the_closed_scalar_curve(self):
        displacement = np.linspace(0., .5, 101)
        force = riks.bar_force(np.column_stack((np.zeros(101), -displacement)))
        expected = np.array([two_bar([d])[0][0] for d in displacement])
        np.testing.assert_allclose(force[:, 1], -expected, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(force[:, 0], np.zeros(101), atol=1e-12)
        self.assertGreater(expected.max(), 0.)
        self.assertLess(expected.min(), 0.)

    def test_softening_reference_satisfies_all_yield_planes_and_the_flow_rule(self):
        strain = np.linspace(0., .002, 201)
        for psi in (10., 30.):
            stress, peeq = riks.mc_reference(strain, psi)
            self.assertGreater(stress[:, 0].max()-stress[-1, 0], .05)
            self.assertTrue((np.diff(peeq) >= 0.).all())
            for e, s, p in zip(strain, stress, peeq):
                mat = MohrCoulomb(1000., .25, 30., psi, 1.-200*p)
                actual, _, multiplier = mat.update(np.r_[mat.Dp[:, 0]*e, np.zeros(3)])
                self.assertIsNotNone(actual)
                np.testing.assert_allclose(actual, s, atol=1e-12)
                dm = np.sqrt(2*(mat.m**2+1)/3)
                self.assertAlmostEqual(multiplier*dm, p, places=12)

    def test_arc_history_rejects_incomplete_and_nonfinite_records(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"job.riks"
            self.assertEqual(riks.history(directory).shape, (0, 9))
            for line in ("1 1 .1 1 2", "1 1 .1 nan 2 2 0 .1 0", "1 1 .1 1 inf 2 0 .1 0"):
                with self.subTest(line=line):
                    path.write_text(line+"\n")
                    with self.assertRaises(ValueError):
                        riks.history(directory)
            path.write_text("# accepted step\n1 1 .1 .2 3 2 0 -.1 0\n")
            self.assertEqual(riks.history(directory).shape, (1, 9))


if __name__ == "__main__":
    unittest.main()
