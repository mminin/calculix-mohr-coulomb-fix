"""Physical surface identification used to interpret the captured Newton path."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'))
from newton_stall import surfaces, acoustic_sample, captured_constants


class SurfaceTests(unittest.TestCase):
    def test_native_extended_constants_are_retained_and_old_layout_is_zero_padded(self):
        row=np.array([1000.,.25,3.,1.5,0.,.1,.6])
        np.testing.assert_array_equal(captured_constants(row),row)
        np.testing.assert_array_equal(captured_constants(row[:4]),np.r_[row[:4],0.,0.,0.])
        for bad in (np.zeros(3),np.zeros(8),np.array([1000.,.25,3.,1.,float('nan')]),
                    np.array([1000.,.25,3.,1.,1.,0.,0.])):
            with self.subTest(row=bad),self.assertRaises(ValueError):captured_constants(bad)

    def test_rotated_mc_cutoff_intersection(self):
        # phi=30 gives k=3. This stress lies on MC13 and the first cap.
        stress = np.diag([.2, 0., .6-2*np.sqrt(3)])
        angle = .731
        rotation = np.array([[np.cos(angle), -np.sin(angle), 0.],
                             [np.sin(angle), np.cos(angle), 0.], [0., 0., 1.]])
        tensor = rotation@stress@rotation.T
        packed = [tensor[0, 0], tensor[1, 1], tensor[2, 2],
                  tensor[0, 1], tensor[0, 2], tensor[1, 2]]
        result = surfaces(packed, dict(phi=30., c=1.), .2)
        self.assertEqual(result['active'], ['MC13', 'T1'])
        self.assertLess(max(result['yield_values_over_c']), 1e-14)
        np.testing.assert_allclose(result['principal_stress'], np.diag(stress), atol=1e-14)

    def test_hydrostatic_compression_is_inside_both_surfaces(self):
        result = surfaces([-1., -1., -1., 0., 0., 0.], dict(phi=30., c=1.), .2)
        self.assertEqual(result['active'], [])
        self.assertLess(max(result['yield_values_over_c']), 0.)

    def test_elastic_acoustic_tensor_matches_analytic_wave_stiffness(self):
        # E=1, nu=.25: longitudinal lambda+2mu=1.2, shear mu=.4.
        result = acoustic_sample(np.array([[1.2, .4, 0.], [.4, 1.2, 0.], [0., 0., .4]]))
        self.assertAlmostEqual(result['minimum_determinant_over_E2'], .48)
        values = sorted(v['real'] for v in result['eigenvalues_over_E'])
        np.testing.assert_allclose(values, [.4, 1.2], atol=1e-14)
        self.assertEqual(result['negative_determinant_directions'], 0)


if __name__ == '__main__':
    unittest.main()
