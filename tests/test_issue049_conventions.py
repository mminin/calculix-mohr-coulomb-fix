"""Independent elastic controls for the reduced-model tangent diagnostics."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'/'issue049'))
from check_root import elastic_matrix
from direction_check import tangent_action
from newton_direction import assemble_stiffness


class ConventionTests(unittest.TestCase):
    def test_tensor_shear_direction_gives_hooke_stress_in_all_three_planes(self):
        E, nu = 210., .3
        G = E/(2*(1+nu))
        tangent = elastic_matrix(SimpleNamespace(constants=[E, nu]))
        # Independently known Hooke law: tau_ij = 2 G epsilon_ij.
        strain = np.array([0., 0., 0., .02, -.03, .04])
        original = strain.copy()
        actual = tangent_action(tangent, strain)
        np.testing.assert_allclose(actual, np.r_[np.zeros(3), 2*G*strain[3:]])
        np.testing.assert_array_equal(strain, original)
        batch = tangent_action(np.broadcast_to(tangent, (2, 1, 6, 6)),
                               np.broadcast_to(strain, (2, 1, 6)))
        np.testing.assert_allclose(batch, np.broadcast_to(actual, batch.shape))

    def test_elastic_comparison_has_correct_pure_shear_energy(self):
        E, nu, gamma, volume = 210., .3, .2, 5.
        G = E/(2*(1+nu))
        D = elastic_matrix(SimpleNamespace(constants=[E, nu]))
        # A single generalized coordinate equal to engineering shear gamma.
        B = np.array([[[[0.], [0.], [1.]]]])
        K = assemble_stiffness(np.array([[0]]), B, np.array([[volume]]),
                               D[None, None], 1)
        energy = .5*gamma*(K@np.array([gamma]))[0]
        self.assertAlmostEqual(energy, .5*G*gamma**2*volume)
        normal_strain = np.array([.01, -.02, .03])
        expected = 2*G*normal_strain + E*nu/((1+nu)*(1-2*nu))*normal_strain.sum()
        np.testing.assert_allclose(D[:3, :3]@normal_strain, expected)


if __name__ == '__main__':
    unittest.main()
