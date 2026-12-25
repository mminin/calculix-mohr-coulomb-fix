"""Physical mass/momentum accounting and exposed-face checks for erosion."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from erosion import HexMesh


def stack(n):
    nodes = np.array([(x, y, z) for z in range(n + 1) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], dtype=float)
    cells = np.array([np.arange(8) + 4*i for i in range(n)])
    return nodes, cells


class ErosionTests(unittest.TestCase):
    def test_lumped_mass_matches_affine_volume_and_density(self):
        nodes, cells = stack(1)
        transform = np.array([[2., .3, 0], [0, 1.5, .2], [0, 0, .5]])
        mesh = HexMesh(nodes @ transform.T + [10, 20, 30], cells, density=3.)
        np.testing.assert_allclose(mesh.lumped_mass(), np.full(8, 3*np.linalg.det(transform)/8))

    def test_deleting_one_cell_balances_mass_momentum_and_kinetic_energy(self):
        nodes, cells = stack(2)
        mesh = HexMesh(nodes, cells, density=[2., 3.])
        velocity = np.arange(len(nodes)*3).reshape(-1, 3) / 10
        before = mesh.lumped_mass()
        peeq = np.array([[1.]*8, [0.]*8])
        event = mesh.erode(peeq, .5, velocity)
        after = mesh.lumped_mass()
        self.assertAlmostEqual(after.sum() + event["removed_mass"], before.sum())
        self.assertAlmostEqual(event["removed_mass"], 2.)
        np.testing.assert_allclose((after[:, None]*velocity).sum(axis=0) + event["removed_momentum"],
                                   (before[:, None]*velocity).sum(axis=0))
        self.assertAlmostEqual((after[:, None]*velocity**2).sum()/2 + event["removed_kinetic_energy"],
                               (before[:, None]*velocity**2).sum()/2)
        np.testing.assert_array_equal(event["orphan_nodes"], [0, 1, 2, 3])
        repeated = mesh.erode(peeq, .5, velocity)
        self.assertEqual(repeated["removed_mass"], 0)
        self.assertAlmostEqual(mesh.deleted_mass, 2.)

    def test_trial_increments_and_partial_yield_do_not_delete_a_cell(self):
        nodes, cells = stack(1)
        mesh = HexMesh(nodes, cells)
        state = np.ones((1, 8))
        velocity = np.zeros_like(nodes)
        self.assertEqual(len(mesh.erode(state, .5, velocity, accepted=False)["elements"]), 0)
        state[0, 0] = .5  # equality does not exceed the criterion
        self.assertEqual(len(mesh.erode(state, .5, velocity)["elements"]), 0)
        self.assertEqual(len(mesh.erode(state, .5, velocity, fraction=7/8)["elements"]), 1)

    def test_eroding_an_internal_layer_exposes_the_two_retained_faces(self):
        nodes, cells = stack(3)
        mesh = HexMesh(nodes, cells)
        self.assertEqual(len(mesh.surface()), 14)
        old = {(f.element, f.side) for f in mesh.surface()}
        state = np.zeros((3, 8)); state[1] = 1
        mesh.erode(state, .5, np.zeros_like(nodes))
        surface = mesh.surface()
        self.assertEqual(len(surface), 12)
        self.assertEqual({(f.element, f.side) for f in surface} - old, {(0, 2), (2, 1)})
        for face in surface:
            xyz = nodes[list(face.nodes)]
            normal = np.cross(xyz[1]-xyz[0], xyz[2]-xyz[0])
            self.assertGreater(normal @ (xyz.mean(axis=0) - nodes[cells[face.element]].mean(axis=0)), 0)

    def test_distortion_uses_current_jacobians_and_reference_mass(self):
        nodes, cells = stack(1)
        mesh = HexMesh(nodes, cells)
        current = nodes.copy(); current[4:, 2] = 0
        event = mesh.erode(np.zeros((1, 8)), 1., np.zeros_like(nodes), coordinates=current)
        self.assertEqual(len(event["elements"]), 1)
        self.assertAlmostEqual(event["removed_mass"], 1.)
        with self.assertRaisesRegex(ValueError, "positive Jacobians"):
            HexMesh(current, cells)

    def test_invalid_integration_point_state_does_not_change_activity(self):
        nodes, cells = stack(1)
        mesh = HexMesh(nodes, cells)
        state = np.zeros((1, 8)); state[0, 0] = np.nan
        with self.assertRaises(ValueError):
            mesh.erode(state, 1., np.zeros_like(nodes))
        self.assertTrue(mesh.active.all())


if __name__ == "__main__":
    unittest.main()
