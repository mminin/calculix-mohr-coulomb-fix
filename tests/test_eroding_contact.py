"""Contact on newly exposed faces, with momentum and impact-energy checks."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from erosion import HexMesh
from eroding_contact import penalty


def eroded_stack():
    coordinates = np.array([(x, y, z) for z in range(4) for x, y in ((0, 0), (1, 0), (1, 1), (0, 1))], dtype=float)
    cells = np.array([np.arange(8) + 4*i for i in range(3)])
    mesh = HexMesh(coordinates, cells)
    old = mesh.surface()
    state = np.zeros((3, 8)); state[1] = 1
    mesh.erode(state, .5, np.zeros_like(coordinates))
    masters = [face for face in mesh.surface() if face.element == 0 and face.side == 2]
    return mesh, old, masters


class ErodingContactTests(unittest.TestCase):
    def test_contact_on_a_new_face_balances_force_and_torque(self):
        mesh, old, masters = eroded_stack()
        self.assertNotIn(masters[0], old)
        coordinates = mesh.coordinates.copy(); coordinates[8:, 2] -= 1.01
        result = penalty(mesh, coordinates, np.arange(8, 12), masters, stiffness=250.)
        self.assertEqual(len(result.pairs), 4)
        self.assertAlmostEqual(result.penetration, .01)
        np.testing.assert_allclose(result.forces.sum(axis=0), 0, atol=1e-12)
        np.testing.assert_allclose(np.cross(coordinates, result.forces).sum(axis=0), 0, atol=1e-12)
        self.assertAlmostEqual(result.forces[8:, 2].sum(), 10.)
        self.assertAlmostEqual(result.energy, .05)
        # Each corner spring connects two nodal masses 1/8, effective mass 1/16.
        self.assertAlmostEqual(result.critical_dt, 2*np.sqrt((1/16)/250.))

    def test_stale_faces_are_rejected_and_separated_bodies_do_not_contact(self):
        mesh, old, masters = eroded_stack()
        result = penalty(mesh, mesh.coordinates, np.arange(8, 12), masters, 250.)
        self.assertEqual(result.pairs, [])
        self.assertTrue(np.isinf(result.critical_dt))
        with self.assertRaisesRegex(ValueError, "rebuilt active surface"):
            penalty(mesh, mesh.coordinates, np.arange(8, 12), old, 250.)

    def test_local_self_contact_is_excluded(self):
        mesh, _, masters = eroded_stack()
        result = penalty(mesh, mesh.coordinates, np.arange(4, 8), masters, 250.)
        self.assertEqual(result.pairs, [])

    def test_no_contact_remains_when_all_cells_have_eroded(self):
        mesh, _, _ = eroded_stack()
        mesh.erode(np.ones((3, 8)), .5, np.zeros_like(mesh.coordinates))
        result = penalty(mesh, mesh.coordinates, [], mesh.surface(), 250.)
        self.assertEqual(result.pairs, [])
        self.assertEqual(result.energy, 0)
        self.assertTrue(np.isinf(result.critical_dt))
        np.testing.assert_array_equal(result.forces, np.zeros_like(mesh.coordinates))

    def test_two_free_blocks_exchange_momentum_in_an_elastic_impact(self):
        mesh, _, masters = eroded_stack()
        coordinates = mesh.coordinates.copy(); coordinates[8:, 2] -= .95
        groups = [np.arange(8), np.arange(8, 16)]
        masses = np.array([mesh.lumped_mass()[group].sum() for group in groups])
        velocity = np.array([0., -1.])
        initial_momentum = masses@velocity
        initial_energy = (masses*velocity**2).sum()/2
        dt, maximum_penetration = .00025, 0.
        result = penalty(mesh, coordinates, np.arange(8, 12), masters, 250.)
        for _ in range(600):
            force = np.array([result.forces[group, 2].sum() for group in groups])
            velocity += dt/2*force/masses
            for group, speed in zip(groups, velocity):
                coordinates[group, 2] += dt*speed
            result = penalty(mesh, coordinates, np.arange(8, 12), masters, 250.)
            force = np.array([result.forces[group, 2].sum() for group in groups])
            velocity += dt/2*force/masses
            maximum_penetration = max(maximum_penetration, result.penetration)
            self.assertLess(dt, result.critical_dt)
            self.assertAlmostEqual(masses@velocity, initial_momentum, places=11)
        self.assertAlmostEqual(velocity[0], -1., delta=1e-4)
        self.assertAlmostEqual(velocity[1], 0., delta=1e-4)
        self.assertAlmostEqual((masses*velocity**2).sum()/2 + result.energy, initial_energy, delta=1e-4)
        effective_mass = 1 / (1/masses[0] + 1/masses[1])
        self.assertAlmostEqual(maximum_penetration, np.sqrt(effective_mass/1000.), delta=1e-5)


if __name__ == "__main__":
    unittest.main()
