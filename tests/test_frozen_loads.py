"""Independent Q8 body loads retain negative corner weights and MPC work."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify/issue020'))
from frozen_loads import assemble, gravity_forces


XY = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.],
               [0., -1.], [1., 0.], [0., 1.], [-1., 0.]])
W = (5/9, 8/9, 5/9)
VOLUME = np.array([[x*y*z/2 for z in W for y in W for x in W]])
TEXT = ('*NODE,NSET=Nall\n'+'\n'.join(f'{i+1},{x},{y},0.' for i, (x, y) in enumerate(XY))+
        '\n*DENSITY\n3.\n*AMPLITUDE,NAME=BODY\n0.,.5,1.,.5\n'
        '*AMPLITUDE,NAME=POINT\n0.,.25,1.,.25\n'
        '*DLOAD,AMPLITUDE=BODY\nEall,GRAV,2.,0.,-1.,0.\n'
        '*CLOAD,AMPLITUDE=POINT\n5,1,4.\n')


def operator():
    co = np.c_[XY, np.zeros(8)]
    dofs = np.zeros((8, 4), dtype=int); dofs[:, 1:3] = np.arange(1, 17).reshape(8, 2)
    snapshot = SimpleNamespace(meta={'nk': 8, 'mt': 4}, integer=np.dtype('i4'),
        read=lambda name, *args: {'co': co, 'nactdof': dofs}[name])
    return SimpleNamespace(snapshot=snapshot, n=16,
                           eq=np.arange(16).reshape(1, 16), volume=VOLUME)


class FrozenLoadsTests(unittest.TestCase):
    def test_closed_form_consistent_q8_loads_and_linear_virtual_work(self):
        acceleration = np.array([2., -3.]); density = 5.
        force = gravity_forces(np.arange(16).reshape(1, 16), VOLUME,
                               density, acceleration, 16).reshape(8, 2)
        expected = np.r_[np.full(4, -1/3), np.full(4, 4/3)]
        np.testing.assert_allclose(force, density*expected[:, None]*acceleration)
        np.testing.assert_allclose(force.sum(axis=0), 4*density*acceleration)
        # An affine displacement's odd part integrates to zero on this square.
        u = np.array([.2, -.3])+XY@np.array([[.1, .05], [.2, -.1]])
        self.assertAlmostEqual(float(np.sum(force*u)), float(4*density*acceleration@np.array([.2, -.3])))

    def test_plane_equation_condensation_preserves_translation_work(self):
        equations = np.tile([0, 1], 8).reshape(1, 16)
        force = gravity_forces(equations, VOLUME, 5., [2., -3.], 2)
        np.testing.assert_allclose(force, [40., -60.])

    def test_input_nodal_and_gravity_forces_are_combined_independently(self):
        force, report = assemble(TEXT, operator())
        expected = gravity_forces(operator().eq, VOLUME, 3., [0., -1.], 16)
        expected[8] += 1.
        np.testing.assert_allclose(force, expected)
        self.assertEqual(report['nodal_force_inf'], 1.)

    def test_unsupported_or_changed_load_definitions_cannot_silently_pass(self):
        for text in (TEXT.replace('0.,.5,1.,.5', '0.,.5,1.,.6'),
                     TEXT.replace('5,1,4.', '99,1,4.'),
                     TEXT.replace('5,1,4.', '5,3,4.'),
                     TEXT.replace('5,1,4.', '5,1,nan'),
                     TEXT+'5,1,4.\n',
                     TEXT.replace('AMPLITUDE=POINT', 'AMPLITUDE=MISSING'),
                     TEXT.replace('Eall,GRAV,2.,0.,-1.,0.', 'Eall,P1,2.'),
                     TEXT.replace('GRAV,2.,0.,-1.,0.', 'GRAV,2.,0.,-2.,0.'),
                     TEXT.replace('*CLOAD,', '*CLOAD,OP=MOD,'),
                     TEXT+'*DSLOAD\nSURF,P,2.\n',
                     TEXT+'*TRANSFORM,NSET=Nall\n1,0,0,0,1,0\n',
                     TEXT+'*DLOAD,AMPLITUDE=BODY\nEall,GRAV,2.,0.,-1.,0.\n',
                     TEXT.replace('*DENSITY\n3.\n', ''),
                     TEXT.replace('1,-1.0,-1.0,0.', '1,-1.1,-1.0,0.')):
            with self.subTest(text=text[-100:]), self.assertRaises(ValueError):
                assemble(text, operator())

    def test_invalid_geometry_and_equations_are_rejected(self):
        for volume in (VOLUME*0, VOLUME*np.nan, VOLUME*-1):
            with self.subTest(volume=volume), self.assertRaises(ValueError):
                gravity_forces(operator().eq, volume, 3., [0., -1.], 16)
        with self.assertRaises(ValueError):
            gravity_forces(operator().eq, VOLUME, 3., [0., -1.], 15)


if __name__ == '__main__':
    unittest.main()
