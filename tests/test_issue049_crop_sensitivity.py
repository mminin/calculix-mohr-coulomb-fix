"""Analytic controls for crop boundary selection and frozen clamping effects."""
from pathlib import Path
import sys
import unittest

import numpy as np
from scipy import sparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'verify'/'issue049'))
from crop_sensitivity import constrained_correction, region


class CropSensitivityTests(unittest.TestCase):
    def test_elastic_exterior_can_change_the_core_response(self):
        # Two unit springs: wall--core--exterior, force on core.
        K = sparse.csr_matrix([[2., -1.], [-1., 1.]])
        rhs = np.array([1., 0.])
        full, _ = constrained_correction(K, rhs, [0, 1])
        cropped, _ = constrained_correction(K, rhs, [0])
        np.testing.assert_allclose(full, [1., 1.])
        np.testing.assert_allclose(cropped, [.5, 0.])
        # All equations retained is a positive control, independent of ordering.
        permuted, _ = constrained_correction(K, rhs, [1, 0])
        np.testing.assert_allclose(permuted, full)

    def test_shared_midside_nodes_are_included_in_the_cut(self):
        nodes = {1:(0.,0.),2:(1.,0.),3:(1.,1.),4:(0.,1.),
                 5:(.5,0.),6:(1.,.5),7:(.5,1.),8:(0.,.5),
                 9:(2.,0.),10:(2.,1.),11:(1.5,0.),12:(2.,.5),13:(1.5,1.)}
        elems = {10:[1,2,3,4,5,6,7,8],20:[2,9,10,3,11,12,13,6]}
        kept, inside, cut = region(nodes, elems, [-.1, 1., -.1, 1.1])
        self.assertEqual(kept, {10})
        self.assertEqual(inside, set(elems[10]))
        self.assertEqual(cut, {2,3,6})
        self.assertEqual(region(nodes, elems, [-1,3,-1,2])[2], set())

    def test_empty_and_duplicate_equations_and_invalid_bounds_are_rejected(self):
        K = sparse.eye(2, format='csr')
        for equations in ([], [0,0], [-1], [2]):
            with self.assertRaises(ValueError):
                constrained_correction(K, np.ones(2), equations)
        with self.assertRaises(ValueError):
            region({}, {}, [1,0,-1,1])


if __name__ == '__main__':
    unittest.main()
