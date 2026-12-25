"""Independent null-mode evidence and failure handling for the Newton check."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parents[1]/"benchmarks"),
               str(Path(__file__).resolve().parents[1]/"verify")]
import nonassociated
from mc_reference import MohrCoulomb


class NonassociatedTests(unittest.TestCase):
    def test_free_transverse_mode_is_singular_for_both_flow_rules(self):
        # This null mode follows directly from the two active flow directions,
        # and from the two active yield normals; no CalculiX code is reused.
        for psi in (10., 30.):
            mat = MohrCoulomb(1000., .25, 30., psi, 1.)
            A = np.array([mat.planes[i][0] for i in (0, 1)])
            B = np.array([mat.planes[i][1] for i in (0, 1)]).T
            D = mat.Dp
            tangent = D-D@B@np.linalg.solve(A@D@B, A@D)
            mode = np.array([0., 1., -1.])
            np.testing.assert_allclose(tangent@mode, np.zeros(3), atol=1e-12)
            np.testing.assert_allclose((tangent+tangent.T)@mode/2, np.zeros(3), atol=1e-12)

    def test_speed_cannot_pass_without_correct_complete_solver_output(self):
        for valid, count, status in ((True, 5, "pass"), (True, 7, "fail"),
                                      (False, 2, "fail"), (False, 0, "fail")):
            with self.subTest(valid=valid, count=count):
                with patch.object(nonassociated, "attempt", return_value=(valid, count, "result")):
                    outcomes = nonassociated.run("unused", "solver")
                self.assertEqual([o.status for o in outcomes], [status]*6)

    def test_negative_control_must_converge_correctly_but_more_slowly(self):
        for valid, count, status in ((True, 9, "ctrl"), (True, 5, "noctrl"), (False, 9, "noctrl")):
            with self.subTest(valid=valid, count=count):
                with patch.object(nonassociated, "attempt", side_effect=[(True, 5, "fixed"), (valid, count, "before")]*6):
                    outcomes = nonassociated.run("unused", "fixed", before="before")
                self.assertEqual([o.status for o in outcomes[1::2]], [status]*6)


if __name__ == "__main__":
    unittest.main()
