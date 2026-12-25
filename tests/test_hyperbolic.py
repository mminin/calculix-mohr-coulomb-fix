"""Issue 022: hyperbolic Mohr envelope (formulation B), reference and optional native checks."""
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verify"))

from hyperbolic_reference import HyperbolicReference  # noqa: E402

PHI, C, RATIO = 68.7171, 1.833498e6, 0.2840254


def case_a(psi=15.0, **kw):
    return HyperbolicReference(30e9, 0.25, PHI, psi, C, ratio=RATIO, **kw)


class Envelope(unittest.TestCase):
    def test_tensile_strength_in_every_tension_state(self):
        r = case_a()
        st = r.strength(C)[0]
        for d in ([1, 0, 0], [1, 1, 0], [1, 1, 1]):
            s, dl, active = r.principal(2e6 * np.array(d, float), C)
            self.assertAlmostEqual(s.max(), st, delta=1e-6 * C)
            self.assertTrue(active)

    def test_allowed_compression_matches_mohr_construction(self):
        # brute-force Mohr-circle construction values (issue 022 table, MPa)
        from scipy.optimize import brentq
        r = case_a()
        for tension, ref in ((0.3, 10.3404), (0.4, 7.2439), (0.5, 3.6248), (0.517, 2.6246), (0.52, 2.2827)):
            q = brentq(lambda y: r.F(np.array([tension, 0.5 * (tension - y), -y]) * 1e6, C), 0, 50)
            self.assertAlmostEqual(q, ref, delta=2e-4)

    def test_pieces_meet_with_continuous_slope(self):
        r = case_a()
        st, b, m0 = r.strength(C)
        sp, cp = math.sin(math.radians(PHI)), math.cos(math.radians(PHI))
        d = lambda mc: math.sqrt((C * cp + mc * sp) ** 2 - b * b) if mc >= m0 else mc + st
        h = 1e-3
        self.assertAlmostEqual((d(m0) - d(m0 - h)) / h, 1.0, places=6)
        self.assertAlmostEqual((d(m0 + h) - d(m0)) / h, 1.0, places=6)
        self.assertAlmostEqual(d(m0), m0 + st, delta=1e-6)

    def test_asymptotically_mohr_coulomb(self):
        r = case_a()
        st, b, m0 = r.strength(C)
        sp, cp = math.sin(math.radians(PHI)), math.cos(math.radians(PHI))
        mc = 200e6
        sharp = C * cp + mc * sp
        hyper = math.sqrt(sharp ** 2 - b * b)
        self.assertLess((sharp - hyper) / sharp, 1e-5)

    def test_flow_jump_at_the_junction(self):
        st, b, m0 = case_a().strength(C)
        sp, cp = math.sin(math.radians(PHI)), math.cos(math.radians(PHI))
        r0 = b * sp / cp
        s = math.hypot(r0, b)
        for psi, expected in ((15.0, 29.48), (PHI, 0.0)):
            spsi = math.sin(math.radians(psi))
            g = np.array([r0 / s + spsi, -r0 / s + spsi])
            angle = math.degrees(math.acos(g[0] / np.linalg.norm(g)))
            self.assertAlmostEqual(angle, expected, delta=0.01)

    def test_tensile_strength_bounds(self):
        with self.assertRaises(ValueError):
            HyperbolicReference(30e9, 0.25, PHI, 15, C, absolute=C / math.tan(math.radians(PHI)) * 1.01).strength(C)

    def test_returned_state_lies_on_the_envelope(self):
        r = case_a()
        for trial in ([0.6e6, 0, -6e6], [0.517e6, -1e6, -4.81e6], [3.728e6, 0.120e6, -2.835e6], [2e6, -3e6, -3e6]):
            s, dl, active = r.principal(np.array(trial), C)
            self.assertTrue(active)
            self.assertLess(abs(r.F(s, C)), 1e-6 * C)
            self.assertTrue((dl >= 0).all())

    def test_junction_return_mixes_both_flows(self):
        # psi < phi: the flow jumps at the junction, so strongly tensile trials with compression
        # return onto the junction line with the cap and the hyperbola flow both active
        r = case_a()
        st, b, m0 = r.strength(C)
        s, dl, active = r.principal(np.array([9.006e6, 1.093e6, -4.214e6]), C)
        # the cap with either the junction piece or the hyperbola at the junction (same constraint)
        kinds = {kind for kind, i, j in active}
        self.assertIn("cap", kinds)
        self.assertTrue(kinds & {"junc", "hyp"})
        self.assertAlmostEqual(s.max(), st, delta=1e-6 * C)
        self.assertAlmostEqual((s.max() + s.min()) / 2, -m0, delta=1e-6 * C)
        self.assertTrue((np.asarray(dl) > 0).all())
        # associated flow has no jump: the same trial returns to the cap or the hyperbola alone
        s, dl, active = case_a(psi=PHI).principal(np.array([9.006e6, 1.093e6, -4.214e6]), C)
        self.assertNotIn("junc", {kind for kind, i, j in active})


@unittest.skipUnless(os.environ.get("HYPERBOLIC_LIB"), "set HYPERBOLIC_LIB to a library built by hyperbolic_point.py")
class Native(unittest.TestCase):
    def test_native_matches_reference(self):
        from hyperbolic_point import check
        w = check(os.environ["HYPERBOLIC_LIB"])
        self.assertLess(w["stress"], 1e-8)
        self.assertLess(w["peeq"], 1e-6)
        self.assertLess(w["tangent_self"], 1e-4)
        self.assertLess(w["tangent_ref"], 1e-3)


if __name__ == "__main__":
    unittest.main()
