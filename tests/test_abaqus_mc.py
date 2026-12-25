"""Issue 024: Abaqus Mohr-Coulomb flow potential, reference checks and optional native checks."""
import math
import os
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verify"))

from abaqus_mc_reference import AbaqusMCReference, elliptic, invariants  # noqa: E402

PHI, C, RATIO = 68.7171, 1.833498e6, 0.2840254
SP = math.sin(math.radians(PHI))
CP = math.cos(math.radians(PHI))


def case_a(psi=15.0, cap=True, **kw):
    return AbaqusMCReference(30e9, 0.25, PHI, psi, C, ratio=RATIO if cap else None, **kw)


class Formulas(unittest.TestCase):
    def test_yield_is_the_sharp_mohr_coulomb(self):
        r = case_a()
        rng = np.random.default_rng(1)
        for _ in range(500):
            s = rng.normal(size=3) * 5e6
            w = np.sort(s)[::-1]
            sharp = ((w[0] - w[2]) + (w[0] + w[2]) * SP) / (2 * CP) - C
            self.assertAlmostEqual(r.F(s, C), sharp, delta=1e-9 * C)

    def test_default_eccentricity_matches_both_meridians(self):
        r = case_a()
        self.assertAlmostEqual(r.e, (3 - SP) / (3 + SP), places=14)
        rmc3 = (3 - SP) / (6 * CP)
        self.assertAlmostEqual(elliptic(math.pi / 3, r.e) * rmc3, rmc3, places=12)          # compression
        self.assertAlmostEqual(elliptic(0.0, r.e) * rmc3, (3 + SP) / (6 * CP), places=12)    # extension

    def test_elliptic_is_flat_at_the_meridians(self):
        for e in (0.526, 0.6, 0.8, 1.0):
            for th in (1e-6, math.pi / 3 - 1e-6):
                d = (elliptic(th + 1e-7, e) - elliptic(th - 1e-7, e)) / 2e-7
                self.assertLess(abs(d), 1e-3)

    def test_stable_lode_angle(self):
        # pi/3 - Theta is linear in a small split of the two larger principal stresses
        for d in (1.0, 10.0, 100.0):
            th = invariants(np.array([0.36e6, 0.72e6 + d, 0.72e6 - d]))[2]
            self.assertAlmostEqual((math.pi / 3 - th) / d, 4.8112522e-6, delta=1e-12)

    def test_complex_step_gradient(self):
        r = case_a()
        s = np.array([0.4e6, -1.3e6, -6.1e6])
        g = r._grad(r.G, s, 1e-6 * 6e6)
        fd = np.array([(r.G(s + e) - r.G(s - e)) / 2.0 for e in np.eye(3)])
        self.assertLess(np.abs(g - fd).max(), 1e-6)

    def test_bad_eccentricities(self):
        with self.assertRaises(ValueError):
            case_a(e=0.5)
        with self.assertRaises(ValueError):
            case_a(eps=0.0)


class Returns(unittest.TestCase):
    def test_cap_returns_keep_the_tensile_strength(self):
        r = case_a()
        st = RATIO * C
        for trial in ([2e6, 0.0, 0.0], [2e6, 2e6, 2e6]):
            s, dl, active = r.principal(np.array(trial), C)
            self.assertEqual(active, ("cap",))
            self.assertAlmostEqual(s.max(), st, delta=1e-6 * C)

    def test_near_edge_return_is_mohr_coulomb_only(self):
        # issue 024: the full Newton step overshoots across the principal order here; the
        # admissible return is Mohr-Coulomb alone, just below the cap, close to the s1 = s2 edge
        r = case_a()
        s, dl, active = r.principal(np.array([-6.72093687, 0.44052142, 1.25079351]) * 1e6, C)
        self.assertEqual(active, ("mc",))
        self.assertAlmostEqual(dl[0], 2.3389e-5, delta=2e-9)
        w = np.sort(s)[::-1]
        self.assertAlmostEqual(w[0] / 1e6, 0.46611, delta=1e-4)
        self.assertLess(w[0], RATIO * C)

    def test_tension_with_compression_needs_both(self):
        r = case_a()
        s, dl, active = r.principal(np.array([1.0082600e6, -1.3071293e6, -4.8673668e6]), C)
        self.assertEqual(set(active), {"mc", "cap"})
        self.assertTrue((np.asarray(dl) > 0).all())
        self.assertAlmostEqual(s.max(), RATIO * C, delta=1e-6 * C)
        self.assertLess(abs(r.F(s, C)), 1e-6 * C)

    def test_order_is_preserved(self):
        r = case_a()
        rng = np.random.default_rng(3)
        for _ in range(10):
            trial = np.sort(rng.normal(size=3) * 4e6 - 1e6)[::-1]
            s, dl, active = r.principal(trial, C)
            self.assertTrue(np.all(np.diff(s) <= 1e-6 * C))


@unittest.skipUnless(os.environ.get("ABAQUS_MC_LIB"), "set ABAQUS_MC_LIB to a library built by abaqus_mc_point.py")
class Native(unittest.TestCase):
    def test_native_matches_reference(self):
        from abaqus_mc_point import check
        w = check(os.environ["ABAQUS_MC_LIB"], only="compression_shear,tension_compression", with_cap=True)
        self.assertLess(w["stress"], 1e-8)
        self.assertLess(w["peeq"], 1e-6)
        self.assertLess(w["tangent_self"], 1e-4)
        self.assertLess(w["tangent_ref"], 1e-3)


if __name__ == "__main__":
    unittest.main()
