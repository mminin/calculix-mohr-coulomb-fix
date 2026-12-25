"""Issue 025: automatic stabilization, independent reference (verify/stabilize_check.py)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "verify"))

import stabilize_check as sc  # noqa: E402


class Matrices(unittest.TestCase):
    def test_unit_density_mass_is_the_volume(self):
        k, m = sc.matrices()
        for a in range(3):
            self.assertAlmostEqual(m[a::3, a::3].sum(), 1.0, places=12)
        self.assertTrue(np.all(np.linalg.eigvalsh(m) > 0))

    def test_stiffness_is_symmetric_with_rigid_body_null_space(self):
        k, _ = sc.matrices()
        self.assertLess(np.abs(k - k.T).max(), 1e-10)
        for a in range(3):
            self.assertLess(np.abs(k @ np.tile(np.eye(3)[a], 8)).max(), 1e-10)

    def test_uniaxial_stretch_matches_hooke(self):
        k, _ = sc.matrices()
        fr = sc.free_dofs()
        u = np.linalg.solve(k[np.ix_(fr, fr)], sc.load(1.0)[fr])
        full = np.zeros(24)
        full[fr] = u
        uz_top = full[[3 * i + 2 for i in range(4, 8)]]
        self.assertTrue(np.allclose(uz_top, 4 * sc.LOAD / sc.E))


class Recursion(unittest.TestCase):
    def test_constant_factor_satisfies_the_stabilized_equations(self):
        k, m = sc.matrices()
        fr = sc.free_dofs()
        kf, mf = k[np.ix_(fr, fr)], m[np.ix_(fr, fr)]
        hist, _ = sc.recursion(c=sc.FACTOR, k=k, m=m)
        prev = np.zeros(len(fr))
        for h in hist:
            a = sc.FACTOR / sc.DT
            r = kf @ h["u"] + a * mf @ (h["u"] - prev) - sc.load(h["inc"] * sc.DT)[fr]
            self.assertLess(np.abs(r).max(), 1e-12)
            prev = h["u"]

    def test_damping_lags_behind_and_vanishes_with_zero_factor(self):
        k, m = sc.matrices()
        fr = sc.free_dofs()
        static = np.linalg.solve(k[np.ix_(fr, fr)], sc.load(1.0)[fr])
        lagged, _ = sc.recursion(c=sc.FACTOR, k=k, m=m)
        exact, _ = sc.recursion(c=0.0, k=k, m=m)
        self.assertLess(np.abs(exact[-1]["u"] - static).max(), 1e-15)
        self.assertGreater(np.abs(lagged[-1]["u"] - static).max(), 1e-3 * np.abs(static).max())

    def test_energy_bookkeeping(self):
        hist, _ = sc.recursion(c=sc.FACTOR)
        self.assertTrue(all(h["dsd"] > 0 for h in hist))
        self.assertAlmostEqual(hist[-1]["allsd"], sum(h["dsd"] for h in hist), places=15)
        self.assertAlmostEqual(hist[-1]["allie"], sum(h["die"] for h in hist), places=15)

    def test_fraction_mode_factors(self):
        k, m = sc.matrices()
        fr = sc.free_dofs()
        kf, mf = k[np.ix_(fr, fr)], m[np.ix_(fr, fr)]
        hist, _ = sc.recursion(fraction=sc.FRACTION, k=k, m=m)
        c0 = sc.FRACTION * sc.PERIOD * np.mean(np.diag(kf)) / np.mean(np.diag(mf))
        self.assertAlmostEqual(hist[0]["c"], c0, places=9)
        du = hist[0]["u"]
        c1 = sc.FRACTION * hist[0]["die"] * sc.PERIOD / (du @ mf @ du)
        self.assertTrue(all(abs(h["c"] - c1) < 1e-9 * c1 for h in hist[1:]))


class Files(unittest.TestCase):
    def test_decks_and_stab_reader(self):
        with tempfile.TemporaryDirectory() as d:
            sc.write(d)
            for name, params in sc.VARIANTS.items():
                text = open(os.path.join(d, name, "job.inp")).read()
                self.assertIn("*STATIC, DIRECT" + params + "\n", text)
            p = os.path.join(d, "job.stab")
            with open(p, "w") as f:
                f.write("# step 1 stabilization\n# header\n"
                        "1 1 1.0e-01 1.0e-01 1.0e+03 2.0e-06 3.0e-05 2.0e-06 3.0e-05 6.7e-02 1.0e-03 1 2\n")
            rows = sc.read_stab(p)
            self.assertEqual(rows[0]["inc"], 1)
            self.assertAlmostEqual(rows[0]["c"], 1000.0)
            self.assertAlmostEqual(rows[0]["allie"], 3e-5)


if __name__ == "__main__":
    unittest.main()
