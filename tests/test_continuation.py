"""Analytical acceptance checks for the issue 006 algorithm prototype."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from continuation import trace, two_bar


class ContinuationTests(unittest.TestCase):
    def test_two_bar_follows_both_sides_of_the_limit_load(self):
        states = trace(two_bar, [1.], steps=35, initial_arc=0.01)
        displacement = np.array([s.displacement[0] for s in states])
        load = np.array([s.load_factor for s in states])
        a, h, rigidity = 1., .2, 1000.
        initial = np.hypot(a, h)
        length = np.sqrt(a*a + (h-displacement)**2)
        exact = 2*rigidity/initial * (initial/length - 1) * (h-displacement)
        np.testing.assert_allclose(load, exact, rtol=1e-8, atol=1e-9)
        self.assertTrue((np.diff(displacement) > 0).all())
        self.assertTrue((np.diff(load) < 0).any())
        self.assertGreater(load.max(), 0)
        self.assertLess(load.min(), 0)

    def test_coupled_problem_preserves_equilibrium_and_arc_constraint(self):
        def internal(u):
            x, y = u
            return (np.array([x - x**3 + .2*(x-y), y + .2*(y-x)]),
                    np.array([[1.2 - 3*x*x, -.2], [-.2, 1.2]]))
        states = trace(internal, [1., 0.], steps=60, initial_arc=.02)
        previous = np.zeros(2)
        for state in states:
            x, y = state.displacement
            self.assertAlmostEqual(y, x/6, places=9)
            self.assertAlmostEqual(state.load_factor, (7/6)*x - x**3, places=9)
            self.assertAlmostEqual(np.linalg.norm(state.displacement - previous), state.arc_length, places=10)
            previous = state.displacement
        self.assertTrue(any(a.load_factor > b.load_factor for a, b in zip(states, states[1:])))

    def test_failed_large_step_is_cut_back_from_the_last_equilibrium(self):
        def bounded(u):
            if abs(u[0]) > .15:
                raise ValueError("outside this material evaluator's domain")
            return np.array([u[0]]), np.eye(1)
        states = trace(bounded, [1.], steps=1, initial_arc=.2, min_arc=.01)
        self.assertEqual(states[0].cutbacks, 1)
        self.assertAlmostEqual(states[0].displacement[0], .1)
        self.assertAlmostEqual(states[0].load_factor, .1)

    def test_nonconvergence_does_not_return_a_successful_partial_path(self):
        def singular(u):
            return np.zeros(1), np.zeros((1, 1))
        with self.assertRaisesRegex(RuntimeError, "arc below minimum"):
            trace(singular, [1.], steps=2, initial_arc=.1)
        with self.assertRaises(ValueError):
            trace(two_bar, [0.], steps=2, initial_arc=.1)


if __name__ == "__main__":
    unittest.main()
