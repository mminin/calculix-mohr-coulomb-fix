"""Relaxation prototype (issue 023): deck reader, Q8/Q4 geometry and the explicit core.

The core is compiled with gcc against a stub Mohr-Coulomb routine, so these tests need no Fortran; the
elastic relaxation is compared with a direct solve of the same discrete equations.
"""
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "relax"))
import deck as deckmod  # noqa: E402
import fem  # noqa: E402
import relax  # noqa: E402
import validate  # noqa: E402

STUB = "#include <stdlib.h>\nvoid mohrcoulomb_(void){abort();}\n"


def stub_library(directory):
    stub = Path(directory) / "stub.c"
    stub.write_text(STUB)
    out = Path(directory) / "librelax_stub.so"
    subprocess.run(["gcc", "-shared", "-fPIC", "-O2", "-fopenmp", str(ROOT / "relax" / "core.c"), str(stub), "-o",
                    str(out), "-lm"], check=True)
    return out


class Reader(unittest.TestCase):
    def test_reproducer_deck(self):
        d = deckmod.Deck(ROOT / "tests" / "data" / "issue020-r160.inp")
        self.assertEqual(len(d.elements), 180)
        self.assertEqual(len(d.nodes), 623)
        self.assertEqual(set(d.amplitudes), {"UPR", "DOWNR"})
        self.assertEqual(len(d.stress0), 180)
        self.assertTrue(all(len(p) == 27 for p in d.stress0.values()))
        self.assertEqual(len(d.steps), 1)
        m = d.material_at("ROCK", 1.0)
        self.assertAlmostEqual(m["phi"], 68.7171)
        self.assertAlmostEqual(m["hardening"][0][1], 1833498.0)
        self.assertAlmostEqual(d.material_at("ROCK", 0.0)["hardening"][0][1], 1e12)

    def test_unsupported_keyword_is_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "x.inp"
            p.write_text("*NODE\n1, 0, 0\n*CONTACT PAIR\nA, B\n")
            with self.assertRaises(ValueError):
                deckmod.Deck(p)


class Geometry(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        corners = np.array([[0, 0], [2.0, 0.1], [2.2, 1.7], [-0.1, 1.5]])
        mids = 0.5 * (corners + np.roll(corners, -1, axis=0)) + rng.normal(0, 0.02, (4, 2))
        self.q8 = np.vstack([corners, mids])[None]
        self.q4 = corners[None]

    def test_constant_strain_patch(self):
        A = np.array([[1e-3, 2e-4], [-3e-4, 5e-4]])
        for xy, et in ((self.q8, "CPE8"), (self.q4, "CPE4")):
            B, vol, N = fem.geometry(xy, et, 1.0)
            u = (xy[0] @ A.T).ravel()
            eps = np.einsum("qij,j->qi", B[0], u)
            expected = [A[0, 0], A[1, 1], A[0, 1] + A[1, 0]]
            np.testing.assert_allclose(eps, np.broadcast_to(expected, eps.shape), atol=1e-15)
            self.assertTrue(np.allclose(N.sum(axis=1), 1))

    def test_area_and_face_load(self):
        B, vol, _ = fem.geometry(self.q4, "CPE4", 2.0)
        x, y = self.q4[0, :, 0], self.q4[0, :, 1]
        area = 0.5 * abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))
        self.assertAlmostEqual(vol.sum(), 2.0 * area)
        f = fem.face_load(self.q4[0], "CPE4", 1, 3.0, 2.0)          # face 1: nodes 1-2
        edge = self.q4[0, 1] - self.q4[0, 0]
        inward = np.array([-edge[1], edge[0]])                        # pressure pushes into the element
        np.testing.assert_allclose(f.sum(axis=0), 3.0 * 2.0 * inward)


class ElasticRelaxation(unittest.TestCase):
    def test_matches_direct_solve(self):
        if shutil.which("gcc") is None:
            self.skipTest("gcc not available")
        with tempfile.TemporaryDirectory() as t:
            lib = stub_library(t)
            lines, tip = validate.plate("CPE8", "elastic")
            deckfile = Path(t) / "plate.inp"
            deckfile.write_text("\n".join(lines) + "\n")
            model, summary = relax.run(deckfile, lib, increments=1, tol=1e-8, maxsteps=400000, threads=1,
                                       log=lambda *_: None)
            self.assertTrue(summary["completed"])
            # direct solve of the same discrete equations
            m = model
            props = m.materials(0.0)[3]
            D = np.array([fem.elastic_D(props[k]["E"], props[k]["nu"]) for k in m.emat])
            Ke = np.einsum("eqai,eab,eqbj,eq->eij", m.B, D, m.B, m.vol)
            K = np.zeros((2 * m.nn, 2 * m.nn))
            dofs = (2 * m.conn[:, :, None] + np.arange(2)).reshape(len(m.conn), -1)
            for e in range(len(m.conn)):
                K[np.ix_(dofs[e], dofs[e])] += Ke[e]
            active = {k: (v, a, None, 1.0) for k, (v, a) in m.load_vectors(m.deck.steps[0], {}).items()}
            f = m.fext_at(active, 1.0)
            free = m.fixed == 0
            u = np.zeros(2 * m.nn)
            u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
            err = np.abs(m.u - u).max() / np.abs(u).max()
            self.assertLess(err, 1e-5)


if __name__ == "__main__":
    unittest.main()
