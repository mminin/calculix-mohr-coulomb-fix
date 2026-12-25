"""A diagnostic export must cover every converged increment, not an early prefix."""
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "verify"))
from mc_reference import MohrCoulomb
from recorded_paths import extract


class RecordedPathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="calculix-recording-")
        self.addCleanup(self.tmp.cleanup)
        self.dat, self.sta = Path(self.tmp.name)/"job.dat", Path(self.tmp.name)/"job.sta"
        self.material = dict(E=1000., nu=.25, phi=30., psi=10., c=1.)
        self.elastic = MohrCoulomb(1000., .25, 30., 10., 1.).D6()
        self.initial = np.array([-6., -6., -6., 0, 0, 0])
        self.increment = np.array([1e-4, -2e-4, 0, 3e-4, 0, 0])
        self.text = ""
        for time, stress, strain in ((1., self.initial, None),
                                    (1.02, self.initial+self.elastic@self.increment, self.increment)):
            for mode, values in (("stresses", stress), ("strains", strain), ("equivalent plastic strain", [0.])):
                if values is not None:
                    self.text += f" {mode} (elem, integ.pnt.) for set EDIAG and time {time}\n"
                    self.text += "11356 6 " + " ".join(map(str, values)) + "\n"
        self.dat.write_text(self.text)
        self.sta.write_text("1 1 1 2 1.0 1.0 1.0\n2 1 1 2 1.02 .02 .02\n2 2 1U 9 1.02 .02 .01\n")

    def run_extract(self):
        return extract(self.dat, self.sta, 11356, [6], self.material, "test recording")

    def test_complete_export_reconstructs_prestress_and_tensor_shear(self):
        result = self.run_extract()
        strain = np.array(result["paths"][0]["strain"])
        np.testing.assert_allclose(strain[0], np.linalg.solve(self.elastic, self.initial))
        np.testing.assert_allclose(strain[1]-strain[0], self.increment)
        self.assertEqual(result["source"]["converged_records"], 2)

    def test_an_old_prefix_is_rejected_against_the_final_status(self):
        with self.sta.open("a") as f:
            f.write("2 2 1 2 1.03 .03 .01\n")
        with self.assertRaisesRegex(ValueError, "2 printed states, 3 converged"):
            self.run_extract()

    def test_missing_later_strain_is_rejected(self):
        lines = self.text.splitlines(keepends=True)
        index = next(i for i, line in enumerate(lines) if "strains (" in line)
        self.dat.write_text("".join(lines[:index]+lines[index+2:]))
        with self.assertRaisesRegex(ValueError, "missing strain"):
            self.run_extract()

    def test_a_nonzero_initial_plastic_state_is_not_silently_discarded(self):
        self.dat.write_text(self.text.replace("11356 6 0.0\n", "11356 6 0.1\n", 1))
        with self.assertRaisesRegex(ValueError, "initial plastic state"):
            self.run_extract()


if __name__ == "__main__":
    unittest.main()
