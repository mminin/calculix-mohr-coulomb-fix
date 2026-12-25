"""Do not accept a reversed reference or missing/duplicated reaction records."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"benchmarks"))
import riks_footing as footing


class FootingReferenceTests(unittest.TestCase):
    def reference(self):
        time = np.linspace(0., .08, 81).tolist()
        return {
            "U": {"INST": time, "NOEUD": ["N1"]*81, "DY": [-t for t in time]},
            "F": {"INST": [t for t in time for _ in range(2)], "NOEUD": ["N1", "N2"]*81,
                  "DY": [-25*t for t in time for _ in range(2)]}}

    def test_complete_reactions_are_summed_and_divided_by_half_width(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"curve.json"
            path.write_text(json.dumps(self.reference()))
            u, pressure = footing.aster_curve(path)
            np.testing.assert_allclose(u, np.linspace(0., .08, 81), atol=1e-14)
            np.testing.assert_allclose(pressure, 100*u, atol=1e-14)

    def test_reversed_or_incomplete_reference_cannot_pass(self):
        good = self.reference()
        reversed_path = deepcopy(good)
        reversed_path["U"]["DY"][68:] = [-.066+.001*i for i in range(13)]
        missing = deepcopy(good)
        for values in missing["F"].values():
            values.pop()
        duplicate = deepcopy(good)
        duplicate["F"]["NOEUD"][-1] = "N1"
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"curve.json"
            for bad in (reversed_path, missing, duplicate):
                with self.subTest(reference=bad):
                    path.write_text(json.dumps(bad))
                    with self.assertRaises(ValueError):
                        footing.aster_curve(path)
