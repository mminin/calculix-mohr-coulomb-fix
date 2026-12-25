"""Recording validity and failed-run detection for issue 007's reduced cases."""
import copy
import json
from pathlib import Path
import shlex
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
import edge
import edge_mfront
from common import drive, MohrCoulomb


class EdgeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="calculix-edge-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.material, self.paths = edge.load_paths()

    def test_dynamic_prescriptions_ramp_continuously_between_recorded_states(self):
        path = self.paths[0]
        stress, _ = edge.reference(self.material, path)
        static = edge.deck(self.material, path, stress, mixed=True)
        dynamic = edge.deck(self.material, path, stress, mixed=True, dynamic=True)
        self.assertEqual(dynamic.count("*DYNAMIC,DIRECT"), len(path["strain"]))
        amplitudes = {line.split("NAME=")[1]: list(map(float, dynamic[i+1].split(",")))
                      for i, line in enumerate(dynamic) if line.startswith("*AMPLITUDE,NAME=")}
        def prescriptions(lines):
            active, mode, amplitude = False, None, None
            for i, line in enumerate(lines):
                if line.startswith("*STEP"):
                    active = True
                elif line.startswith("*END STEP"):
                    active = False
                if line.startswith("*"):
                    mode = line.split(",")[0] if active else None
                    amplitude = line.split("AMPLITUDE=")[-1] if "AMPLITUDE=" in line else None
                elif active and mode in ("*BOUNDARY", "*CLOAD"):
                    fields = line.split(",")
                    yield (mode, int(fields[0]), int(fields[1])), float(fields[-1]), amplitude
        previous = {}
        original, ramped = list(prescriptions(static)), list(prescriptions(dynamic))
        self.assertEqual(len(original), len(ramped))
        for (key, endpoint, _), (actual_key, scale, name) in zip(original, ramped):
            self.assertEqual(actual_key, key)
            self.assertEqual(scale, 1.)
            t0, y0, t1, y1 = amplitudes[name]
            self.assertEqual((t0, t1), (0., 1.))
            self.assertAlmostEqual(y0, previous.get(key, 0.))
            self.assertAlmostEqual(y1, endpoint)
            previous[key] = endpoint

    def test_recording_contains_plastic_face_and_edge_returns(self):
        m = self.material
        mat = MohrCoulomb(m["E"], m["nu"], m["phi"], m["psi"], m["c"])
        active = set()
        for path in self.paths:
            result = drive(mat, np.asarray(path["strain"]), peeq_rule="multipliers")
            self.assertEqual(len(result), len(path["recorded_times"]))
            self.assertEqual(result[0][1], 0)
            self.assertGreater(result[-1][1], 0)
            active.update(r[2] for r in result)
        self.assertTrue({0, 1, 2}.issubset(active))

    def test_invalid_or_incomplete_recordings_are_rejected(self):
        with open(edge.DATA) as f:
            original = json.load(f)
        for kind in ("empty", "duplicate", "nan", "short", "time", "name"):
            with self.subTest(kind=kind):
                data = copy.deepcopy(original)
                if kind == "empty":
                    data["paths"] = []
                elif kind == "duplicate":
                    data["paths"].append(data["paths"][0])
                elif kind == "nan":
                    data["paths"][0]["strain"][0][0] = float("nan")
                elif kind == "short":
                    data["paths"][0]["strain"][0].pop()
                elif kind == "time":
                    data["paths"][0]["recorded_times"][1] = data["paths"][0]["recorded_times"][0]
                else:
                    data["paths"][0]["name"] = "../escape"
                path = self.root / "recording.json"
                path.write_text(json.dumps(data))
                with self.assertRaises(ValueError):
                    edge.load_paths(path)

    def measure(self, rc=0, drop=None, nonfinite=False):
        path = self.paths[0]
        s, p = edge.reference(self.material, path)
        output = ""
        for stress, peeq in zip(s, p):
            output += "stresses (elem, integ.pnt.)\n1 1 " + " ".join(map(str, stress)) + "\n"
            output += f"equivalent plastic strain\n1 1 {peeq}\n"
        if nonfinite:
            output = output.replace(str(s[0][0]), "nan", 1)
        (self.root / "results.dat").write_text(output)
        (self.root / "results.sta").write_text("".join(f"{i} 1 1 2 {i}.0 1.0 1.0\n" for i in range(1, len(s) + 1)))
        binary = self.root / "solver"
        binary.write_text("#!/bin/sh\n" + "\n".join(
            f"cp {shlex.quote(str(self.root / ('results.' + ext)))} job.{ext}" for ext in ("dat", "sta") if ext != drop
        ) + f"\nexit {rc}\n")
        binary.chmod(0o755)
        return edge.measure(str(self.root / "runs"), "case", "patched", str(binary), [], s, p)

    def test_matching_fresh_results_are_accepted(self):
        ds, dp, detail = self.measure()
        self.assertEqual((ds, dp), (0, 0))
        self.assertIn("max 2", detail)

    def test_failed_empty_and_nonfinite_runs_are_rejected(self):
        self.measure()  # previous matching output must not mask the next run
        for kwargs in ({"rc": 201}, {"drop": "dat"}, {"drop": "sta"}, {"nonfinite": True}):
            with self.subTest(**kwargs):
                ds, dp, _ = self.measure(**kwargs)
                self.assertTrue(np.isinf(ds) and np.isinf(dp))

    def test_mfront_tensor_shear_conversion_and_complete_records(self):
        reference = np.array([[1., 2., 3., 4., 5., 6.], [2., 3., 4., 5., 6., 7.]])
        rows = np.zeros((3, 13))
        rows[:, 0] = [0, 1, 2]
        rows[1:, 7:13] = reference
        rows[1:, 10:13] *= np.sqrt(2)
        filename = self.root / "mtest.res"
        np.savetxt(filename, rows)
        self.assertLess(edge_mfront.compare_result(filename, 0, reference), 1e-15)
        self.assertTrue(np.isinf(edge_mfront.compare_result(filename, 1, reference)))
        for kind in ("short", "extra", "time", "nan"):
            with self.subTest(kind=kind):
                invalid = rows.copy()
                if kind == "short":
                    invalid = invalid[:-1]
                elif kind == "extra":
                    invalid = np.vstack([invalid, invalid[-1]])
                elif kind == "time":
                    invalid[1, 0] = 0
                else:
                    invalid[1, 7] = np.nan
                np.savetxt(filename, invalid)
                self.assertTrue(np.isinf(edge_mfront.compare_result(filename, 0, reference)))


if __name__ == "__main__":
    unittest.main()
